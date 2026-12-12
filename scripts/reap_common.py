#----------------------------------------------------------------------
# REAP 공통 모듈 — 점수 모으기(reap_collect) · 자체 시험(reap_selftest) 이 같이 쓰는 부분
# - 설치 : ~/mlx/.venv (mlx-vlm 0.8.3, qwen4_moe 지원) — 따로 설치할 것 없음
# - 실행 : 직접 실행하지 않음 (import 해서 씀)
# - 출처 : REAP 논문 arXiv 2510.13999 (Cerebras, 2025-10)
#          mlx_vlm/models/qwen3_5_moe/language.py 의 Qwen3_5MoeSparseMoeBlock.__call__
# - 설계서 : /Volumes/데이터/project/REAP/plan/REAP_설계서_qwen4_20261211.md 6.2절
#
# REAP 점수 = 평균( 게이트 값 × ‖전문가 출력‖ )  ← 그 전문가가 뽑힌 토큰들에 대해서만
#   => 게이트 값 : 라우터가 그 토큰에서 그 전문가에게 준 섞기 비율 (top-8 다시 정규화한 값 = 실제로 섞을 때 쓰는 값)
#   => ‖전문가 출력‖ : 섞기 전, 그 전문가가 낸 출력 벡터의 크기(L2 norm)
#----------------------------------------------------------------------

#--------------------------------------------------------------------------------
# 호출 예시
# from reap_common import ExpertStats, install_reap_hook
# stats = ExpertStats(num_layers=40, num_experts=256)
# install_reap_hook(model=model, stats=stats)     # 이후 forward 할 때마다 stats 에 누적됨
# stats.to_numpy()                                # {'sum':..., 'cnt':..., 'wsum':...}
#--------------------------------------------------------------------------------

import numpy as np                       # pip install numpy
import mlx.core as mx                    # mlx-vlm 설치 시 같이 설치됨

from mlx_vlm.models.qwen3_5_moe.language import Qwen3_5MoeSparseMoeBlock   # qwen4 MoE 블록의 부모 클래스


#######################################################################################################
# 전문가 통계 누적기
# => 레이어마다 전문가마다 3가지 값을 더해 감
#    sum  : Σ (게이트 값 × ‖출력‖)   ← REAP 점수의 분자
#    cnt  : 뽑힌 횟수                ← REAP 점수의 분모, 빈도
#    wsum : Σ 게이트 값              ← 참고용 (라우터가 몰아준 비율의 합)
#######################################################################################################
class ExpertStats:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : num_layers = 40 (MoE 레이어 수)
    # -in : num_experts = 256 (레이어당 전문가 수)
    #------------------------------------------------------------------
    def __init__(self, num_layers:int, num_experts:int):
        assert num_layers > 0, f'num_layers is wrong'
        assert num_experts > 0, f'num_experts is wrong'

        self.num_layers = num_layers     # MoE 레이어 수
        self.num_experts = num_experts   # 레이어당 전문가 수
        self.token_count = 0             # 지금까지 통과한 토큰 수 (모든 레이어 공통, 레이어 0 기준으로 셈)

        # 레이어마다 mx 배열 하나씩 (GPU 에서 바로 더하기 위해 mx 로 둠, float32 로 정확도 확보)
        self.sum:list = []
        self.cnt:list = []
        self.wsum:list = []
        for layer_idx in range(num_layers):
            self.sum.append(mx.zeros((num_experts,), dtype=mx.float32))
            self.cnt.append(mx.zeros((num_experts,), dtype=mx.float32))
            self.wsum.append(mx.zeros((num_experts,), dtype=mx.float32))

    #------------------------------------------------------------------
    # 블록 한 번 호출 결과를 누적
    # -in : layer_idx = 0~39
    # -in : inds:mx.array [..., k] = 토큰마다 고른 전문가 번호 (k=8)
    # -in : scores:mx.array [..., k] = 토큰마다 고른 전문가의 게이트 값 (다시 정규화된 값)
    # -in : expert_out:mx.array [..., k, hidden] = 섞기 전 전문가별 출력
    #------------------------------------------------------------------
    def add(self, layer_idx:int, inds:mx.array, scores:mx.array, expert_out:mx.array):
        # 1) 전문가 출력의 크기 ‖y‖ (float32 로 계산해야 bf16 오차가 안 쌓임)
        out_norm = mx.linalg.norm(expert_out.astype(mx.float32), axis=-1)   # [..., k]

        # 2) 게이트 값 × 크기
        gate_value = scores.astype(mx.float32)                              # [..., k]
        contribution = gate_value * out_norm                                # [..., k]

        # 3) 1차원으로 펴서 전문가 번호 자리에 더하기 (같은 번호가 여러 번 나오면 모두 더해짐)
        flat_inds = inds.reshape(-1)
        flat_contribution = contribution.reshape(-1)
        flat_gate = gate_value.reshape(-1)
        ones = mx.ones(flat_inds.shape, dtype=mx.float32)

        self.sum[layer_idx] = self.sum[layer_idx].at[flat_inds].add(flat_contribution)
        self.cnt[layer_idx] = self.cnt[layer_idx].at[flat_inds].add(ones)
        self.wsum[layer_idx] = self.wsum[layer_idx].at[flat_inds].add(flat_gate)

        # 4) 토큰 수는 레이어 0 에서만 셈 (40 레이어에서 다 세면 40배가 됨)
        if layer_idx == 0:
            token_in_call = int(np.prod(inds.shape[:-1]))   # 배치 × 길이
            self.token_count += token_in_call

    #------------------------------------------------------------------
    # 지금까지 누적값을 계산 확정 (mx 는 게으른 계산이라 eval 해야 실제로 더해짐)
    # => 샘플 하나 끝날 때마다 불러서 계산 그래프가 계속 길어지지 않게 함
    #------------------------------------------------------------------
    def materialize(self):
        mx.eval(self.sum, self.cnt, self.wsum)

    #------------------------------------------------------------------
    # numpy 로 꺼내기 (저장용)
    # -out: stats:dict = {'sum':[L,E], 'cnt':[L,E], 'wsum':[L,E], 'token_count':int}
    #------------------------------------------------------------------
    def to_numpy(self)->dict:
        self.materialize()
        sum_rows:list = []
        cnt_rows:list = []
        wsum_rows:list = []
        for layer_idx in range(self.num_layers):
            sum_rows.append(np.array(self.sum[layer_idx]))
            cnt_rows.append(np.array(self.cnt[layer_idx]))
            wsum_rows.append(np.array(self.wsum[layer_idx]))

        stats:dict = {
            'sum': np.stack(sum_rows).astype(np.float64),     # [L, E]
            'cnt': np.stack(cnt_rows).astype(np.float64),     # [L, E]
            'wsum': np.stack(wsum_rows).astype(np.float64),   # [L, E]
            'token_count': self.token_count,
        }
        return stats

    #------------------------------------------------------------------
    # numpy 값에서 되살리기 (이어서 하기 --resume 용)
    # -in : stats:dict = to_numpy() 로 저장했던 값
    #------------------------------------------------------------------
    def load_numpy(self, stats:dict):
        assert stats['sum'].shape == (self.num_layers, self.num_experts), f'stats shape is wrong'

        for layer_idx in range(self.num_layers):
            self.sum[layer_idx] = mx.array(stats['sum'][layer_idx].astype(np.float32))
            self.cnt[layer_idx] = mx.array(stats['cnt'][layer_idx].astype(np.float32))
            self.wsum[layer_idx] = mx.array(stats['wsum'][layer_idx].astype(np.float32))
        self.token_count = int(stats['token_count'])
        self.materialize()


#######################################################################################################
# MoE 블록 호출 가로채기 (hook)
#######################################################################################################

#------------------------------------------------------------------
# REAP 통계를 모으면서 원래와 똑같이 계산하는 MoE 블록 __call__
# => mlx_vlm Qwen3_5MoeSparseMoeBlock.__call__ (0.8.3) 을 그대로 옮기고, 섞기 직전 값만 stats 에 넘김
# => 블록에 _reap_stats(ExpertStats) · _reap_layer(int) 가 붙어 있을 때만 통계를 모음 (없으면 원래 계산만)
# -in : self = MoE 블록 (Qwen4ExpSparseMoeBlock)
# -in : x:mx.array [..., hidden] = 블록 입력
# -out: 블록 출력 (원래 __call__ 과 같은 값)
#------------------------------------------------------------------
def reap_moe_call(self, x:mx.array)->mx.array:
    # 1) 라우터: 전문가마다 확률 (softmax 를 먼저 하고 top-k 를 고름 — qwen3.5/qwen4 방식)
    gates = self.gate(x)
    gates = mx.softmax(gates, axis=-1, precise=True)

    # 2) 확률이 큰 k(=8)개 전문가 번호와 그 확률
    k = self.top_k
    inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
    inds = mx.stop_gradient(inds)
    scores = mx.take_along_axis(gates, inds, axis=-1)
    if self.norm_topk_prob:                                    # qwen4 기본값 True
        scores = scores / scores.sum(axis=-1, keepdims=True)  # 고른 8개 합이 1 이 되게 다시 정규화

    # 3) 전문가 계산 (섞기 전) — [..., k, hidden]
    expert_out = self.switch_mlp(x, inds)

    # 4) [REAP] 통계 누적 — 섞기 전 출력과 실제 섞기 비율을 넘김
    stats = getattr(self, '_reap_stats', None)
    if stats is not None:
        stats.add(layer_idx=self._reap_layer, inds=inds, scores=scores, expert_out=expert_out)

    # 5) 게이트 값으로 섞기 (원래 코드와 같음)
    y = (expert_out * scores[..., None]).sum(axis=-2)

    # 6) 공유 전문가 더하기 (가지치기 대상 아님)
    shared_y = self.shared_expert(x)
    shared_y = self._shared_expert_scale(x) * shared_y

    return y + shared_y


#------------------------------------------------------------------
# 모델의 MoE 블록마다 통계 수집기를 붙임
# => 클래스의 __call__ 을 reap_moe_call 로 바꾸고, 블록마다 레이어 번호와 stats 를 붙임
# => Qwen4ExpSparseMoeBlock 은 _shared_expert_scale 만 바꾼 자식 클래스라서 부모의 __call__ 을 바꾸면 같이 바뀜
# -in : model = mlx_vlm.load 로 불러온 qwen4_moe 모델
# -in : stats = ExpertStats (None 이면 통계 없이 원래 계산만)
# -out: moe_count:int = 붙인 MoE 블록 수 (40 이어야 정상)
#------------------------------------------------------------------
def install_reap_hook(model, stats)->int:
    # 1) 클래스 __call__ 교체 (한 번만 해도 모든 블록에 적용)
    Qwen3_5MoeSparseMoeBlock.__call__ = reap_moe_call

    # 2) 블록마다 레이어 번호 · 통계 수집기 붙이기
    layers = model.language_model.model.layers
    moe_count:int = 0
    for layer_idx, layer in enumerate(layers):
        moe_block = layer.mlp
        is_moe = isinstance(moe_block, Qwen3_5MoeSparseMoeBlock)   # MoE 블록인지 (dense 층이면 건너뜀)
        if not is_moe:
            continue
        # nn.Module 은 dict 라서 일반 속성으로 붙이면 파라미터로 잡힐 수 있음 → object.__setattr__ 로 붙임
        object.__setattr__(moe_block, '_reap_layer', layer_idx)
        object.__setattr__(moe_block, '_reap_stats', stats)
        moe_count += 1

    return moe_count


#------------------------------------------------------------------
# REAP 점수 계산
# -in : stats_sum:np.ndarray [L,E], stats_cnt:np.ndarray [L,E]
# -out: reap:np.ndarray [L,E] = sum / cnt (한 번도 안 뽑힌 전문가는 0)
#------------------------------------------------------------------
def reap_score(stats_sum:np.ndarray, stats_cnt:np.ndarray)->np.ndarray:
    safe_cnt = np.maximum(stats_cnt, 1.0)   # 0 으로 나누기 방지 (cnt=0 이면 sum 도 0 이라 결과 0)
    reap = stats_sum / safe_cnt
    return reap
