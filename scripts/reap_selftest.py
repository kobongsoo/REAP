#----------------------------------------------------------------------
# REAP 자체 시험 — 실제 qwen4 MoE 레이어 하나만 불러와 hook · 가지치기가 맞는지 확인 (전체 모델 안 불러옴)
# - 설치 : ~/mlx/.venv (mlx-vlm 0.8.3)
# - 실행 : ~/mlx/.venv/bin/python -I scripts/reap_selftest.py
#          ~/mlx/.venv/bin/python -I scripts/reap_selftest.py --layer 0 --tokens 512 --tokenizer
# - 출처 : 설계서 plan/REAP_설계서_qwen4_20261211.md 9절 "레이어 하나로 원본 출력과 감싼 출력이 같은지 확인"
#
# 시험 항목
# 1) hook 시험   : reap_moe_call 의 출력이 원래 __call__ 출력과 똑같은지, 통계 합이 맞는지 (뽑힌 횟수 합 = 토큰 × 8)
# 2) 자르기 시험 : 전문가를 K 개로 자른 블록이, top-8 이 모두 남은 전문가 안에 있는 토큰에서 원래와 같은 출력을 내는지
#                  => 라우터 행 · 전문가 텐서를 같은 순서로 잘랐는지, 4bit 묶음을 그대로 잘라도 되는지 확인
# 3) (--tokenizer) 토크나이저 시험 : 보정 데이터 몇 개를 운영 모양(thinking 끔)으로 토큰화해 길이 · 모양 확인
#
# 메모리 : 레이어 하나 약 0.5GB + 파일 읽기 → 8085 서버가 돌고 있어도 실행 가능
#----------------------------------------------------------------------

import os
import sys
import json
import time
import struct
import argparse

import numpy as np                       # pip install numpy
import mlx.core as mx                    # mlx-vlm 설치 시 같이 설치됨
import mlx.nn as nn

from mlx_vlm.models.qwen4_moe import TextConfig                               # qwen4_moe 텍스트 설정
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpSparseMoeBlock          # qwen4 MoE 블록
from mlx_vlm.models.qwen3_5_moe.language import Qwen3_5MoeSparseMoeBlock      # 부모 (원래 __call__ 보관용)

# python -I(격리 모드)는 스크립트 폴더를 import 경로에 넣지 않음 → 같은 폴더의 reap_common 을 찾도록 직접 넣음
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reap_common import ExpertStats, reap_moe_call                            # 같은 폴더의 공통 모듈


DEFAULT_SRC = '/Volumes/데이터/model/qwen4-35b-a3b'   # 원본 모델 (가중치 읽기만)
LAYER_PREFIX_FORMAT = 'language_model.model.layers.{}.mlp.'   # 레이어 MoE 블록 텐서 이름 앞부분

# hook 을 붙이기 전에 원래 __call__ 을 보관 (비교 기준)
ORIGINAL_MOE_CALL = Qwen3_5MoeSparseMoeBlock.__call__


#----------------------------------------------------------------------
# 명령줄 옵션
# -out: args:argparse.Namespace
#----------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description='REAP 자체 시험 (레이어 하나)')
    parser.add_argument('--src', default=DEFAULT_SRC, help='원본 모델 폴더')
    parser.add_argument('--layer', type=int, default=20, help='시험할 레이어 번호 (0~39)')
    parser.add_argument('--tokens', type=int, default=256, help='임의 입력 토큰 수')
    parser.add_argument('--keep', type=int, default=128, help='자르기 시험에서 남길 전문가 수 K')
    parser.add_argument('--seed', type=int, default=0, help='임의 입력 시드')
    parser.add_argument('--tokenizer', action='store_true', help='토크나이저 시험도 함 (보정 데이터 5개)')
    args = parser.parse_args()
    return args


#----------------------------------------------------------------------
# 레이어 하나의 MoE 블록 텐서만 원본 파일에서 읽기
# -in : src = 원본 폴더, layer_idx = 레이어 번호
# -out: weights:dict = {블록 안 이름(예: 'switch_mlp.gate_proj.weight'): mx.array}
#----------------------------------------------------------------------
def load_layer_weights(src:str, layer_idx:int)->dict:
    with open(os.path.join(src, 'model.safetensors.index.json'), 'r', encoding='utf-8') as f:
        weight_map = json.load(f)['weight_map']

    prefix = LAYER_PREFIX_FORMAT.format(layer_idx)

    # 1) 이 레이어 블록 텐서가 든 파일 모으기 (파일 하나 또는 둘)
    keys_by_file:dict = {}
    for key, file_name in weight_map.items():
        if key.startswith(prefix):
            keys_by_file.setdefault(file_name, []).append(key)

    # 2) 파일마다 불러와 필요한 텐서만 꺼냄 (mx.load 는 쓰는 텐서만 실제로 읽음 — 게으른 읽기)
    weights:dict = {}
    for file_name, keys in keys_by_file.items():
        tensors = mx.load(os.path.join(src, file_name))
        for key in keys:
            short_name = key[len(prefix):]          # 'switch_mlp.gate_proj.weight' 처럼 블록 안 이름
            weights[short_name] = tensors[key]
        mx.eval(list(weights.values()))
        del tensors
    return weights


#----------------------------------------------------------------------
# 모듈마다 양자화 설정을 가중치 모양에서 거꾸로 알아내는 함수 만들기
# => oQ4e 는 층 · 모듈마다 비트 수가 다를 수 있어서 config 대신 실제 텐서 모양으로 판단
#    bits = (묶음 열 수 × 32) / 입력 차원, group_size = 입력 차원 / scales 열 수
# -in : weights = load_layer_weights 결과
# -out: predicate 함수 (nn.quantize 의 class_predicate 로 씀)
#----------------------------------------------------------------------
def make_quant_predicate(weights:dict):
    def predicate(path:str, module)->object:
        scales_key = f'{path}.scales'
        if scales_key not in weights:          # scales 가 없으면 양자화 안 된 모듈 (예: 라우터 BF16)
            return False
        if not hasattr(module, 'to_quantized'):
            return False
        packed = weights[f'{path}.weight']
        scales = weights[scales_key]
        input_dims = module.weight.shape[-1]   # 양자화 전 모듈의 입력 차원
        bits = packed.shape[-1] * 32 // input_dims
        group_size = input_dims // scales.shape[-1]
        return {'group_size': int(group_size), 'bits': int(bits)}
    return predicate


#----------------------------------------------------------------------
# 블록 만들기 (전문가 수 지정) + 가중치 넣기
# -in : text_config = TextConfig, weights = 블록 가중치, num_experts = 블록 전문가 수
# -out: block = Qwen4ExpSparseMoeBlock
#----------------------------------------------------------------------
def build_block(text_config, weights:dict, num_experts:int):
    text_config.num_experts = num_experts
    block = Qwen4ExpSparseMoeBlock(text_config)
    nn.quantize(block, class_predicate=make_quant_predicate(weights))
    block.load_weights(list(weights.items()), strict=True)
    mx.eval(block.parameters())
    block.eval()
    return block


#----------------------------------------------------------------------
# 1) hook 시험
# -in : block = 원본 블록, x = 입력 [1, T, hidden], layer_idx
# -out: error:int (0=통과)
#----------------------------------------------------------------------
def test_hook(block, x:mx.array, layer_idx:int)->int:
    error:int = 0

    # 원래 계산
    reference = ORIGINAL_MOE_CALL(block, x)
    mx.eval(reference)

    # hook 계산 (레이어 1개짜리 stats 를 쓰기 위해 레이어 번호를 0 으로 둠)
    stats = ExpertStats(num_layers=1, num_experts=block.num_experts)
    object.__setattr__(block, '_reap_layer', 0)
    object.__setattr__(block, '_reap_stats', stats)
    hooked = reap_moe_call(block, x)
    mx.eval(hooked)
    object.__setattr__(block, '_reap_stats', None)

    max_diff = float(mx.abs(hooked.astype(mx.float32) - reference.astype(mx.float32)).max())
    stats_numpy = stats.to_numpy()
    token_count = x.shape[0] * x.shape[1]
    count_total = int(stats_numpy['cnt'].sum())
    wsum_total = float(stats_numpy['wsum'].sum())

    print(f'*hook 시험 (레이어 {layer_idx}): 출력 최대 차이 {max_diff:.3e}')
    print(f'\t뽑힌 횟수 합 {count_total} (기대 {token_count * block.top_k}), 게이트 합 {wsum_total:.2f} (기대 {token_count}), '
          f'토큰 {stats_numpy["token_count"]} (기대 {token_count})')
    print(f'\t쓰인 전문가 {int((stats_numpy["cnt"] > 0).sum())}/{block.num_experts}, '
          f'REAP 점수 범위 {stats_numpy["sum"].max() / max(stats_numpy["cnt"].max(), 1):.4f} 근처')

    if max_diff != 0.0:
        print('[error]test_hook=>hook 출력이 원래 출력과 다름')
        error = 1001
    if count_total != token_count * block.top_k:
        print('[error]test_hook=>뽑힌 횟수 합이 틀림')
        error = 1002
    if abs(wsum_total - token_count) > 1e-2 * token_count:
        print('[error]test_hook=>게이트 합이 토큰 수와 다름 (다시 정규화 확인)')
        error = 1003
    if stats_numpy['token_count'] != token_count:
        print('[error]test_hook=>토큰 수가 틀림')
        error = 1004
    return error


#----------------------------------------------------------------------
# 2) 자르기 시험
# => 앞쪽 일부 토큰이 고른 전문가를 모두 남기고, 나머지를 채워 K 개를 남김
#    → 그 토큰들은 잘린 블록에서도 같은 8개를 골라야 하고, 출력도 같아야 함
# -in : text_config, weights = 원본 블록 가중치, block = 원본 블록, x, keep_count = K
# -out: error:int (0=통과)
#----------------------------------------------------------------------
def test_prune(text_config, weights:dict, block, x:mx.array, keep_count:int)->int:
    error:int = 0
    num_experts = block.num_experts

    # 1) 원본에서 토큰마다 고른 전문가
    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    inds = mx.argpartition(gates, kth=-block.top_k, axis=-1)[..., -block.top_k:]
    inds_numpy = np.array(inds[0])                               # [T, 8]

    # 2) 앞 토큰부터 고른 전문가를 keep 에 넣다가 K 를 넘기 직전까지 (그 토큰들이 '보호된 토큰')
    keep_set:set = set()
    protected_count:int = 0
    for token_idx in range(inds_numpy.shape[0]):
        token_experts = set(int(e) for e in inds_numpy[token_idx])
        if len(keep_set | token_experts) > keep_count:
            break
        keep_set = keep_set | token_experts
        protected_count += 1

    # 3) 남은 자리는 뒤에서부터 번호로 채움 (보호 토큰과 무관한 전문가)
    for expert_idx in reversed(range(num_experts)):
        if len(keep_set) >= keep_count:
            break
        keep_set.add(expert_idx)
    keep = sorted(keep_set)
    keep_index = mx.array(keep, dtype=mx.int32)

    # 4) 가중치 자르기 (reap_prune 과 같은 규칙: switch_mlp.* 와 gate.* 의 첫 축)
    pruned_weights:dict = {}
    for name, tensor in weights.items():
        is_expert = name.startswith('switch_mlp.')
        is_router = name.startswith('gate.')            # shared_expert_gate.* 는 'gate.' 로 시작 안 함
        if is_expert or is_router:
            pruned_weights[name] = mx.take(tensor, keep_index, axis=0)
        else:
            pruned_weights[name] = tensor

    pruned_block = build_block(text_config=text_config, weights=pruned_weights, num_experts=keep_count)

    # 5) 보호 토큰 출력 비교
    x_protected = x[:, :protected_count]
    reference = ORIGINAL_MOE_CALL(block, x_protected)
    pruned_out = ORIGINAL_MOE_CALL(pruned_block, x_protected)
    mx.eval(reference, pruned_out)

    diff = mx.abs(pruned_out.astype(mx.float32) - reference.astype(mx.float32))
    max_diff = float(diff.max())
    ref_scale = float(mx.abs(reference.astype(mx.float32)).max())
    relative = max_diff / max(ref_scale, 1e-9)

    # 6) 보호 안 된 토큰은 달라져야 정상 (지운 전문가를 쓰던 토큰) — 참고로만 보여 줌
    x_other = x[:, protected_count:]
    other_diff:float = 0.0
    if x_other.shape[1] > 0:
        other_ref = ORIGINAL_MOE_CALL(block, x_other)
        other_pruned = ORIGINAL_MOE_CALL(pruned_block, x_other)
        other_diff = float(mx.abs(other_pruned.astype(mx.float32) - other_ref.astype(mx.float32)).max())

    print(f'*자르기 시험: {num_experts} → {keep_count} 전문가, 보호 토큰 {protected_count}개')
    print(f'\t보호 토큰 출력 최대 차이 {max_diff:.3e} (출력 크기 대비 {relative:.2e}) — 0 에 가까워야 함')
    print(f'\t참고) 나머지 토큰 최대 차이 {other_diff:.3e} — 지운 전문가를 쓰던 토큰이라 달라지는 게 정상')

    if protected_count == 0:
        print('[error]test_prune=>보호 토큰이 없음 (--keep 을 키울 것)')
        error = 1001
    # softmax 분모가 바뀌어도 top-8 다시 정규화 후엔 같은 값 → bf16 반올림 정도 차이만 허용
    if relative > 1e-2:
        print('[error]test_prune=>잘린 블록 출력이 원래와 다름')
        error = 1002
    return error


#----------------------------------------------------------------------
# 3) 토크나이저 시험 => reap_collect 의 encode_sample 로 보정 데이터 5개 토큰화
# -in : src = 모델 폴더
# -out: error:int (0=통과)
#----------------------------------------------------------------------
def test_tokenizer(src:str)->int:
    from mlx_vlm.utils import load_processor
    import reap_collect

    processor = load_processor(src, add_detokenizer=False, trust_remote_code=True)
    tokenizer = processor
    if hasattr(processor, 'tokenizer'):
        tokenizer = processor.tokenizer

    system_prompt = reap_collect.read_config_system_prompt(reap_collect.DEFAULT_CONFIG_TOML)
    rows = reap_collect.read_jsonl(reap_collect.DEFAULT_DATA)

    lengths:list = []
    for row in rows[:5]:
        token_ids = reap_collect.encode_sample(tokenizer=tokenizer, messages=row['messages'], system_prompt=system_prompt)
        lengths.append(len(token_ids))

    # 첫 샘플 앞뒤 모양 보기 (system 이 q2 로 바뀌었는지, thinking 끔 모양인지)
    first_ids = reap_collect.encode_sample(tokenizer=tokenizer, messages=rows[0]['messages'], system_prompt=system_prompt)
    first_text = tokenizer.decode(first_ids)
    print(f'*토크나이저 시험: 5개 길이 {lengths}')
    print(f'\t앞부분: {first_text[:160]!r}')
    print(f'\t뒷부분: {first_text[-200:]!r}')

    error:int = 0
    if '질문에 나온 항목' not in first_text:      # q2 에만 있는 문장
        print('[error]test_tokenizer=>system 프롬프트가 q2 로 안 바뀜')
        error = 1001
    assistant_count = first_text.count('<|im_start|>assistant')
    ends_with_answer = first_text.rstrip().endswith('<|im_end|>')
    if assistant_count != 1 or not ends_with_answer:   # 정답 답변 하나로 끝나야 함 (생성 시작 표시가 또 붙으면 안 됨)
        print(f'[error]test_tokenizer=>끝 모양이 틀림 (assistant {assistant_count}개, im_end 로 끝남:{ends_with_answer})')
        error = 1002
    return error


#----------------------------------------------------------------------
# 메인
#----------------------------------------------------------------------
def main():
    args = parse_args()
    print('=' * 80)
    start_time = time.time()

    # 1) 설정 · 레이어 가중치
    with open(os.path.join(args.src, 'config.json'), 'r', encoding='utf-8') as f:
        config = json.load(f)
    text_config = TextConfig.from_dict(config['text_config'])
    num_experts = int(config['text_config']['num_experts'])
    weights = load_layer_weights(src=args.src, layer_idx=args.layer)
    print(f'*레이어 {args.layer} 텐서 {len(weights)}개 불러옴, 메모리 {mx.get_active_memory() / 1e9:.2f}GB')

    block = build_block(text_config=text_config, weights=weights, num_experts=num_experts)

    # 2) 임의 입력 (실제 hidden 크기와 비슷하게 — RMSNorm 뒤 입력이라 표준정규 정도)
    mx.random.seed(args.seed)
    x = mx.random.normal((1, args.tokens, text_config.hidden_size)).astype(mx.bfloat16)

    errors:list = []
    errors.append(test_hook(block=block, x=x, layer_idx=args.layer))
    errors.append(test_prune(text_config=text_config, weights=weights, block=block, x=x, keep_count=args.keep))
    if args.tokenizer:
        errors.append(test_tokenizer(src=args.src))

    # 3) 결과 모으기
    failed:list = []
    for error in errors:
        if error != 0:
            failed.append(error)

    result_text = '모두 통과'
    if len(failed) > 0:
        result_text = f'실패 {failed}'
    print('=' * 80)
    print(f'*결과: {result_text} ({time.time() - start_time:.1f}초, 최대 메모리 {mx.get_peak_memory() / 1e9:.2f}GB)')

    exit_code = 0
    if len(failed) > 0:
        exit_code = 1
    return exit_code


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
