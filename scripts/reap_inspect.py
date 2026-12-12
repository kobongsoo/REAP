#----------------------------------------------------------------------
# REAP 점수 확인 — 진행 상황과 "몇 % 지우면 얼마나 잃는지" 를 표로 보여 줌 (가지치기 비율 정하기 전에 봄)
# - 설치 : ~/mlx/.venv (numpy 만 씀, 모델 안 불러옴 → 8085 가 돌고 있어도 실행 가능)
# - 실행 : ~/mlx/.venv/bin/python -I scripts/reap_inspect.py
#          ~/mlx/.venv/bin/python -I scripts/reap_inspect.py --ratios 25 40 50 --per-layer
# - 출처 : 설계서 plan/REAP_설계서_qwen4_20261211.md 6.2 · 6.4절
#
# 보는 값
# - 남는 쪽 REAP 몫 : 남길 전문가들의 Σ(게이트×‖출력‖) / 전체 — 100% 에 가까울수록 출력 변화가 작음
# - 남는 쪽 빈도 몫 : 남길 전문가들이 뽑힌 횟수 / 전체 — 지운 전문가로 가던 라우팅이 얼마나 되는지
# - 안 쓰인 전문가 : 보정 데이터에서 한 번도 안 뽑힌 전문가 수 (지워도 이 데이터에선 손실 0)
#----------------------------------------------------------------------

import os
import sys
import json
import argparse

import numpy as np                       # pip install numpy

# python -I(격리 모드)는 스크립트 폴더를 import 경로에 넣지 않음 → 같은 폴더의 reap_common 을 찾도록 직접 넣음
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reap_common import reap_score       # 같은 폴더의 공통 모듈


REAP_ROOT = '/Volumes/데이터/project/REAP'   # REAP 작업 폴더


#----------------------------------------------------------------------
# 명령줄 옵션
# -out: args:argparse.Namespace
#----------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description='REAP 점수 확인')
    parser.add_argument('--work', default=os.path.join(REAP_ROOT, 'work'), help='scores.npz · state.json 폴더')
    parser.add_argument('--ratios', type=int, nargs='+', default=[25, 50], help='살펴볼 지우기 비율들 (%%)')
    parser.add_argument('--per-layer', action='store_true', help='레이어별 값도 보여 줌')
    args = parser.parse_args()
    return args


#----------------------------------------------------------------------
# 한 레이어에서 상위 K 개를 남길 때 남는 몫
# -in : layer_sum, layer_cnt = [E] (한 레이어)
# -in : keep_count = K
# -out: reap_share:float, count_share:float (0~1)
#----------------------------------------------------------------------
def layer_kept_share(layer_sum:np.ndarray, layer_cnt:np.ndarray, keep_count:int):
    layer_reap = reap_score(stats_sum=layer_sum[None], stats_cnt=layer_cnt[None])[0]   # [E]

    # REAP 점수 큰 순서 (reap_prune 과 같은 기준: 점수 → 빈도)
    order = np.lexsort((-layer_cnt, -layer_reap))    # lexsort 는 마지막 키가 1순위 → 점수 내림차순, 같으면 빈도 내림차순
    keep_index = order[:keep_count]

    total_sum = max(layer_sum.sum(), 1e-12)
    total_cnt = max(layer_cnt.sum(), 1e-12)
    reap_share = layer_sum[keep_index].sum() / total_sum
    count_share = layer_cnt[keep_index].sum() / total_cnt
    return float(reap_share), float(count_share)


#----------------------------------------------------------------------
# 메인
#----------------------------------------------------------------------
def main():
    args = parse_args()

    # 1) 상태 · 점수 읽기
    state_path = os.path.join(args.work, 'state.json')
    scores_path = os.path.join(args.work, 'scores.npz')
    if not os.path.exists(scores_path):
        print(f'[error]main=>점수 파일이 없음 ({scores_path})')
        return 1001

    with open(state_path, 'r', encoding='utf-8') as f:
        state = json.load(f)
    loaded = np.load(scores_path)
    stats_sum = loaded['sum']
    stats_cnt = loaded['cnt']
    num_layers, num_experts = stats_sum.shape

    print('=' * 80)
    print(f'*진행: {state.get("done")}/{state.get("sample_order_size")} 샘플, 토큰 {int(loaded["token_count"]):,}, '
          f'끝남:{state.get("finished")}, 저장 {state.get("saved_at")}, 건너뜀 {len(state.get("skipped", []))}')

    # 2) 안 쓰인 전문가
    never_used_per_layer = (stats_cnt == 0).sum(axis=1)   # [L]
    print(f'*한 번도 안 뽑힌 전문가: 전체 {int(never_used_per_layer.sum())} / {num_layers * num_experts}, '
          f'레이어당 최소 {int(never_used_per_layer.min())} · 최대 {int(never_used_per_layer.max())}')

    # 3) 비율별 남는 몫 (레이어 평균 · 최저)
    print('-' * 80)
    print(f'{"지우기":>6} {"남김":>5} | {"REAP 몫 평균":>12} {"최저(레이어)":>14} | {"빈도 몫 평균":>12} {"최저(레이어)":>14}')
    for ratio in args.ratios:
        keep_count = num_experts - round(num_experts * ratio / 100)
        reap_shares:list = []
        count_shares:list = []
        for layer_idx in range(num_layers):
            reap_share, count_share = layer_kept_share(layer_sum=stats_sum[layer_idx], layer_cnt=stats_cnt[layer_idx],
                                                       keep_count=keep_count)
            reap_shares.append(reap_share)
            count_shares.append(count_share)
        worst_reap_layer = int(np.argmin(reap_shares))
        worst_count_layer = int(np.argmin(count_shares))
        print(f'{ratio:>5}% {keep_count:>5} | {np.mean(reap_shares) * 100:>11.1f}% '
              f'{min(reap_shares) * 100:>8.1f}% ({worst_reap_layer:>2}) | '
              f'{np.mean(count_shares) * 100:>11.1f}% {min(count_shares) * 100:>8.1f}% ({worst_count_layer:>2})')

        # 레이어별 값 (옵션)
        if args.per_layer:
            for layer_idx in range(num_layers):
                print(f'\t레이어 {layer_idx:>2}: REAP 몫 {reap_shares[layer_idx] * 100:5.1f}% · '
                      f'빈도 몫 {count_shares[layer_idx] * 100:5.1f}% · 안 쓰임 {int(never_used_per_layer[layer_idx])}')
    return 0


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
