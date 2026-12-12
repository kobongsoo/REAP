#----------------------------------------------------------------------
# REAP 평가 비교 — AgenticRAG 평가 결과(원본 여러 회차 vs 가지친 판)를 문항끼리 짝지어 비교
# - 설치 : 표준 라이브러리 + numpy (~/mlx/.venv 또는 AgenticRAG/.venv)
# - 실행 :
#     ~/mlx/.venv/bin/python -I scripts/reap_compare.py --base q4p2_1210 q4p2_1211b q4p2_1211c --cand r25_v2
#     ~/mlx/.venv/bin/python -I scripts/reap_compare.py --base q4p2gov_1212 --cand r25_gov r50_gov
# - 출처 : 설계서 plan/REAP_설계서_qwen4_20261211.md 6.6절 (짝지은 부트스트랩, 평균 초는 timings_ms['total'])
#
# 보는 값
# - AC : 판정이 끝난 문항(답 있는 문항)의 Answer Correctness 평균, 원본은 회차들의 문항별 평균을 씀
# - 차이 95% 구간 : 문항을 다시 뽑는 부트스트랩 10,000번 (같은 문항끼리 짝지어 차이를 냄)
# - 유형별(single · multi · reasoning) AC, 평균 초(total), 답 있는 문항을 거절한 수, 답 없는 문항을 거절 못 한 수
#----------------------------------------------------------------------

import os
import sys
import json
import argparse

import numpy as np                       # pip install numpy


RUNS_DIR = '/Volumes/데이터/project/AgenticRAG/eval/runs'   # AgenticRAG 평가 결과 폴더
BOOTSTRAP_COUNT = 10000                                     # 부트스트랩 반복 수
BOOTSTRAP_SEED = 0                                          # 부트스트랩 시드 (결과 재현용)


#----------------------------------------------------------------------
# 명령줄 옵션
# -out: args:argparse.Namespace
#----------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description='REAP 평가 비교 (짝지은 부트스트랩)')
    parser.add_argument('--base', nargs='+', required=True, help='원본 실행 이름들 (여러 회차면 문항별 평균)')
    parser.add_argument('--cand', nargs='+', required=True, help='비교할 실행 이름들 (각각 원본과 비교)')
    parser.add_argument('--runs-dir', default=RUNS_DIR, help='평가 결과 폴더')
    args = parser.parse_args()
    return args


#----------------------------------------------------------------------
# 실행 하나 읽기 => 문항별 AC(판정 파일) + 시간 · 거절(실행 파일)
# -in : runs_dir, name = 'r25_v2'
# -out: run:dict = {'ac':{문항id:점수}, 'type':{문항id:유형}, 'summary':{...}, 'rows':[실행 결과 줄...]}
#----------------------------------------------------------------------
def load_run(runs_dir:str, name:str)->dict:
    ac_path = os.path.join(runs_dir, f'{name}.ac.json')
    jsonl_path = os.path.join(runs_dir, f'{name}.jsonl')
    assert os.path.exists(ac_path), f'{ac_path} is missing (eval score 를 먼저 돌릴 것)'

    with open(ac_path, 'r', encoding='utf-8') as f:
        ac_data = json.load(f)

    ac_by_id:dict = {}
    type_by_id:dict = {}
    for item_id, item in ac_data['items'].items():
        ac_by_id[item_id] = float(item['ac'])
        type_by_id[item_id] = item.get('type', '')

    rows:list = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip() == '':
                continue
            rows.append(json.loads(line))

    run = {'ac': ac_by_id, 'type': type_by_id, 'summary': ac_data['summary'], 'rows': rows}
    return run


#----------------------------------------------------------------------
# 실행 결과 줄에서 시간 · 거절 지표 뽑기
# -in : rows = 실행 결과 줄 목록
# -out: stats:dict = {'mean_sec', 'p90_sec', 'wrong_refusal'(답 있는데 거절), 'leak'(답 없는데 거절 안 함), 'count'}
#----------------------------------------------------------------------
def run_stats(rows:list)->dict:
    seconds:list = []
    wrong_refusal:int = 0
    leak:int = 0
    for row in rows:
        total_ms = row.get('timings_ms', {}).get('total')   # 평균 초는 total 로 (단계 합 + total 을 더하면 2배가 됨)
        if total_ms is not None:
            seconds.append(total_ms / 1000.0)
        is_answerable = bool(row.get('answerable', True))
        is_refused = bool(row.get('refused', False))
        if is_answerable and is_refused:
            wrong_refusal += 1
        if not is_answerable and not is_refused:
            leak += 1

    stats = {
        'mean_sec': float(np.mean(seconds)) if len(seconds) > 0 else 0.0,
        'p90_sec': float(np.percentile(seconds, 90)) if len(seconds) > 0 else 0.0,
        'wrong_refusal': wrong_refusal,
        'leak': leak,
        'count': len(rows),
    }
    return stats


#----------------------------------------------------------------------
# 짝지은 부트스트랩 => 문항을 다시 뽑아 (비교 − 원본) 평균 차이의 95% 구간
# -in : diffs:np.ndarray = 문항별 차이
# -out: low:float, high:float
#----------------------------------------------------------------------
def paired_bootstrap(diffs:np.ndarray):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    question_count = len(diffs)
    means:list = []
    for repeat in range(BOOTSTRAP_COUNT):
        picked = rng.integers(0, question_count, question_count)   # 문항 번호를 복원 추출
        means.append(diffs[picked].mean())
    low = float(np.percentile(means, 2.5))
    high = float(np.percentile(means, 97.5))
    return low, high


#----------------------------------------------------------------------
# 메인
#----------------------------------------------------------------------
def main():
    args = parse_args()

    # 1) 원본 회차들 읽기 → 문항별 평균 AC
    base_runs:list = []
    for name in args.base:
        base_runs.append(load_run(runs_dir=args.runs_dir, name=name))

    common_ids = set(base_runs[0]['ac'].keys())
    for run in base_runs[1:]:
        common_ids = common_ids & set(run['ac'].keys())

    base_ac:dict = {}
    for item_id in common_ids:
        scores:list = []
        for run in base_runs:
            scores.append(run['ac'][item_id])
        base_ac[item_id] = float(np.mean(scores))
    type_by_id = base_runs[0]['type']

    # 원본 시간 · 거절 지표 (회차 평균)
    base_stats_list:list = []
    for run in base_runs:
        base_stats_list.append(run_stats(run['rows']))
    base_mean_sec = float(np.mean([s['mean_sec'] for s in base_stats_list]))
    base_wrong_refusal = float(np.mean([s['wrong_refusal'] for s in base_stats_list]))
    base_leak = float(np.mean([s['leak'] for s in base_stats_list]))

    print('=' * 80)
    base_each = ' · '.join(f'{run["summary"]["ac"]:.3f}' for run in base_runs)
    print(f'*원본 {args.base}: 회차별 AC {base_each}, 문항 {len(common_ids)}개')

    # 2) 비교 실행마다 짝지어 비교
    for cand_name in args.cand:
        cand_run = load_run(runs_dir=args.runs_dir, name=cand_name)
        ids = sorted(common_ids & set(cand_run['ac'].keys()))

        base_scores = np.array([base_ac[item_id] for item_id in ids])
        cand_scores = np.array([cand_run['ac'][item_id] for item_id in ids])
        diffs = cand_scores - base_scores
        low, high = paired_bootstrap(diffs)

        print('-' * 80)
        print(f'*{cand_name}: AC {cand_scores.mean():.3f} (원본 {base_scores.mean():.3f}), '
              f'차이 {diffs.mean():+.3f} [{low:+.3f}, {high:+.3f}] (문항 {len(ids)}개)')

        # 유형별
        for question_type in ['single', 'multi', 'reasoning']:
            type_ids:list = []
            for index, item_id in enumerate(ids):
                if type_by_id.get(item_id) == question_type:
                    type_ids.append(index)
            if len(type_ids) == 0:
                continue
            type_base = base_scores[type_ids].mean()
            type_cand = cand_scores[type_ids].mean()
            print(f'\t{question_type:9s} {len(type_ids):>2}문항: {type_cand:.3f} (원본 {type_base:.3f}, {type_cand - type_base:+.3f})')

        # 시간 · 거절
        cand_stats = run_stats(cand_run['rows'])
        print(f'\t평균 {cand_stats["mean_sec"]:.1f}초 (원본 {base_mean_sec:.1f}초), p90 {cand_stats["p90_sec"]:.1f}초')
        print(f'\t답 있는데 거절 {cand_stats["wrong_refusal"]} (원본 평균 {base_wrong_refusal:.1f}), '
              f'답 없는데 거절 못 함 {cand_stats["leak"]} (원본 평균 {base_leak:.1f})')

        # 크게 오르내린 문항 (±0.2 이상)
        moved:list = []
        for index, item_id in enumerate(ids):
            if abs(diffs[index]) >= 0.2:
                moved.append((diffs[index], item_id))
        moved.sort()
        moved_text:list = []
        for diff_value, item_id in moved:
            moved_text.append(f'{item_id} {diff_value:+.2f}')
        print(f'\t±0.2 이상 바뀐 문항 {len(moved)}개: {", ".join(moved_text)}')
    return 0


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
