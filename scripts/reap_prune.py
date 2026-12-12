#----------------------------------------------------------------------
# REAP 2단계 — 점수(scores.npz)로 qwen4 전문가를 비율만큼 지운 새 모델 폴더 만들기 (4bit 그대로 자르기)
# - 설치 : ~/mlx/.venv (mlx-vlm 0.8.3) — 따로 설치할 것 없음
# - 실행 (미리보기, 파일 안 씀) :
#     ~/mlx/.venv/bin/python -I scripts/reap_prune.py --ratio 50 --dry-run
# - 실행 (50% 판 + SSD 판까지) :
#     ~/mlx/.venv/bin/python -I scripts/reap_prune.py --ratio 50 --make-ssd
# - 출처 : 설계서 plan/REAP_설계서_qwen4_20261211.md 6.4 · 6.5절
#
# 하는 일
# 1) 레이어마다 REAP 점수 상위 K 개 전문가 번호(keep) 고르기 (동점이면 뽑힌 횟수가 많은 쪽)
# 2) 원본 safetensors 파일마다:
#    - 전문가 · 라우터 · MTP 가 없는 파일(n-gram 표만 든 1 · 2번) → 하드 링크 (디스크 추가 사용 없음)
#    - 있는 파일 → 전문가 텐서(switch_mlp.*)와 라우터(mlp.gate.*)의 첫 번째 축을 keep 으로 잘라 새로 씀,
#                  MTP(mtp.*) 는 뺌 (mlx-vlm 이 불러올 때 어차피 버림, 점수도 못 모음)
# 3) model.safetensors.index.json · config.json(num_experts=K) 다시 쓰기, 나머지 파일 복사
# 4) (--make-ssd) n-gram 표를 SSD 에서 읽는 서버용 판 만들기 (8085 서버가 쓰는 방식과 같음)
#
# 주의
# - 4bit 묶음(U32) · scales · biases 모두 첫 번째 축이 전문가 번호라서 그대로 자르면 됨 (다시 양자화 안 함)
# - 원본 폴더는 건드리지 않음 (읽기만 + 하드 링크)
# - 파일 하나씩(최대 약 5GB) 메모리에 올려 처리 → 8085 서버가 돌고 있어도 실행 가능 (남은 메모리 10GB 이상 권장)
#----------------------------------------------------------------------

import os
import re
import sys
import json
import time
import shutil
import struct
import argparse

import numpy as np                       # pip install numpy
import mlx.core as mx                    # mlx-vlm 설치 시 같이 설치됨

# python -I(격리 모드)는 스크립트 폴더를 import 경로에 넣지 않음 → 같은 폴더의 reap_common 을 찾도록 직접 넣음
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reap_common import reap_score       # 같은 폴더의 공통 모듈


#----------------------------------------------------------------------
# 전역 설정값 (기본값)
#----------------------------------------------------------------------
REAP_ROOT = '/Volumes/데이터/project/REAP'                       # REAP 작업 폴더
DEFAULT_SRC = '/Volumes/데이터/model/qwen4-35b-a3b'               # 원본 모델 (n-gram 표가 든 파일 포함)
MODEL_ROOT = '/Volumes/데이터/model'                              # 결과 모델을 둘 곳

# 텐서 이름 규칙 (qwen4 oQ4e 변환본 기준, 2026-12-11 확인)
#   language_model.model.layers.{i}.mlp.switch_mlp.{gate,up,down}_proj.{weight,scales,biases}  [E, ...]
#   language_model.model.layers.{i}.mlp.gate.weight                                            [E, hidden] (라우터)
#   => mlp.shared_expert_gate.* 는 공유 전문가 게이트라서 자르면 안 됨 (정규식에서 '.mlp.gate.' 로 구분)
EXPERT_KEY_PATTERN = re.compile(r'^language_model\.model\.layers\.(\d+)\.mlp\.switch_mlp\.')
ROUTER_KEY_PATTERN = re.compile(r'^language_model\.model\.layers\.(\d+)\.mlp\.gate\.(weight|scales|biases)$')
MTP_KEY_PREFIX = 'mtp.'

# 결과 폴더로 복사하지 않을 파일
SKIP_COPY_NAMES = ['.DS_Store', 'model.safetensors.index.json', 'config.json']


#----------------------------------------------------------------------
# 명령줄 옵션
# -out: args:argparse.Namespace
#----------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description='REAP 가지치기 (qwen4, 4bit 그대로 자르기)')
    parser.add_argument('--src', default=DEFAULT_SRC, help='원본 모델 폴더')
    parser.add_argument('--scores', default=os.path.join(REAP_ROOT, 'work', 'scores.npz'), help='reap_collect 결과')
    parser.add_argument('--state', default='', help='reap_collect 의 state.json (기본: scores 와 같은 폴더)')
    parser.add_argument('--ratio', type=int, required=True, help='지울 비율 %% (25 → 256 중 64개 지움, 50 → 128개 지움)')
    parser.add_argument('--out', default='', help='결과 폴더 (기본: /Volumes/데이터/model/qwen4-35b-a3b-reap{ratio})')
    parser.add_argument('--allow-partial', action='store_true', help='점수 모으기가 끝나지 않은 체크포인트도 허용 (시험용)')
    parser.add_argument('--make-ssd', action='store_true', help='n-gram 표를 SSD 에서 읽는 서버용 판(-ssd)도 만듦')
    parser.add_argument('--dry-run', action='store_true', help='무엇을 할지만 보여 주고 파일은 안 씀')
    args = parser.parse_args()
    return args


#----------------------------------------------------------------------
# safetensors 헤더만 읽기 (텐서 이름 · 모양 · dtype, 데이터는 안 읽음)
# -in : path = safetensors 파일 경로
# -out: header:dict = {텐서이름: {'dtype','shape','data_offsets'}, '__metadata__': {...}}
#----------------------------------------------------------------------
def read_safetensors_header(path:str)->dict:
    with open(path, 'rb') as f:
        header_size = struct.unpack('<Q', f.read(8))[0]   # 앞 8바이트 = 헤더 길이 (little endian)
        header_bytes = f.read(header_size)
    header = json.loads(header_bytes)
    return header


#----------------------------------------------------------------------
# 레이어마다 남길 전문가 번호 고르기
# -in : stats_sum, stats_cnt = [L, E] (reap_collect 결과)
# -in : keep_count = 남길 개수 K
# -out: keep:list[list[int]] = 레이어마다 남길 번호 (오름차순)
#----------------------------------------------------------------------
def choose_keep_experts(stats_sum:np.ndarray, stats_cnt:np.ndarray, keep_count:int)->list:
    num_layers, num_experts = stats_sum.shape
    assert 0 < keep_count <= num_experts, f'keep_count is wrong'

    reap = reap_score(stats_sum=stats_sum, stats_cnt=stats_cnt)   # [L, E]

    keep:list = []
    for layer_idx in range(num_layers):
        # 1) (REAP 점수, 뽑힌 횟수, -번호) 순으로 큰 것부터 정렬
        #    => 점수가 같으면 많이 뽑힌 쪽, 그것도 같으면 번호가 작은 쪽을 남김 (결과가 매번 같게)
        candidates:list = []
        for expert_idx in range(num_experts):
            candidates.append((reap[layer_idx, expert_idx], stats_cnt[layer_idx, expert_idx], -expert_idx))
        candidates.sort(reverse=True)

        # 2) 상위 K 개의 번호
        top_experts:list = []
        for candidate in candidates[:keep_count]:
            top_experts.append(-candidate[2])

        # 3) 오름차순 정렬 (원래 순서 유지 — 라우터 행과 전문가 텐서를 같은 순서로 자르기 위함)
        top_experts.sort()
        keep.append(top_experts)
    return keep


#----------------------------------------------------------------------
# 이 텐서를 어떻게 처리할지 결정
# -in : key = 텐서 이름
# -out: action:str = 'slice'(첫 축을 잘라냄) | 'drop'(뺌) | 'keep'(그대로)
# -out: layer_idx:int = slice 일 때 레이어 번호, 아니면 -1
#----------------------------------------------------------------------
def classify_tensor(key:str):
    #-------------------------------------------------------------------
    if key.startswith(MTP_KEY_PREFIX):          # MTP 층 → 뺌
        return 'drop', -1
    #-------------------------------------------------------------------
    expert_match = EXPERT_KEY_PATTERN.match(key)
    if expert_match is not None:                # 전문가 텐서 → 자름
        return 'slice', int(expert_match.group(1))
    #-------------------------------------------------------------------
    router_match = ROUTER_KEY_PATTERN.match(key)
    if router_match is not None:                # 라우터 → 자름 (행 = 전문가)
        return 'slice', int(router_match.group(1))
    #-------------------------------------------------------------------
    return 'keep', -1                           # 나머지 → 그대로


#----------------------------------------------------------------------
# 파일 하나 처리 계획 세우기 (헤더만 보고)
# -in : header = read_safetensors_header 결과
# -out: plan:dict = {'slice':[이름...], 'drop':[...], 'keep':[...]}
#----------------------------------------------------------------------
def plan_file(header:dict)->dict:
    plan:dict = {'slice': [], 'drop': [], 'keep': []}
    for key in header:
        if key == '__metadata__':
            continue
        action, layer_idx = classify_tensor(key)
        plan[action].append(key)
    return plan


#----------------------------------------------------------------------
# 파일 하나 다시 쓰기 (전문가 · 라우터 자르기, MTP 빼기)
# -in : src_path, dst_path = 원본 · 결과 safetensors 경로
# -in : keep = 레이어마다 남길 번호
# -in : num_experts = 원래 전문가 수 (256) — 첫 축 크기 확인용
# -out: kept_keys:list = 결과 파일에 들어간 텐서 이름
#----------------------------------------------------------------------
def rewrite_file(src_path:str, dst_path:str, keep:list, num_experts:int)->list:
    # 1) 파일 전체 불러오기 (mx.load 는 dtype 을 그대로 유지: U32 4bit 묶음 · BF16)
    tensors, metadata = mx.load(src_path, return_metadata=True)

    # 2) 텐서마다 처리
    new_tensors:dict = {}
    for key, tensor in tensors.items():
        action, layer_idx = classify_tensor(key)
        #-------------------------------------------------------------------
        if action == 'drop':          # MTP → 결과에 넣지 않음
            continue
        #-------------------------------------------------------------------
        elif action == 'slice':       # 첫 축(전문가 번호)에서 keep 만 골라냄
            assert tensor.shape[0] == num_experts, f'{key} first axis is not num_experts ({tensor.shape})'
            keep_index = mx.array(keep[layer_idx], dtype=mx.int32)
            new_tensors[key] = mx.take(tensor, keep_index, axis=0)
        #-------------------------------------------------------------------
        else:                         # 그대로
            new_tensors[key] = tensor

    # 3) 저장 (임시 이름으로 쓰고 바꿈 — 도중에 멈추면 반쯤 쓴 파일이 남지 않게)
    tmp_path = dst_path + '.tmp.safetensors'
    mx.eval(list(new_tensors.values()))
    mx.save_safetensors(tmp_path, new_tensors, metadata=metadata)
    os.replace(tmp_path, dst_path)

    kept_keys = list(new_tensors.keys())

    # 4) 메모리 정리 (다음 파일 전에)
    del tensors
    del new_tensors
    mx.clear_cache()
    return kept_keys


#----------------------------------------------------------------------
# 결과 파일 검사 => 전문가 · 라우터 텐서의 첫 축이 K 인지, MTP 가 없는지 헤더로 확인
# -in : out_dir, file_names = 확인할 safetensors 파일들, keep_count = K
# -out: error:int (0=정상, 1001=모양 틀림, 1002=MTP 남음)
#----------------------------------------------------------------------
def verify_output(out_dir:str, file_names:list, keep_count:int)->int:
    error:int = 0
    slice_count:int = 0
    for file_name in file_names:
        header = read_safetensors_header(os.path.join(out_dir, file_name))
        for key, info in header.items():
            if key == '__metadata__':
                continue
            action, layer_idx = classify_tensor(key)
            if action == 'drop':
                print(f'[error]verify_output=>MTP 텐서가 남음 {key}')
                error = 1002
            if action == 'slice':
                slice_count += 1
                if info['shape'][0] != keep_count:
                    print(f'[error]verify_output=>{key} 첫 축 {info["shape"][0]} != {keep_count}')
                    error = 1001
    print(f'*검사: 자른 텐서 {slice_count}개 모두 첫 축 {keep_count} — {"정상" if error == 0 else "문제 있음"}')
    return error


#----------------------------------------------------------------------
# SSD 판 만들기 (n-gram 표를 SSD 에서 필요한 행만 읽는 서버용 폴더)
# => start-server-qwen4.sh 의 원본 → -ssd 만드는 방법과 같음
# -in : out_dir = 가지친 모델 폴더, ssd_dir = 만들 SSD 판 폴더
#----------------------------------------------------------------------
def make_ssd_version(out_dir:str, ssd_dir:str):
    from mlx_vlm.models.qwen4_exp.ple_storage import prepare_external_ple_model

    if os.path.exists(ssd_dir):
        print(f'[info]SSD 판이 이미 있음 — 건너뜀 ({ssd_dir})')
        return
    prepare_external_ple_model(out_dir, ssd_dir)

    # prepare 는 하위 폴더를 복사하지 않음 → chat_template 이 든 tokenizer-compat 복사 (없으면 채팅 형식이 깨짐)
    compat_src = os.path.join(out_dir, 'tokenizer-compat')
    compat_dst = os.path.join(ssd_dir, 'tokenizer-compat')
    if os.path.isdir(compat_src) and not os.path.exists(compat_dst):
        shutil.copytree(compat_src, compat_dst)
    print(f'*SSD 판:{ssd_dir}')


#----------------------------------------------------------------------
# 메인 => 점수 읽기 → keep 고르기 → 파일별 처리(링크 / 다시 쓰기) → index · config → 검사 → (SSD 판)
#----------------------------------------------------------------------
def main():
    args = parse_args()
    assert 0 < args.ratio < 100, f'ratio is wrong'

    print('=' * 80)
    start_time = time.time()

    #==============================================================
    # 1) 점수 · 상태 읽기
    #==============================================================
    state_path = args.state
    if state_path == '':
        state_path = os.path.join(os.path.dirname(args.scores), 'state.json')
    with open(state_path, 'r', encoding='utf-8') as f:
        state = json.load(f)
    is_finished = bool(state.get('finished'))
    if not is_finished and not args.allow_partial:
        print(f'[error]main=>점수 모으기가 아직 안 끝남 ({state.get("done")}/{state.get("sample_order_size")}). '
              f'시험이면 --allow-partial')
        return 1001

    loaded = np.load(args.scores)
    stats_sum = loaded['sum']
    stats_cnt = loaded['cnt']
    num_layers, num_experts = stats_sum.shape
    print(f'*점수:{args.scores} [{num_layers} 레이어 × {num_experts} 전문가], 샘플 {state.get("done")}개, '
          f'토큰 {int(loaded["token_count"]):,}, 끝남:{is_finished}')

    #==============================================================
    # 2) 남길 전문가 고르기
    #==============================================================
    remove_count = round(num_experts * args.ratio / 100)   # 지울 개수 (50% → 128)
    keep_count = num_experts - remove_count                 # 남길 개수 K
    keep = choose_keep_experts(stats_sum=stats_sum, stats_cnt=stats_cnt, keep_count=keep_count)

    # 남기는 쪽이 원래 점수 · 빈도의 몇 %를 차지하는지 (높을수록 잃는 게 적음)
    total_sum = stats_sum.sum()
    total_cnt = stats_cnt.sum()
    kept_sum:float = 0.0
    kept_cnt:float = 0.0
    for layer_idx in range(num_layers):
        kept_sum += stats_sum[layer_idx, keep[layer_idx]].sum()
        kept_cnt += stats_cnt[layer_idx, keep[layer_idx]].sum()
    print(f'*비율:{args.ratio}% → 레이어마다 {num_experts} 중 {keep_count}개 남김 ({remove_count}개 지움)')
    print(f'*남는 쪽 몫: REAP 기여 {kept_sum / max(total_sum, 1e-9) * 100:.1f}%, 뽑힌 횟수 {kept_cnt / max(total_cnt, 1e-9) * 100:.1f}%')

    #==============================================================
    # 3) 파일별 계획 (헤더만 읽음)
    #==============================================================
    out_dir = args.out
    if out_dir == '':
        out_dir = os.path.join(MODEL_ROOT, f'qwen4-35b-a3b-reap{args.ratio}')

    index_path = os.path.join(args.src, 'model.safetensors.index.json')
    with open(index_path, 'r', encoding='utf-8') as f:
        index = json.load(f)
    shard_names = sorted(set(index['weight_map'].values()))

    file_plans:dict = {}
    for shard_name in shard_names:
        header = read_safetensors_header(os.path.join(args.src, shard_name))
        plan = plan_file(header)
        file_plans[shard_name] = plan
        needs_rewrite = len(plan['slice']) > 0 or len(plan['drop']) > 0
        how = '다시 씀' if needs_rewrite else '하드 링크'
        print(f'\t{shard_name}: 자름 {len(plan["slice"])} · 뺌 {len(plan["drop"])} · 그대로 {len(plan["keep"])} → {how}')

    print(f'*결과 폴더:{out_dir}')
    if args.dry_run:
        print('[info]--dry-run — 파일은 쓰지 않음')
        return 0

    if os.path.exists(out_dir):
        print(f'[error]main=>결과 폴더가 이미 있음 ({out_dir}). 지우고 다시 하거나 --out 을 바꿀 것')
        return 1002
    os.makedirs(out_dir)

    #==============================================================
    # 4) 파일별 처리
    #==============================================================
    new_weight_map:dict = {}
    total_size:int = 0
    for shard_name in shard_names:
        src_path = os.path.join(args.src, shard_name)
        dst_path = os.path.join(out_dir, shard_name)
        plan = file_plans[shard_name]
        needs_rewrite = len(plan['slice']) > 0 or len(plan['drop']) > 0
        file_start = time.time()

        if needs_rewrite:
            kept_keys = rewrite_file(src_path=src_path, dst_path=dst_path, keep=keep, num_experts=num_experts)
        else:
            os.link(src_path, dst_path)          # 하드 링크 (같은 디스크라 추가 용량 없음)
            kept_keys = plan['keep']

        for key in kept_keys:
            new_weight_map[key] = shard_name

        # total_size = 텐서 데이터 바이트 합 (헤더 제외) — 결과 파일 헤더에서 계산
        header = read_safetensors_header(dst_path)
        for key, info in header.items():
            if key == '__metadata__':
                continue
            total_size += info['data_offsets'][1] - info['data_offsets'][0]

        file_gb = os.path.getsize(dst_path) / 1e9
        print(f'[info]\t{shard_name} {"다시 씀" if needs_rewrite else "링크"} {file_gb:.2f}GB '
              f'({time.time() - file_start:.1f}초)', flush=True)

    #==============================================================
    # 5) index.json · config.json 다시 쓰기, 나머지 파일 복사
    #==============================================================
    new_index = {'metadata': dict(index.get('metadata', {})), 'weight_map': new_weight_map}
    new_index['metadata']['total_size'] = total_size
    with open(os.path.join(out_dir, 'model.safetensors.index.json'), 'w', encoding='utf-8') as f:
        json.dump(new_index, f, indent=2)

    with open(os.path.join(args.src, 'config.json'), 'r', encoding='utf-8') as f:
        config = json.load(f)
    config['text_config']['num_experts'] = keep_count       # 레이어당 전문가 수만 바꿈 (top-8 은 그대로)
    with open(os.path.join(out_dir, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    for name in os.listdir(args.src):
        src_item = os.path.join(args.src, name)
        dst_item = os.path.join(out_dir, name)
        is_skip = name in SKIP_COPY_NAMES or name.endswith('.safetensors') or os.path.exists(dst_item)
        if is_skip:
            continue
        if os.path.isdir(src_item):
            shutil.copytree(src_item, dst_item)            # tokenizer-compat 등
        else:
            shutil.copy2(src_item, dst_item)               # tokenizer · processor 파일 등

    # 무엇을 남겼는지 기록 (나중에 추적용)
    reap_info = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'source_model': os.path.abspath(args.src),
        'scores': os.path.abspath(args.scores),
        'collect_state': state,
        'ratio_percent': args.ratio,
        'num_experts_before': int(num_experts),
        'num_experts_after': int(keep_count),
        'kept_reap_share': float(kept_sum / max(total_sum, 1e-9)),
        'kept_count_share': float(kept_cnt / max(total_cnt, 1e-9)),
        'mtp': 'removed',
        'keep': keep,
    }
    with open(os.path.join(out_dir, 'reap_info.json'), 'w', encoding='utf-8') as f:
        json.dump(reap_info, f, ensure_ascii=False, indent=1)
    keep_record_path = os.path.join(os.path.dirname(args.scores), f'keep_r{args.ratio}.json')
    with open(keep_record_path, 'w', encoding='utf-8') as f:
        json.dump(keep, f)

    #==============================================================
    # 6) 검사 · (SSD 판)
    #==============================================================
    error = verify_output(out_dir=out_dir, file_names=shard_names, keep_count=keep_count)
    if error != 0:
        return error

    if args.make_ssd:
        make_ssd_version(out_dir=out_dir, ssd_dir=out_dir + '-ssd')

    elapsed_time = '{:.1f}'.format(time.time() - start_time)
    print('=' * 80)
    print(f'*끝: {out_dir} (텐서 {total_size / 1e9:.2f}GB, {elapsed_time}초)')
    return 0


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
