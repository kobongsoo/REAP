#----------------------------------------------------------------------
# REAP 1단계 — 한국어 RAG 보정 데이터로 qwen4 MoE 전문가 점수 모으기 (중단 · 재개 가능)
# - 설치 : ~/mlx/.venv (mlx-vlm 0.8.3) — 따로 설치할 것 없음
# - 실행 (처음) :
#     cd /Volumes/데이터/project/REAP && ulimit -n 65536 && \
#     nohup caffeinate -i ~/mlx/.venv/bin/python -I -u scripts/reap_collect.py >> work/run.log 2>&1 &
# - 실행 (이어서) : 위 명령에 --resume 을 붙임
# - 시험 (2개만) : ~/mlx/.venv/bin/python -I -u scripts/reap_collect.py --limit 2 --work work_test
# - 출처 : REAP 논문 arXiv 2510.13999 / 설계서 plan/REAP_설계서_qwen4_20261211.md 6.1~6.3절
#
# 주의
# - 8085 qwen4 서버와 함께 돌리지 말 것 (48GB 에서 둘 다 약 25GB 씀) → 돌리기 전에 8085 를 멈춤
# - SSD 판 모델(n-gram 표를 SSD 에서 읽음)은 파일을 384개 넘게 열어서 ulimit -n 을 올려야 함
# - 출력: work/scores.npz (sum · cnt · wsum, [40, 256]) · work/state.json (어디까지 했는지)
#   => N 개 샘플마다 저장(임시 파일에 쓰고 이름 바꾸기), 멈춰도 잃는 것은 최대 N 개 샘플
#----------------------------------------------------------------------

import os
import sys
import json
import time
import random
import signal
import hashlib
import argparse
import tomllib                           # 파이썬 3.11+ 표준 라이브러리 (config.toml 읽기)

import numpy as np                       # pip install numpy
import mlx.core as mx                    # mlx-vlm 설치 시 같이 설치됨

from mlx_vlm import load                 # pip install mlx-vlm (0.8.3 이상, qwen4_moe 지원)
from mlx_vlm.models.cache import make_prompt_cache

# python -I(격리 모드)는 스크립트 폴더를 import 경로에 넣지 않음 → 같은 폴더의 reap_common 을 찾도록 직접 넣음
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reap_common import ExpertStats, install_reap_hook


#----------------------------------------------------------------------
# 전역 설정값 (기본값) — 명령줄 옵션으로 바꿀 수 있음
#----------------------------------------------------------------------
REAP_ROOT = '/Volumes/데이터/project/REAP'                                              # REAP 작업 폴더
DEFAULT_MODEL = '/Volumes/데이터/model/qwen4-35b-a3b-ssd'                                 # 8085 서버와 같은 SSD 판
DEFAULT_DATA = '/Volumes/데이터/project/AgenticRAG/finetune/out-calc/train.jsonl'        # 보정 데이터 914개 (평가 문서 없음)
DEFAULT_CONFIG_TOML = '/Volumes/데이터/project/AgenticRAG/config.toml'                    # 운영 q2 프롬프트가 있는 설정
REFUSAL_TEXT = '제공된 문서에서 해당 내용을 찾을 수 없습니다.'                                 # q2 프롬프트의 {REFUSAL_TEXT} 자리 (arag_generate 와 같은 글)

STATE_VERSION = 1   # state.json 형식 판 (형식이 바뀌면 이어서 하기를 막기 위함)

# 중단 신호(Ctrl+C · kill)를 받았는지 — 받으면 지금 샘플을 끝내고 저장한 뒤 멈춤
g_stop_requested:bool = False


#----------------------------------------------------------------------
# 명령줄 옵션
# -out: args:argparse.Namespace
#----------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description='REAP 전문가 점수 모으기 (qwen4 MoE, 중단 · 재개 가능)')
    parser.add_argument('--model', default=DEFAULT_MODEL, help='모델 폴더 (기본: 8085 와 같은 SSD 판)')
    parser.add_argument('--data', default=DEFAULT_DATA, help='보정 데이터 jsonl (messages = system · user · assistant)')
    parser.add_argument('--work', default=os.path.join(REAP_ROOT, 'work'), help='점수 · 상태 저장 폴더')
    parser.add_argument('--limit', type=int, default=0, help='앞에서부터 몇 개만 쓸지 (0=전부)')
    parser.add_argument('--seed', type=int, default=42, help='샘플 순서 섞기 시드 (이어서 할 때 같아야 함)')
    parser.add_argument('--save-every', type=int, default=20, help='몇 개 샘플마다 저장할지 (작을수록 멈췄을 때 덜 잃음)')
    parser.add_argument('--prefill-step', type=int, default=2048, help='한 번에 넣을 토큰 수 (8085 서버와 같은 2048)')
    parser.add_argument('--max-tokens', type=int, default=4608, help='이보다 긴 샘플은 건너뜀 (메모리 보호, 보정 데이터 최대 4182 토큰)')
    parser.add_argument('--system-prompt', choices=['config', 'data'], default='config',
                        help='config=운영 config.toml 의 q2 프롬프트로 바꿔 넣음 / data=데이터에 든 프롬프트 그대로')
    parser.add_argument('--config-toml', default=DEFAULT_CONFIG_TOML, help='q2 프롬프트를 읽을 config.toml')
    parser.add_argument('--resume', action='store_true', help='work 폴더의 체크포인트에서 이어서 함')
    args = parser.parse_args()
    return args


#----------------------------------------------------------------------
# 중단 신호 처리기 => 바로 죽지 않고 "멈춰 달라" 표시만 함 (지금 샘플 끝나면 저장하고 멈춤)
# -in : signum, frame = signal 모듈이 넘기는 값
#----------------------------------------------------------------------
def handle_stop_signal(signum, frame):
    global g_stop_requested
    if g_stop_requested:
        # 두 번째 신호면 바로 멈춤 (마지막 체크포인트까지는 이미 저장되어 있음)
        print(f'[info]중단 신호 두 번째 — 바로 멈춤 (신호 {signum})', flush=True)
        sys.exit(130)
    g_stop_requested = True
    print(f'[info]중단 신호 받음 (신호 {signum}) — 지금 샘플을 끝내고 저장한 뒤 멈춤. 바로 멈추려면 한 번 더', flush=True)


#----------------------------------------------------------------------
# 파일 sha256 => 이어서 할 때 같은 데이터인지 확인용
# -in : path = 파일 경로
# -out: digest:str = 16진 sha256
#----------------------------------------------------------------------
def file_sha256(path:str)->str:
    hasher = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(1024 * 1024)   # 1MB 씩 읽음
            if not chunk:
                break
            hasher.update(chunk)
    digest = hasher.hexdigest()
    return digest


#----------------------------------------------------------------------
# jsonl 읽기
# -in : path = jsonl 파일 경로
# -out: rows:list[dict]
#----------------------------------------------------------------------
def read_jsonl(path:str)->list:
    rows:list = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip() == '':   # 빈 줄 건너뜀
                continue
            rows.append(json.loads(line))
    return rows


#----------------------------------------------------------------------
# 운영 config.toml 에서 답 생성 system 프롬프트(q2) 읽기
# -in : config_toml_path = '/Volumes/데이터/project/AgenticRAG/config.toml'
# -out: system_prompt:str = {REFUSAL_TEXT} 를 거절 문장으로 바꾼 글 (앞뒤 공백 제거)
#----------------------------------------------------------------------
def read_config_system_prompt(config_toml_path:str)->str:
    with open(config_toml_path, 'rb') as f:
        config = tomllib.load(f)

    generate_section = config.get('generate', {})
    system_prompt = generate_section.get('system_prompt', '')
    assert system_prompt.strip(), f'system_prompt is empty ({config_toml_path} [generate])'

    system_prompt = system_prompt.replace('{REFUSAL_TEXT}', REFUSAL_TEXT)   # 운영 코드와 같은 치환
    system_prompt = system_prompt.strip()
    return system_prompt


#----------------------------------------------------------------------
# 샘플 순서 만들기 => 시드를 고정해 섞음 (이어서 할 때 같은 순서가 나와야 함)
# => --limit 으로 앞에서 일부만 써도 여러 문서가 고루 섞이게 하려고 섞음
# -in : sample_count = 914, seed = 42, limit = 0(전부)
# -out: order:list[int] = 샘플 번호 순서
#----------------------------------------------------------------------
def make_sample_order(sample_count:int, seed:int, limit:int)->list:
    order = list(range(sample_count))
    rng = random.Random(seed)     # 전역 random 과 섞이지 않게 따로 만듦
    rng.shuffle(order)
    if limit > 0:
        order = order[:limit]
    return order


#----------------------------------------------------------------------
# 샘플 하나 → 토큰 번호 (운영 요청과 같은 모양: thinking 끔 + 정답 답변까지)
# => 생성 때 쓰이는 전문가도 점수를 받도록 정답 답변(assistant)까지 넣음
# -in : tokenizer = processor.tokenizer
# -in : messages = [system, user, assistant]
# -in : system_prompt = '' 이면 데이터의 system 그대로, 아니면 이 글로 바꿈
# -out: token_ids:list[int]
#----------------------------------------------------------------------
def encode_sample(tokenizer, messages:list, system_prompt:str)->list:
    # 1) system 프롬프트 바꾸기 (원본 messages 는 건드리지 않게 복사)
    new_messages:list = []
    for message in messages:
        new_message = dict(message)
        if new_message['role'] == 'system' and system_prompt != '':
            new_message['content'] = system_prompt
        new_messages.append(new_message)

    # 2) 채팅 템플릿 (thinking 끔 → 빈 <think></think>, 운영 enable_thinking=False 와 같은 모양)
    #    => add_generation_prompt=False 를 꼭 명시: Qwen4Tokenizer 는 안 주면 끝에 '<|im_start|>assistant <think></think>' 를
    #       하나 더 붙임 (2026-12-11 확인). 정답 답변 뒤가 <|im_end|> 로 끝나야 함
    full_text = tokenizer.apply_chat_template(new_messages, tokenize=False, enable_thinking=False,
                                              add_generation_prompt=False)

    # 3) 토큰화 (템플릿이 특수 토큰을 이미 넣었으므로 add_special_tokens=False)
    token_ids = tokenizer.encode(full_text, add_special_tokens=False)
    return token_ids


#----------------------------------------------------------------------
# 샘플 하나 통과시키기 (prefill 만, 생성 안 함)
# => 서버처럼 캐시를 만들고 prefill_step 토큰씩 나눠 넣음. MoE 블록 hook 이 통계를 쌓음
# -in : model = mlx_vlm 모델 (hook 붙음)
# -in : token_ids = 토큰 번호 목록
# -in : prefill_step = 2048
# -in : stats = ExpertStats (조각마다 같이 계산 확정)
#----------------------------------------------------------------------
def run_sample(model, token_ids:list, prefill_step:int, stats:ExpertStats):
    language_model = model.language_model

    # 1) 앞 샘플의 rope 위치 캐시 지우기 (qwen3_5 계열 LanguageModel 이 self._position_ids 에 캐시함)
    language_model._position_ids = None
    language_model._rope_deltas = None

    # 2) 새 캐시 (샘플마다 새로 — 앞 샘플 문맥이 섞이면 안 됨)
    cache = make_prompt_cache(language_model)

    # 3) prefill_step 씩 나눠 넣기
    total_len = len(token_ids)
    start = 0
    while start < total_len:
        end = min(start + prefill_step, total_len)
        chunk_ids = mx.array(token_ids[start:end])[None]           # (1, 조각 길이)
        # logits_to_keep=1 : 마지막 토큰 로짓만 계산 (2048 토큰 × 어휘 24.8만 = 약 1GB 를 아낌, 우리는 로짓이 필요 없음)
        output = language_model(chunk_ids, cache=cache, logits_to_keep=1)
        # 이 조각 계산 확정 — 로짓(→ 모든 레이어 · 캐시)과 통계 누적을 함께 계산
        mx.eval(output.logits, stats.sum, stats.cnt, stats.wsum)
        start = end

    # 4) 메모리 정리 (캐시 버리고 MLX 캐시 메모리 비움)
    del cache
    mx.clear_cache()


#----------------------------------------------------------------------
# 체크포인트 저장 (임시 파일에 쓰고 이름 바꾸기 → 저장 도중 멈춰도 파일이 안 깨짐)
# -in : work_dir = 저장 폴더
# -in : stats = ExpertStats
# -in : state = state.json 내용 dict
#----------------------------------------------------------------------
def save_checkpoint(work_dir:str, stats:ExpertStats, state:dict):
    # 1) 점수 (npz) — np.savez 는 확장자를 붙이므로 임시 이름도 .npz 로 끝나게 함
    stats_numpy = stats.to_numpy()
    scores_path = os.path.join(work_dir, 'scores.npz')
    scores_tmp = os.path.join(work_dir, 'scores.tmp.npz')
    np.savez(scores_tmp,
             sum=stats_numpy['sum'], cnt=stats_numpy['cnt'], wsum=stats_numpy['wsum'],
             token_count=np.array(stats_numpy['token_count'], dtype=np.int64))
    os.replace(scores_tmp, scores_path)   # 같은 디스크 안에서 이름 바꾸기는 한 번에 끝남(atomic)

    # 2) 상태 (json) — 점수를 먼저 저장한 뒤 상태를 저장 (상태가 점수보다 앞서 나가지 않게)
    state['saved_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    state['token_count'] = stats_numpy['token_count']
    state_path = os.path.join(work_dir, 'state.json')
    state_tmp = os.path.join(work_dir, 'state.tmp.json')
    with open(state_tmp, 'w', encoding='utf-8') as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(state_tmp, state_path)


#----------------------------------------------------------------------
# 체크포인트 불러오기 + 같은 조건인지 확인
# -in : work_dir, expected = 이번 실행 조건 dict (데이터 sha256 · 모델 · 시드 등)
# -out: state:dict, stats_numpy:dict, error:int (0=성공, 1001=체크포인트 없음, 1002=조건 다름)
#----------------------------------------------------------------------
def load_checkpoint(work_dir:str, expected:dict):
    state:dict = {}; stats_numpy:dict = {}; error:int = 0

    state_path = os.path.join(work_dir, 'state.json')
    scores_path = os.path.join(work_dir, 'scores.npz')
    has_files = os.path.exists(state_path) and os.path.exists(scores_path)
    if not has_files:
        print(f'[error]load_checkpoint=>체크포인트가 없음 ({work_dir})')
        return state, stats_numpy, 1001

    with open(state_path, 'r', encoding='utf-8') as f:
        state = json.load(f)

    # 이어서 해도 되는 조건인지 하나씩 비교 (하나라도 다르면 점수가 섞이므로 멈춤)
    check_keys = ['state_version', 'model', 'data', 'data_sha256', 'seed', 'limit', 'system_prompt_mode',
                  'system_prompt_sha256', 'sample_order_size']
    for key in check_keys:
        if state.get(key) != expected.get(key):
            print(f'[error]load_checkpoint=>조건이 다름 {key}: 저장={state.get(key)} / 지금={expected.get(key)}')
            error = 1002
    if error != 0:
        return state, stats_numpy, error

    loaded = np.load(scores_path)
    stats_numpy = {
        'sum': loaded['sum'],
        'cnt': loaded['cnt'],
        'wsum': loaded['wsum'],
        'token_count': int(loaded['token_count']),
    }
    return state, stats_numpy, 0


#----------------------------------------------------------------------
# 남은 시간 글 만들기
# -in : seconds = 남은 초
# -out: text:str = '1시간 05분' 같은 글
#----------------------------------------------------------------------
def format_duration(seconds:float)->str:
    total_minutes = int(seconds // 60)
    hours = total_minutes // 60
    minutes = total_minutes % 60
    if hours > 0:
        text = f'{hours}시간 {minutes:02d}분'
    else:
        text = f'{minutes}분'
    return text


#----------------------------------------------------------------------
# 메인 => 데이터 준비 → 모델 · hook → (이어서 하기) → 샘플 루프 → 주기 저장 → 끝 저장
#----------------------------------------------------------------------
def main():
    args = parse_args()
    assert args.save_every > 0, f'save_every is wrong'
    assert args.prefill_step > 0, f'prefill_step is wrong'

    print('=' * 80)
    print(f'*REAP 점수 모으기 시작 {time.strftime("%Y-%m-%d %H:%M:%S")}')
    os.makedirs(args.work, exist_ok=True)

    # 중단 신호(Ctrl+C, kill) 를 받으면 저장 후 멈추게 함
    signal.signal(signal.SIGINT, handle_stop_signal)
    signal.signal(signal.SIGTERM, handle_stop_signal)

    #==============================================================
    # 1) 데이터 · 프롬프트 준비
    #==============================================================
    rows = read_jsonl(args.data)
    data_sha256 = file_sha256(args.data)
    order = make_sample_order(sample_count=len(rows), seed=args.seed, limit=args.limit)

    system_prompt:str = ''
    if args.system_prompt == 'config':
        system_prompt = read_config_system_prompt(args.config_toml)
    system_prompt_sha256 = hashlib.sha256(system_prompt.encode('utf-8')).hexdigest()

    print(f'*데이터:{args.data} ({len(rows)}개, 이번에 쓸 것 {len(order)}개, sha256 {data_sha256[:12]})')
    print(f'*system 프롬프트:{args.system_prompt} ({len(system_prompt)}자)')

    # 이번 실행 조건 (state.json 에 남기고, 이어서 할 때 비교)
    expected:dict = {
        'state_version': STATE_VERSION,
        'model': os.path.abspath(args.model),
        'data': os.path.abspath(args.data),
        'data_sha256': data_sha256,
        'seed': args.seed,
        'limit': args.limit,
        'system_prompt_mode': args.system_prompt,
        'system_prompt_sha256': system_prompt_sha256,
        'sample_order_size': len(order),
    }

    #==============================================================
    # 2) 처음 시작인데 기존 체크포인트가 있으면 덮어쓰지 않고 멈춤 (실수 방지)
    #==============================================================
    state_path = os.path.join(args.work, 'state.json')
    if not args.resume and os.path.exists(state_path):
        print(f'[error]main=>{state_path} 가 이미 있음. 이어서 하려면 --resume, 새로 하려면 work 폴더를 비우거나 --work 를 바꿀 것')
        return 1001

    #==============================================================
    # 3) 모델 불러오기 · hook 붙이기
    #==============================================================
    start_time = time.time()
    model, processor = load(args.model, trust_remote_code=True)
    tokenizer = processor
    if hasattr(processor, 'tokenizer'):
        tokenizer = processor.tokenizer   # VLM processor 는 tokenizer 를 안에 들고 있음

    text_config = model.config.text_config
    num_layers = int(text_config.num_hidden_layers)
    num_experts = int(text_config.num_experts)
    stats = ExpertStats(num_layers=num_layers, num_experts=num_experts)
    moe_count = install_reap_hook(model=model, stats=stats)
    load_seconds = time.time() - start_time
    print(f'*모델:{args.model} 불러오기 {load_seconds:.1f}초, 메모리 {mx.get_active_memory() / 1e9:.1f}GB')
    print(f'*레이어:{num_layers} 전문가:{num_experts} top-k:{text_config.num_experts_per_tok} hook 붙인 MoE 블록:{moe_count}')
    assert moe_count == num_layers, f'moe_count is wrong ({moe_count} != {num_layers})'

    #==============================================================
    # 4) 이어서 하기 — 저장된 점수 · 진행 위치 불러오기
    #==============================================================
    state:dict = dict(expected)
    state['done'] = 0              # 처리한 샘플 수 (order 앞에서부터)
    state['skipped'] = []          # 너무 길어서 건너뛴 샘플 번호
    state['finished'] = False      # 끝까지 다 했는지
    state['elapsed_seconds'] = 0.0 # 누적 실행 시간 (이어서 한 것 포함)

    if args.resume:
        saved_state, stats_numpy, error = load_checkpoint(work_dir=args.work, expected=expected)
        if error != 0:
            return error
        stats.load_numpy(stats_numpy)
        state = saved_state
        print(f'*이어서 함: {state["done"]}/{len(order)} 샘플까지 했음 (저장 {state.get("saved_at")})')
        if state.get('finished'):
            print('[info]이미 끝난 체크포인트 — 할 일 없음')
            return 0

    #==============================================================
    # 5) 샘플 루프
    #==============================================================
    run_start = time.time()
    run_start_done = state['done']        # 이번 실행에서 처리 시작한 위치 (속도 계산용)
    run_tokens:int = 0                    # 이번 실행에서 넣은 토큰 수
    elapsed_before = state['elapsed_seconds']

    for position in range(state['done'], len(order)):
        sample_index = order[position]
        messages = rows[sample_index]['messages']

        # 5-1) 토큰화
        token_ids = encode_sample(tokenizer=tokenizer, messages=messages, system_prompt=system_prompt)
        is_too_long = len(token_ids) > args.max_tokens
        if is_too_long:
            print(f'[info]\t샘플 {sample_index} 건너뜀 ({len(token_ids)} 토큰 > {args.max_tokens})')
            state['skipped'].append(sample_index)
        else:
            # 5-2) 통과시키기 (hook 이 통계 누적)
            run_sample(model=model, token_ids=token_ids, prefill_step=args.prefill_step, stats=stats)
            stats.materialize()
            run_tokens += len(token_ids)

        state['done'] = position + 1

        # 5-3) 진행 로그 (매 샘플) — 속도 · 남은 시간
        run_seconds = time.time() - run_start
        done_this_run = state['done'] - run_start_done
        seconds_per_sample = run_seconds / max(done_this_run, 1)
        remaining_seconds = seconds_per_sample * (len(order) - state['done'])
        tokens_per_second = run_tokens / max(run_seconds, 1e-6)
        print(f'[info]\t{state["done"]}/{len(order)} 샘플 {sample_index} ({len(token_ids)} 토큰) '
              f'{tokens_per_second:.0f} tok/s, 남은 시간 약 {format_duration(remaining_seconds)}, '
              f'메모리 {mx.get_active_memory() / 1e9:.1f}GB', flush=True)

        # 5-4) 주기 저장 · 중단 요청 처리
        is_save_turn = state['done'] % args.save_every == 0
        if is_save_turn or g_stop_requested:
            state['elapsed_seconds'] = elapsed_before + (time.time() - run_start)
            save_checkpoint(work_dir=args.work, stats=stats, state=state)
            print(f'[info]\t체크포인트 저장 ({state["done"]}/{len(order)})', flush=True)
        if g_stop_requested:
            print(f'[info]중단 — 다음에 --resume 으로 {state["done"] + 1}번째 샘플부터 이어서 함', flush=True)
            return 0

    #==============================================================
    # 6) 끝 — 마지막 저장
    #==============================================================
    state['finished'] = True
    state['elapsed_seconds'] = elapsed_before + (time.time() - run_start)
    save_checkpoint(work_dir=args.work, stats=stats, state=state)

    stats_numpy = stats.to_numpy()
    never_used = int((stats_numpy['cnt'] == 0).sum())   # 한 번도 안 뽑힌 (레이어, 전문가) 수
    print('=' * 80)
    print(f'*끝: 샘플 {state["done"]}개 (건너뜀 {len(state["skipped"])}), 토큰 {stats_numpy["token_count"]:,}, '
          f'걸린 시간 {format_duration(state["elapsed_seconds"])}')
    print(f'*한 번도 안 뽑힌 전문가: {never_used} / {num_layers * num_experts}')
    print(f'*저장: {os.path.join(args.work, "scores.npz")}')
    return 0


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
