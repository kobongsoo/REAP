#!/bin/zsh
#----------------------------------------------------------------------
# REAP 평가용 qwen4 서버 실행 — 가지친 판(25 · 50) 또는 원본(0)을 8085 로 띄움
# - 실행 : /Volumes/데이터/project/REAP/scripts/start_server_reap.sh 25     (원본은 0)
#          백그라운드 : nohup .../start_server_reap.sh 25 >> /Volumes/데이터/project/REAP/work/server_reap25.log 2>&1 &
# - 출처 : /Volumes/데이터/model/start-server-qwen4.sh 를 그대로 따르고 모델 경로만 바꿈
#          (APC · logprobs · thinking · prefill 설정이 같아야 원본 평가와 조건이 같음)
# - 주의 : 8085 는 한 번에 하나만 (48GB). AgenticRAG 설정의 [llm] · [llm_small] model 이 이 경로와 글자까지 같아야 함
#          => config.reap25.toml · config.reap50.toml (원본은 config.toml)
#----------------------------------------------------------------------

RATIO=${1:-}                         # 25 | 50 | 0(원본)
if [[ -z "$RATIO" ]]; then
  echo "[error]사용법: start_server_reap.sh <25|50|0>"
  exit 1
fi

# 모델 폴더 고르기 (SSD 판 — n-gram 표를 SSD 에서 읽음)
if [[ "$RATIO" == "0" ]]; then
  MODEL=/Volumes/데이터/model/qwen4-35b-a3b-ssd
else
  MODEL=/Volumes/데이터/model/qwen4-35b-a3b-reap${RATIO}-ssd
fi
if [[ ! -d "$MODEL" ]]; then
  echo "[error]모델 폴더가 없음: $MODEL"
  exit 1
fi
echo "*모델:$MODEL"

# SSD 판은 n-gram 표 조각 파일을 384개 넘게 열어서 파일 개수 한도를 올림 (원본 스크립트와 같음)
OPEN_FILES_LIMIT=65536
if ! ulimit -n $OPEN_FILES_LIMIT 2>/dev/null; then
  echo "[info]파일 개수 한도를 $OPEN_FILES_LIMIT 로 못 올림 (현재 $(ulimit -n))"
fi

cd "$HOME/mlx" || exit 1
source .venv/bin/activate
export APC_ENABLED=1                 # 같은 앞부분 프롬프트 캐시 켬 (원본과 같음)
export APC_MEMORY_MAX_GB=4           # 프롬프트 캐시 메모리 상한(GB) — 원본과 같게 4
export APC_MEMORY_RESERVE_GB=1
export TOP_LOGPROBS_K=20             # logprobs 상위 개수 (원본과 같음)

# thinking 기본 켬 · MTP 끔 · KV 양자화 안 함 — 모두 원본 start-server-qwen4.sh 와 같음
exec mlx_vlm.server \
  --model $MODEL \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 8085 \
  --enable-thinking \
  --prefill-step-size 2048
