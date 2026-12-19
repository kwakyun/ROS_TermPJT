#!/usr/bin/env bash
# 검사 당일 진행 도우미 실행기 (WSL, termproject/ 에서):  bash eval_day.sh   (이어서 하기: bash eval_day.sh --resume)
# 환경(pc_env.sh, ROS_DOMAIN_ID=7)과 단일 스레드 설정을 로드한 뒤 tools/eval_day.py 를 실행한다.
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
TEAM_ID="${TEAM_ID:-7}" source ./pc_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec python3 -m tools.eval_day "$@"
