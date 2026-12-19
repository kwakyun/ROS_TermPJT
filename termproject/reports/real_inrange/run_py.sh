#!/usr/bin/env bash
# W7 helper: termproject/ 에서 venv·PYTHONPATH 를 잡고 인자로 받은 python 스크립트를 실행한다.
# 백그라운드 실행에서 비ASCII 경로 PYTHONPATH 가 깨지는 경우가 있어 ASCII 심볼릭 링크(~/w7_mandarin_tp)를 쓴다.
TP="$HOME/w7_mandarin_tp"
cd "$TP" || exit 1
export LANG=C.UTF-8 LC_ALL=C.UTF-8
source ~/termproject/.venv/bin/activate
export PYTHONPATH="$TP" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec python3 "$@"
