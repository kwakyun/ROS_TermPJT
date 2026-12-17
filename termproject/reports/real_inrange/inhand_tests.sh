#!/bin/bash
# W10 검증 묶음: 관련 단위 테스트 (termproject/ 에서 inhand_run.sh 로 실행)
for t in test_adapter test_runner_front test_recovery test_estimator test_arm_io test_detector test_success_rules test_verify_dod test_inhand_hold; do
  python3 -m tests.$t > /tmp/w10_$t.log 2>&1
  echo "$t rc=$? $(tail -1 /tmp/w10_$t.log)"
done
