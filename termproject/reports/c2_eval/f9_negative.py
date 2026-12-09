"""F9 음성 대조: 어댑터의 대기→기준 동기화를 끄면(commanded_base=False 로 사후 변경, trim 은 이미 0) 기준이 갈라져야 한다."""
import tests.test_runner_front as T
from real.policy_runner import RealRunnerAdapter
orig = RealRunnerAdapter.reset
def patched(self):
    orig(self); self.commanded_base = False
RealRunnerAdapter.reset = patched
try:
    T.test_F9_commanded_base_matches_env_through_close_hold()
    print("NEGATIVE CONTROL: F9 still passed (test does not discriminate)")
except AssertionError as e:
    print("NEGATIVE CONTROL OK: F9 fails without sync ->", e)
