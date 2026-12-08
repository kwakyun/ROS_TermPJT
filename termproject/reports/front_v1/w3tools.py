"""[W4] W3 도구(tools.release_repro / tools.drag_analysis)를 새 run 에 --run 으로 돌리되, 결과·궤적 캐시를
W3 폴더(reports/release, reports/drag, agent/plan24/cache_w3) 대신 reports/front_v1/w3_<tool>_<run>_<which>/ 에 쓴다
(W3 캐시는 run 구분 없이 seed 로 병합되므로 섞이면 W3 결과가 오염된다).

  python reports/front_v1/w3tools.py release --run A_front_v1_r1 --which final --modes per_joint --steps trace stats --procs 1
  python reports/front_v1/w3tools.py drag    --run A_front_v1_r1 --which final --procs 1
run_config 에 joint_rate_limit: uniform 과 close_hold 가 들어 있으므로 'per_joint' 변형 이름은 '설정 그대로'를 뜻한다.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
tool = sys.argv.pop(1)
args = sys.argv[1:]
run = args[args.index("--run") + 1]
which = args[args.index("--which") + 1] if "--which" in args else "final"
out = ROOT / "reports" / "front_v1" / f"w3_{tool}_{run}_{which}"
out.mkdir(parents=True, exist_ok=True)
import tools.release_repro as R  # noqa: E402
R.OUT = out
R.CACHE = out / "cache"
if tool == "release":
    R.main()
else:
    import tools.drag_analysis as D
    D.OUT = out
    D.main()
