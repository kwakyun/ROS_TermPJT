"""reports/front_v1/analyze.py 를 그대로 쓰되 출력 폴더만 reports/c2_eval/metrics 로 바꾼다 (W9 B 와 같은 지표 식)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import reports.front_v1.analyze as an  # noqa: E402
an.OUT = ROOT / "reports" / "c2_eval" / "metrics"
an.OUT.mkdir(parents=True, exist_ok=True)
if __name__ == "__main__":
    an.main()
