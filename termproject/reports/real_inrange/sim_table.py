"""W7: sim_*_bias/summary.json 요약 표 출력."""
import json, sys
from pathlib import Path
base = Path(__file__).resolve().parent
for m in ("sim_real_bias", "sim_zero_bias"):
    rows = json.loads((base / m / "summary.json").read_text(encoding="utf-8"))
    print("==", m)
    for r in rows:
        print(r["num"], r["seed"], r["end_reason"][:16].ljust(16), "rel_t", r.get("release_t"), "est", r.get("release_est_x"),
              "true", r.get("release_true_x"), "gpz", r.get("release_gp_z_mm"), "zone", r.get("zone_est_x"),
              "carry_gpmax", r.get("carry_gp_x_max"), "carry_estmax", r.get("carry_est_x_max"), "m", r["final_margin_mm"])
