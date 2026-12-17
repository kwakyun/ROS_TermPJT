"""W7: 놓기 구간 시계열 요약 (로그 목표 관절 FK vs 측정 FK, 추정 x, 정책 출력). 읽기 전용."""
import csv, sys
import numpy as np
import yaml
from pickplace.env import DEFAULT_MODEL, ROOT
from pickplace.kinematics import JOINT_NAMES, ArmKinematics

cfg = yaml.safe_load((ROOT / "runs/A_front_p25_h1/run_config.yaml").read_text(encoding="utf-8"))
c = cfg["control"]
kin = ArmKinematics(DEFAULT_MODEL, iterations=c["ik_iterations"], damping=c["ik_damping"],
                    orientation_weight=c["ik_orientation_weight"])
stem, t0, t1, every = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
rows = list(csv.DictReader((ROOT / "logs/real" / f"{stem}.csv").open(encoding="utf-8")))
print(f"# {stem}")
print("t      vis cube_x  est_x   est_z  gp_x    gp_z   tgtgp_x tgtgp_z a_dx   a_dz   pgrip  ")
for i, r in enumerate(rows):
    t = float(r["t"])
    if not (t0 <= t <= t1) or i % every:
        continue
    q = np.array([float(r["q_" + n]) for n in JOINT_NAMES])
    qt = np.array([float(r["tgt_" + n]) for n in JOINT_NAMES])
    gp = kin.fk(q)["grasp_point"]; gt = kin.fk(qt)["grasp_point"]
    cx = r["cube_x"] if int(r["cube_visible"]) else "  -   "
    print(f"{t:6.2f} {r['cube_visible']}  {str(cx)[:6]:6s} {float(r['est_x']):.4f} {float(r['est_z'])*1000:5.1f} "
          f"{gp[0]:.4f} {gp[2]*1000:5.1f}  {gt[0]:.4f} {gt[2]*1000:5.1f}  {float(r['a_dx']):+.2f}  {float(r['a_dz']):+.2f}  "
          f"{float(r['policy_a_grip'] or r['a_grip']):+.2f} {r['release_latched']}")
