"""닫힘 직전 틱별 Δ(측정 FK/목표 FK)·관절 측정−목표·정책 행동 출력 (읽기 전용)."""
import sys, csv, numpy as np
sys.path.insert(0, '.')
from tools.analyze_real_failures_1217 import kin_from_cfg
from pickplace.kinematics import JOINT_NAMES
kin = kin_from_cfg()
for name in sys.argv[1:]:
    rows = list(csv.DictReader(open(f'logs/real/{name}', encoding='utf-8')))
    ic = next(i for i in range(1, len(rows)) if rows[i]['hold_close'] == '1' and rows[i-1]['hold_close'] != '1')
    r0 = next(r for r in rows if r['cube_visible'] == '1')
    print(f'== {name} close i={ic} t={rows[ic]["t"]} cube0=({r0["cube_x"]},{r0["cube_y"]})')
    print('   t    Δx    Δy  ΔyT   gpz  | meas-tgt pan lift elb wfl roll |  a_dx  a_dy  a_dz a_grip | est_x est_y vis')
    for i in list(range(max(0, ic-60), ic+1, 4)) + [ic]:
        r = rows[i]
        q = np.array([float(r['q_'+n]) for n in JOINT_NAMES]); qt = np.array([float(rows[i-1]['tgt_'+n]) for n in JOINT_NAMES])
        gp = kin.fk(q)['grasp_point']; gt = kin.fk(qt)['grasp_point']
        cx, cy = float(r['est_x']), float(r['est_y'])
        d = q[:5]-qt[:5]
        print(f"{float(r['t']):5.2f} {(cx-gp[0])*1e3:+5.1f} {(cy-gp[1])*1e3:+5.1f} {(cy-gt[1])*1e3:+5.1f} {gp[2]*1e3:5.1f} | " + ' '.join(f'{v:+.3f}' for v in d) +
              f" | {float(r['a_dx']):+.2f} {float(r['a_dy']):+.2f} {float(r['a_dz']):+.2f} {float(r['a_grip']):+.2f} | {cx:.4f} {cy:+.4f} {r['cube_visible']}")
