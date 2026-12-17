"""시뮬(GridEnv, 실제 포즈) vs 실물: 접근 구간 commanded 기준 재설정 횟수, wrist_flex 목표−측정 차, 그립점 x 진행.
python3 reports/real_inrange/sim_vs_real_track.py [--seeds 0 1 2]"""
import sys, math, argparse, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'reports/real_inrange')
from empty_close_diag import trial_list, rows_of, fq, first_close_idx, load_stack
from tools.eval_grid import GridEnv
from pickplace.kinematics import JOINT_NAMES
ap = argparse.ArgumentParser(); ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2]); ap.add_argument('--files', nargs='*', default=None)
A = ap.parse_args()
cfg, model, kin = load_stack()
B = float(cfg['control']['action_base_bound_rad'])
env = GridEnv(config=cfg, obs_bias_xy=[0.008, 0.0])
def real_stats(rows, ic):
    res, wg, gx = 0, [], {}
    for i in range(1, ic + 1):
        q = fq(rows[i]); pt = fq(rows[i - 1], 'tgt_'); d = np.abs(pt[:5] - q[:5])
        res += d.max() >= B; wg.append(pt[3] - q[3])
        t = float(rows[i]['t'])
        for s in (1, 2, 3, 4, 5):
            if abs(t - s) < 0.026: gx[s] = kin.fk(q)['grasp_point'][0]
    return res, np.array(wg), gx
print('pose(file)                     src   t_close resets  wfl(tgt-meas) med/max | gp_x @1..5s')
for tr in trial_list():
    if A.files and tr['file'] not in A.files: continue
    rows = rows_of(tr['path']); ic = first_close_idx(rows)
    r, wg, gx = real_stats(rows, ic)
    print(f"{tr['file']:<30} real  {tr['t_close']:5.2f} {r:4d}  {np.median(wg):+.3f}/{np.abs(wg).max():.3f} | " + ' '.join(f"{gx.get(s, np.nan):.3f}" for s in (1,2,3,4,5)) + ('  EMPTY' if not tr['first_grasp'] else ''))
    x, y, yd = tr['actual']
    for s in A.seeds:
        env.set_start(x, y, math.radians(yd))
        obs, _ = env.reset(seed=s)
        prev_t, res, wg, gx, tc = None, 0, [], {}, None
        for k in range(300):
            a, _ = model.predict(obs, deterministic=True)
            q_obs = env._obs_cache['q_obs']
            if prev_t is not None:
                d = np.abs(prev_t[:5] - q_obs[:5]); res += d.max() >= B; wg.append(prev_t[3] - q_obs[3])
            if a[4] > 0: tc = env.data.time; break
            obs, _, term, trunc, _ = env.step(a)
            prev_t = env.policy_target.copy()
            t = env.data.time
            for s2 in (1, 2, 3, 4, 5):
                if abs(t - s2) < 0.026: gx[s2] = kin.fk(env.joint_q())['grasp_point'][0]
            if term or trunc: break
        wg = np.array(wg) if wg else np.zeros(1)
        print(f"{'':<30} sim{s} {tc if tc else float('nan'):5.2f} {res:4d}  {np.median(wg):+.3f}/{np.abs(wg).max():.3f} | " + ' '.join(f"{gx.get(s2, np.nan):.3f}" for s2 in (1,2,3,4,5)))
env.close()
