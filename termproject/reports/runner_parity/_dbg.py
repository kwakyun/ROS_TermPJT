import sys; sys.path.insert(0, "reports/runner_parity")
import numpy as np
import trace_parity as T
from pickplace.env import PickPlaceEnv
from pickplace.geometry import fold_quarter
from pickplace.kinematics import GRIPPER_INDEX
PickPlaceEnv._camera_measurement = lambda self, gp: (self.cube_pos()[:2].copy(), fold_quarter(self.cube_yaw()))
from tools.sim_faults import load_run_bundle
seed = int(sys.argv[1]); k0, k1 = int(sys.argv[2]), int(sys.argv[3])
cfg, model = load_run_bundle("A_sym_horiz_p90", "final")
env = PickPlaceEnv(config=cfg)
robot, camera, core, ad = T.make_runner(cfg, model, {"max_target_jump_rad": 10.0})
ad.raw_limits = np.array(ad.kin.ranges, float)
obs_e, _ = env.reset(seed=seed); robot.reset(seed=seed); ad.reset()
rng = np.random.default_rng(seed + 10007)
for k in range(k1):
    t = float(robot.data.time)
    q_m = robot.joint_measure(); q_raw_in = q_m.copy(); q_raw_in[GRIPPER_INDEX] += ad.grip_off
    q_pol = ad.raw_to_policy_q(q_raw_in)
    gp = robot.kin.fk(q_pol)["grasp_point"]
    cxy, cyaw = camera.measure(robot.cube_pos()[:2], robot.cube_yaw(), gp, rng=rng)
    q_cmd, q_tgt, a_r, info_r, meta = ad.step(t, q_pol, cxy, cyaw)
    q_cmd_raw = ad.policy_to_raw_q(q_cmd, q_meas_pol=q_pol)
    a_e, _ = model.predict(obs_e, deterministic=True)
    q_tgt_e, _ = env.action_to_joint_target(np.asarray(a_e, float), env.joint_q())
    obs_e, _, te, tr, ie = env.step(a_e)
    _, _, te2, tr2, ir = robot.step_q(q_cmd_raw, grip_closed_cmd=bool(a_r[4] > 0), action_for_log=a_r,
                                      is_raw=True, adapter_grip_offset=ad.grip_off)
    if k >= k0:
        print(k, "act %.2e tgt %.2e pt %.2e cmd %.2e ctrl %.2e q %.2e" % (
            np.abs(np.asarray(a_r) - a_e).max(), np.abs(q_tgt - q_tgt_e).max(),
            np.abs(robot.policy_target - env.policy_target).max(), np.abs(robot.cmd - env.cmd).max(),
            np.abs(robot.data.ctrl - env.data.ctrl).max(), np.abs(robot.joint_q() - env.joint_q()).max()),
            "grip pt env/rob", round(float(env.policy_target[5]), 5), round(float(robot.policy_target[5]), 5),
            "cmd", round(float(env.cmd[5]), 5), round(float(robot.cmd[5]), 5), "q", round(float(env.joint_q()[5]), 5),
            "a_grip", round(float(a_e[4]), 3))
