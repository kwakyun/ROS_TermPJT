"""[타당성 조사] 앞쪽 비스듬 접근(사슴벌레식) 파지 — 정적 기하(IK·바닥/큐브 간섭·천장카메라 가시율) + 물리 파지 시험.

실행: MUJOCO_GL=glfw python -m tools.probe_front_approach   (결과 예: reports/front_approach/probe_v2.txt)
"""
import sys, numpy as np, mujoco, cv2
sys.path.insert(0, '.')
from pickplace.env import PickPlaceEnv
from pickplace.kinematics import GRASP_OFFSET_LOCAL, IK_JOINTS, ROLL_INDEX, GRIPPER_INDEX
from pickplace.geometry import fold_quarter

env = PickPlaceEnv(render_size=(640, 480)); env.reset(seed=0)
kin, m, d = env.kin, env.model, env.data
floor_ids = {i for i in range(m.ngeom) if m.geom_bodyid[i] == 0}
cube_g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'object_cube_geom')
cube_adr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'object_cube_free')]
cube_vadr = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'object_cube_free')]
root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'base')
def is_robot(b):
    while b != 0:
        if b == root: return True
        b = m.body_parentid[b]
    return False
zc = env.surface_z + 0.0125

def solve_pitch(q0, target, pitch, w=0.5, iters=150):
    q = q0.copy(); sp, cp = np.sin(pitch), np.cos(pitch)
    for _ in range(iters):
        kin._set(q)
        pos = kin.data.site_xpos[kin.site]; rot = kin.data.site_xmat[kin.site].reshape(3, 3)
        pt = pos + rot @ GRASP_OFFSET_LOCAL; a = rot[:, 0]
        h = a[:2] / (np.linalg.norm(a[:2]) + 1e-9)
        at = np.array([cp * h[0], cp * h[1], -sp])
        e = np.concatenate([target - pt, w * np.cross(a, at)])
        jp = np.zeros((3, kin.model.nv)); jr = np.zeros((3, kin.model.nv))
        mujoco.mj_jac(kin.model, kin.data, jp, jr, pt, kin.model.site_bodyid[kin.site])
        dofs = kin.dadr[:IK_JOINTS]
        J = np.vstack([jp[:, dofs], w * jr[:, dofs]])
        dq = J.T @ np.linalg.solve(J @ J.T + 0.02**2 * np.eye(6), e)
        q[:IK_JOINTS] = np.clip(q[:IK_JOINTS] + np.clip(dq, -0.1, 0.1), kin.ranges[:4, 0], kin.ranges[:4, 1])
    kin._set(q)
    pos = kin.data.site_xpos[kin.site]; rot = kin.data.site_xmat[kin.site].reshape(3, 3)
    pt = pos + rot @ GRASP_OFFSET_LOCAL
    pitch_act = np.degrees(np.arcsin(np.clip(-rot[2, 0], -1, 1)))
    return q, float(np.linalg.norm(target - pt)), pitch_act, rot

def best_roll_solution(target, pitch, q_seed):
    best = None
    for roll in np.concatenate([np.linspace(1.2, 2.0, 9), np.linspace(-2.0, -1.2, 9)]):
        q0 = q_seed.copy(); q0[ROLL_INDEX] = roll; q0[GRIPPER_INDEX] = 0.55
        q, err, pa, rot = solve_pitch(q0, target, pitch)
        s = err * 1000 + 30 * abs(rot[2, 2]) + abs(pa - np.degrees(pitch))
        if best is None or s < best[0]: best = (s, q, err, pa, rot)
    return best[1:]

def set_cube(x, y, yaw):
    d.qpos[cube_adr:cube_adr+3] = [x, y, zc]
    d.qpos[cube_adr+3:cube_adr+7] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
    d.qvel[cube_vadr:cube_vadr+6] = 0

def contacts():
    fl = cc = False
    for i in range(d.ncon):
        c = d.contact[i]; b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if c.dist < -0.0005:
            if (c.geom1 in floor_ids and is_robot(b2)) or (c.geom2 in floor_ids and is_robot(b1)): fl = True
            if (c.geom1 == cube_g and is_robot(b2)) or (c.geom2 == cube_g and is_robot(b1)): cc = True
    return fl, cc

def cube_px():
    img = cv2.cvtColor(env.render('top_view'), cv2.COLOR_RGB2HSV)
    return int(cv2.inRange(img, np.array([40, 80, 60]), np.array([85, 255, 255])).sum() // 255)

q_ready = env._ready_pose()
print("== A. 정적 기하 (방위 자유, 닫힘축 수평 roll)")
print("pitch  x     y    | ik_mm pitch_act closeax_z | floor cube@grasp | path_floor path_cube | vis%grasp vis%pre")
sols = {}
for pitch_deg in [60, 45, 30, 20]:
    p = np.radians(pitch_deg)
    for (x, y) in [(0.27, 0.0), (0.30, 0.0), (0.33, 0.0), (0.30, 0.06), (0.30, -0.06), (0.27, 0.06), (0.33, -0.06), (0.39, 0.0)]:
        q, err, pa, rot = best_roll_solution(np.array([x, y, zc]), p, q_ready)
        a = rot[:, 0]
        set_cube(x, y, 0.0); d.qpos[env.jq] = q; mujoco.mj_forward(m, d); fl, cc = contacts(); vg = cube_px()
        # 접근 경로: 접근축 반대로 60 mm -> 0
        pf = pc = False; qp = q.copy()
        for s in np.linspace(0.06, 0.004, 15):
            qp, _, _, _ = solve_pitch(qp, np.array([x, y, zc]) - s * a, p, iters=60)
            d.qpos[env.jq] = qp; mujoco.mj_forward(m, d); f2, c2 = contacts(); pf |= f2; pc |= c2
        qpre, _, _, _ = solve_pitch(q, np.array([x, y, zc]) - 0.035 * a, p, iters=80)
        d.qpos[env.jq] = qpre; mujoco.mj_forward(m, d); vp = cube_px()
        qa = q.copy(); qa[1] = -1.2; d.qpos[env.jq] = qa; mujoco.mj_forward(m, d); ref = max(cube_px(), 1)
        sols[(pitch_deg, x, y)] = (q, a)
        print(f"{pitch_deg:>4} {x:.2f} {y:+.2f} | {err*1000:5.1f} {pa:7.1f} {rot[2,2]:+8.2f}  | {str(fl):>5} {str(cc):>6}       | {str(pf):>6} {str(pc):>9}   | {100*vg/ref:6.0f} {100*vp/ref:7.0f}")

print("\n== B. 물리 파지 시험 (스크립트 접근 -> 정지 -> 닫기 -> 수직 상승 50 mm)")
print("pitch  x    y   cube_yaw | lifted  drag_mm(닫기전)  slide_mm(상승중 xy)  yaw_in_hand  min_cube_z_mm")
def physics_grasp(pitch_deg, x, y, yaw):
    env.reset(seed=0, options={"cube_xy": [x, y], "cube_yaw": yaw})
    p = np.radians(pitch_deg)
    q, err, pa, rot = best_roll_solution(np.array([x, y, zc]), p, env._ready_pose())
    a = rot[:, 0]
    start = env.cube_pos()[:2].copy()
    def drive(qt, n=10):
        for _ in range(n):
            d.ctrl[env.act] = qt; mujoco.mj_step(m, d, nstep=25)
    # 사전 자세(60 mm 뒤, 30 mm 위) -> 직선 접근
    qc = q.copy(); qc[GRIPPER_INDEX] = 0.55
    qpre, _, _, _ = solve_pitch(qc, np.array([x, y, zc]) - 0.06 * a + [0, 0, 0.03], p)
    d.qpos[env.jq] = qpre; d.qvel[:] = 0; set_cube(x, y, yaw); mujoco.mj_forward(m, d)
    drive(qpre, 10)
    qp = qpre.copy()
    for s in np.linspace(1, 0, 16):
        qp, _, _, _ = solve_pitch(qp, np.array([x, y, zc]) - s * (0.06 * a - [0, 0, 0.03]), p, iters=60)
        drive(qp, 2)
    drive(qp, 6)
    drag = np.linalg.norm(env.cube_pos()[:2] - start) * 1000
    qg = qp.copy(); qg[GRIPPER_INDEX] = -0.10
    drive(qg, 24)                              # 닫기 (팔 정지)
    before = env.cube_pos()[:2].copy()
    ql = qg.copy()
    for k in range(20):
        ql, _, _, _ = solve_pitch(ql, np.array([x, y, zc + 0.0025 * (k + 1)]), p, iters=40); ql[GRIPPER_INDEX] = -0.10
        drive(ql, 2)
    drive(ql, 10)
    cz = (env.cube_pos()[2] - env.surface_z - 0.0125) * 1000
    slide = np.linalg.norm(env.cube_pos()[:2] - before) * 1000
    return cz > 30, drag, slide, np.degrees(fold_quarter(env.cube_yaw())), cz

for pitch_deg in [45, 30]:
    for (x, y) in [(0.27, 0.0), (0.30, 0.0), (0.33, 0.0), (0.30, 0.06), (0.30, -0.06)]:
        for yaw_deg in [0, 15, 30, 45]:
            ok, drag, slide, yh, cz = physics_grasp(pitch_deg, x, y, np.radians(yaw_deg))
            print(f"{pitch_deg:>4} {x:.2f} {y:+.2f} {yaw_deg:>5}    | {str(ok):>6}  {drag:8.1f}          {slide:8.1f}          {yh:+6.1f}      {cz:6.1f}")
