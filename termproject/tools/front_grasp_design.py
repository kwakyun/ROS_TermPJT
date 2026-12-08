"""[Phase 1 / 관문 G1] 앞쪽 비스듬 접근(사슴벌레식) 스크립트 파지 설계·검증 도구 (정책 없음, 시뮬 전용).

구 docs/24(→ docs/27 §6) §3 Phase 1 의 1-1 ~ 1-5 와 G1 판정 시험을 한 도구로 재현한다.
pickplace/·real/ 는 읽기만 한다(load_config, ArmKinematics 상수). 모델은 원본 또는 W2 소유 사본
(models/pickplace_scene_bracket.xml)을 직접 읽는다.

  python -m tools.front_grasp_design offset          # 1-1 제어점(gripperframe 오프셋) 탐색
  python -m tools.front_grasp_design pitch           # 1-2 pitch(r) 스케줄 + 운반·놓기 경로
  python -m tools.front_grasp_design yaw             # 1-3 roll 보정 유/무 비교
  python -m tools.front_grasp_design bracket         # 1-5 브래킷 간섭 + 크기 ±50% 민감도
  python -m tools.front_grasp_design g1              # G1 판정 (7곳 x yaw 5 x 시드 3 = 105회)
  python -m tools.front_grasp_design render          # 대표 장면 이미지
  python -m tools.front_grasp_design all [--quick]   # 전부 (결과: reports/front_approach/)

실행(WSL): cd termproject && PYTHONPATH=$PWD MUJOCO_GL=glfw python -m tools.front_grasp_design all
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import yaml

from pickplace.env import load_config
from pickplace.geometry import fold_quarter, yaw_from_rot
from pickplace.kinematics import GRIPPER_INDEX, IK_JOINTS, JOINT_NAMES, ROLL_INDEX

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "front_approach"
SCENE = ROOT / "models" / "pickplace_scene.xml"
SCENE_BRACKET = ROOT / "models" / "pickplace_scene_bracket.xml"
EXP_CFG = ROOT / "config" / "exp_A_sym_horiz_p90.yaml"   # 현재 배포 정책의 시뮬 접촉 설정을 그대로 쓴다
SHOULDER_XY = np.array([0.0388353, 0.0])                  # shoulder_pan 축 (robot.xml)
G1_POSITIONS = [(0.27, 0.0), (0.30, 0.0), (0.33, 0.0), (0.30, 0.06), (0.30, -0.06), (0.27, 0.06), (0.33, -0.06)]
G1_YAWS = [0, 15, 30, 40, 45]


# =====================================================================================
# 설계 파라미터 (front_grasp_params.yaml 로 저장되는 값). 탐색 결과로 기본값을 갱신했다.
# =====================================================================================
@dataclass
class Design:
    offset: tuple = (-0.005, 0.0, 0.018)   # 제어점 = gripperframe + R @ offset  (1-1 에서 탐색)
    pitch_grasp_deg: float = 30.0          # 시작 영역 접근 pitch
    pitch_table: tuple = ()                # ((r, pitch_deg), ...) 1-2 결과. 비어 있으면 pitch_grasp 고정
    branch: int = 1                        # 닫힘축 기준 방향(+1: roll≈+1.6, -1: roll≈-1.6)
    yaw_comp: bool = True                  # 1-3 roll 보정 사용
    phi_max_deg: float = 70.0              # |φ| 상한
    pre_back_m: float = 0.060              # 사전자세: 접근축 뒤로
    pre_up_m: float = 0.030                # 사전자세: 위로
    approach_speed_mps: float = 0.03       # 직선 접근 속도
    settle_steps: int = 6                  # 정지 후 닫기 전 대기 (20 Hz 스텝)
    close_steps: int = 24                  # 닫기(팔 정지) 최대 스텝
    grip_open: float = 0.55
    grip_closed: float = -0.10
    grasp_detect_rad: float = -0.05
    lift_m: float = 0.050
    lift_speed_mps: float = 0.03
    retry: int = 1                         # 잡힘 확인 실패 시 열고 재접근 횟수
    ready_xyz: tuple = (0.24, 0.0, 0.08)   # 앞 접근 준비 자세 제어점 (pitch_grasp, φ 0)

    def pitch_at(self, r: float) -> float:
        if not self.pitch_table:
            return self.pitch_grasp_deg
        t = np.array(self.pitch_table, dtype=float)
        return float(np.interp(r, t[:, 0], t[:, 1]))


def radial(xy) -> float:
    return float(np.hypot(xy[0] - SHOULDER_XY[0], xy[1] - SHOULDER_XY[1]))


# =====================================================================================
# 시뮬 리그: 모델·IK·접촉·가시율
# =====================================================================================
class Rig:
    def __init__(self, scene: Path = SCENE, render=True, cfg_path: Path = EXP_CFG):
        self.cfg = load_config(cfg_path)
        m = self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(m)
        self.kd = mujoco.MjData(m)                        # IK·FK 계산 전용
        n2 = lambda k, n: mujoco.mj_name2id(m, k, n)       # noqa: E731
        J = mujoco.mjtObj.mjOBJ_JOINT
        self.jq = np.array([m.jnt_qposadr[n2(J, n)] for n in JOINT_NAMES])
        self.jd = np.array([m.jnt_dofadr[n2(J, n)] for n in JOINT_NAMES])
        self.act = np.array([n2(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JOINT_NAMES])
        self.ranges = m.jnt_range[[n2(J, n) for n in JOINT_NAMES]].copy()
        self.site = n2(mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.tip = n2(mujoco.mjtObj.mjOBJ_SITE, "moving_fingertip")
        cj = n2(J, "object_cube_free")
        self.cq, self.cv = int(m.jnt_qposadr[cj]), int(m.jnt_dofadr[cj])
        self.cube_body = n2(mujoco.mjtObj.mjOBJ_BODY, "object_cube")
        self.cube_g = n2(mujoco.mjtObj.mjOBJ_GEOM, "object_cube_geom")
        self.floor_g = n2(mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.bracket_g = n2(mujoco.mjtObj.mjOBJ_GEOM, "wrist_cam_bracket")   # 브래킷 모델에만 있음(-1)
        root = n2(mujoco.mjtObj.mjOBJ_BODY, "base")
        mesh = lambda g: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, m.geom_dataid[g])  # noqa: E731
                          if m.geom_dataid[g] >= 0 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else "")
        self.group = {}
        for g in range(m.ngeom):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            b = m.geom_bodyid[g]
            rob = False
            while b > 0:
                if b == root:
                    rob = True
                    break
                b = m.body_parentid[b]
            if not rob:
                continue
            nm = mesh(g)
            gn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            self.group[g] = ("bracket" if g == self.bracket_g else "fixed" if ("follower" in nm or gn.startswith("fixed_"))
                             else "moving" if "moving_jaw" in nm else "arm")
        if self.bracket_g >= 0:      # 브래킷은 거리만 재고 힘은 내지 않는다(margin = gap) → 간섭 판정은 거리로
            m.geom_margin[self.bracket_g] = 0.02
            m.geom_gap[self.bracket_g] = 0.02
            self.bracket_nominal = (m.geom_size[self.bracket_g].copy(), m.geom_pos[self.bracket_g].copy())
        sim = self.cfg.get("sim", {})
        m.opt.noslip_iterations = int(sim.get("noslip_iterations", 0))
        if "cube_solref" in sim:
            m.geom_solref[self.cube_g] = sim["cube_solref"]
        if "gripper_forcerange_nm" in sim:
            fr = float(sim["gripper_forcerange_nm"])
            m.actuator_forcerange[self.act[GRIPPER_INDEX]] = [-fr, fr]
        t, r, c = self.cfg["task"], self.cfg["robot"], self.cfg["control"]
        self.surface_z = float(t["surface_z_m"])
        self.half = float(t["cube_half_size_m"])
        self.zc = self.surface_z + self.half
        self.frame_skip = int(c["frame_skip"])
        self.dt = m.opt.timestep * self.frame_skip
        self.vmax = np.array(r["max_joint_vel_rad_s"], dtype=float)
        self.q_ready_default = None
        self._renderer = None
        self._vis_data = mujoco.MjData(m)
        self.render_ok = render

    # ------------------------------------------------------------------ FK
    def fk(self, q, data=None):
        d = self.kd if data is None else data
        d.qpos[self.jq] = q
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()

    def point(self, q, off):
        p, R = self.fk(q)
        return p + R @ np.asarray(off)

    @staticmethod
    def pitch_of(R) -> float:
        return float(np.degrees(np.arcsin(np.clip(-R[2, 0], -1, 1))))

    @staticmethod
    def closing_frame(a, branch):
        """a(접근축)에 수직인 수평 단위벡터 t (φ=0 닫힘축)와 b = a x t."""
        h = np.array([a[0], a[1], 0.0])
        h /= np.linalg.norm(h) + 1e-12
        t = branch * np.array([-h[1], h[0], 0.0])
        return t, np.cross(a, t)

    def solve(self, q0, target, pitch_deg, phi_deg=0.0, off=(-0.005, 0, 0.018), branch=1,
              iters=120, w=0.5):
        """제어점 위치(3) + 접근축 pitch(1) 을 4관절 DLS 로, 닫힘축 방향은 wrist_roll 로 맞춘다.
        φ: 닫힘축을 수평(t)에서 접근축 둘레로 돌린 각. 반환 (q, 위치오차 m, 실제 pitch°)."""
        m, d = self.model, self.kd
        q = np.asarray(q0, float).copy()
        target = np.asarray(target, float)
        off = np.asarray(off, float)
        p = np.radians(pitch_deg)
        sp, cp = np.sin(p), np.cos(p)
        phi = np.radians(phi_deg)
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
        dofs = self.jd[:IK_JOINTS]
        for k in range(iters):
            pos, R = self.fk(q)
            a, z = R[:, 0], R[:, 2]
            t, b = self.closing_frame(a, branch)
            z_des = np.cos(phi) * t + np.sin(phi) * b
            dr = np.arctan2(np.cross(z, z_des) @ a, z @ z_des)
            q[ROLL_INDEX] = np.clip(q[ROLL_INDEX] - dr, *self.ranges[ROLL_INDEX])   # 관절축 = -a
            pos, R = self.fk(q)
            a = R[:, 0]
            pt = pos + R @ off
            h = a[:2] / (np.linalg.norm(a[:2]) + 1e-9)
            at = np.array([cp * h[0], cp * h[1], -sp])
            e = np.concatenate([target - pt, w * np.cross(a, at)])
            if np.linalg.norm(e[:3]) < 1e-4 and np.linalg.norm(e[3:]) < 1e-3 and abs(dr) < 1e-3:
                break
            jp[:] = 0; jr[:] = 0
            mujoco.mj_jac(m, d, jp, jr, pt, m.site_bodyid[self.site])
            Jm = np.vstack([jp[:, dofs], w * jr[:, dofs]])
            dq = Jm.T @ np.linalg.solve(Jm @ Jm.T + 0.02 ** 2 * np.eye(6), e)
            q[:IK_JOINTS] = np.clip(q[:IK_JOINTS] + np.clip(dq, -0.1, 0.1),
                                    self.ranges[:IK_JOINTS, 0], self.ranges[:IK_JOINTS, 1])
        pos, R = self.fk(q)
        return q, float(np.linalg.norm(target - (pos + R @ off))), self.pitch_of(R)

    def solve_multi(self, target, pitch_deg, phi_deg=0.0, off=(-0.005, 0, 0.018), branch=1, grip=0.55):
        """초기값 여러 개로 풀어 가장 좋은 해 (계획 시작점용)."""
        best = None
        pan = np.arctan2(target[1] - SHOULDER_XY[1], target[0] - SHOULDER_XY[0])
        for lift in (-0.6, 0.0, 0.5, 1.0):
            for elbow in (-0.8, 0.0, 0.8, 1.4):
                q0 = np.array([pan, lift, elbow, 0.8, branch * 1.6, grip])
                q, err, pa = self.solve(q0, target, pitch_deg, phi_deg, off, branch, iters=150)
                s = err * 1000 + abs(pa - pitch_deg) + self.family_penalty(q, target)
                if best is None or s < best[0]:
                    best = (s, q, err, pa)
        return best[1], best[2], best[3]

    def family_penalty(self, q, target):
        """원하는 해 가족만 허용: 접근 방위가 바깥(어깨→목표)쪽, roll·관절이 한계에 붙지 않음."""
        _, R = self.fk(q)
        h = R[:2, 0]
        rad = np.asarray(target[:2]) - SHOULDER_XY
        pen = 0.0
        if h @ rad <= 0:
            pen += 1000.0
        lo, hi = self.ranges[:5, 0], self.ranges[:5, 1]
        if np.any(np.minimum(q[:5] - lo, hi - q[:5]) < 0.02):
            pen += 500.0
        return pen

    # ------------------------------------------------------------------ 상태
    def set_arm(self, q):
        self.data.qpos[self.jq] = q
        self.data.qvel[self.jd] = 0
        self.data.ctrl[self.act] = q

    def set_cube(self, x, y, yaw, z=None):
        d = self.data
        d.qpos[self.cq:self.cq + 3] = [x, y, self.zc + 0.0003 if z is None else z]
        d.qpos[self.cq + 3:self.cq + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d.qvel[self.cv:self.cv + 6] = 0

    def cube_pos(self):
        return self.data.xpos[self.cube_body].copy()

    def cube_rot(self):
        return self.data.xmat[self.cube_body].reshape(3, 3).copy()

    def contacts(self, data=None, thresh=-0.0005):
        """그룹별 최소 접촉 거리(m). 키: floor_<grp>, cube_<grp>. 접촉 없으면 키 없음."""
        d = self.data if data is None else data
        out = {}
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            for a_, b_ in ((g1, g2), (g2, g1)):
                if b_ in self.group and a_ in (self.floor_g, self.cube_g):
                    k = ("floor_" if a_ == self.floor_g else "cube_") + self.group[b_]
                    out[k] = min(out.get(k, 1.0), float(c.dist))
        return {k: v for k, v in out.items() if v < thresh} if thresh is not None else out

    # ------------------------------------------------------------------ 천장 카메라 가시율
    def _render(self, data):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
        self._renderer.update_scene(data, camera="top_view")
        return self._renderer.render().copy()

    def cube_pixels(self, data):
        import cv2
        img = cv2.cvtColor(self._render(data), cv2.COLOR_RGB2HSV)
        return int(cv2.inRange(img, np.array([40, 80, 60]), np.array([85, 255, 255])).sum() // 255)

    def visibility(self) -> float:
        """현재 장면에서 큐브 가시율(팔을 치웠을 때 대비)."""
        if not self.render_ok:
            return float("nan")
        v = self._vis_data
        v.qpos[:] = self.data.qpos
        mujoco.mj_forward(self.model, v)
        n = self.cube_pixels(v)
        qa = v.qpos[self.jq].copy(); qa[1] = -1.2
        v.qpos[self.jq] = qa
        mujoco.mj_forward(self.model, v)
        ref = max(self.cube_pixels(v), 1)
        return 100.0 * n / ref

    # ------------------------------------------------------------------ 구동
    def ready_pose(self):
        if self.q_ready_default is None:
            from pickplace.kinematics import ArmKinematics
            from pickplace.controller import ready_pose
            kin = ArmKinematics(model=self.model, iterations=self.cfg["control"]["ik_iterations"],
                                damping=self.cfg["control"]["ik_damping"],
                                orientation_weight=self.cfg["control"]["ik_orientation_weight"])
            self.q_ready_default = ready_pose(self.cfg, kin)
        return self.q_ready_default.copy()

    def step_to(self, q_target, cmd, rec=None):
        """20 Hz 한 스텝: 4관절 같은 비율 축소 램프(구 docs/24(→ docs/27 §6) Phase 5)로 cmd 를 q_target 쪽으로."""
        dq = q_target - cmd
        lim = self.vmax * self.dt
        arm = slice(0, IK_JOINTS + 1)
        ratio = np.max(np.abs(dq[arm]) / lim[arm])
        if ratio > 1.0:
            dq[arm] /= ratio
        dq[GRIPPER_INDEX] = np.clip(dq[GRIPPER_INDEX], -lim[GRIPPER_INDEX], lim[GRIPPER_INDEX])
        cmd = cmd + dq
        self.data.ctrl[self.act] = cmd
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        if rec is not None:
            rec(self)
        return cmd


# =====================================================================================
# 1-1 제어점 탐색 (정적 기하)
# =====================================================================================
def approach_geometry(rig: Rig, xy, pitch, off, phi=0.0, branch=1, yaw=None, back=0.06, n=16,
                      grip=0.55):
    """IK 해에서 큐브를 제어점에 두고, 접근 경로(back → 0) 의 손가락-큐브/바닥 관통을 기록."""
    target = np.array([xy[0], xy[1], rig.zc])
    q, err, pa = rig.solve_multi(target, pitch, phi, off, branch, grip)
    q[GRIPPER_INDEX] = grip
    pos, R = rig.fk(q)
    a = R[:, 0]
    if yaw is None:   # 큐브 면을 접근 방위에 맞춘다
        yaw = float(np.arctan2(a[1], a[0]))
    rig.set_cube(xy[0], xy[1], yaw, z=rig.zc)
    worst = {}
    qp = q.copy()
    path_err = 0.0
    for s in np.linspace(back, 0.0, n):
        qp, e2, _ = rig.solve(qp, target - s * a, pitch, phi, off, branch, iters=60)
        path_err = max(path_err, e2)
        rig.set_arm(qp)
        mujoco.mj_forward(rig.model, rig.data)
        for k, v in rig.contacts(thresh=None).items():
            worst[k] = min(worst.get(k, 1.0), v)
    return dict(q=q, err=err, pitch=pa, path_err=path_err, worst=worst, a=a)


def close_geometry(rig: Rig, q, off):
    """제어점에 큐브를 둔 채 그리퍼만 닫을 때 처음 닿는 각도와 각 조-큐브 간극(정적)."""
    out = {}
    m = rig.model
    marg = m.geom_margin[rig.cube_g]
    m.geom_margin[rig.cube_g] = 0.02
    for g in np.arange(0.55, -0.11, -0.01):
        qq = q.copy(); qq[GRIPPER_INDEX] = g
        rig.set_arm(qq)
        mujoco.mj_forward(m, rig.data)
        c = rig.contacts(thresh=None)
        if "q_touch" not in out and c.get("cube_moving", 1) < 0:
            out["q_touch"] = float(g)
        if g == 0.55:
            out["gap_fixed_mm"] = 1000 * c.get("cube_fixed", 0.02)
            out["gap_moving_mm"] = 1000 * c.get("cube_moving", 0.02)
    m.geom_margin[rig.cube_g] = marg
    return out


def cmd_offset(rig: Rig, quick=False, log=print):
    log("== 1-1 제어점 탐색: pitch 30°, 위치 (0.30,0), 큐브 면 정렬, 그리퍼 0.55, 접근 60 mm → 0")
    log("ox_mm oz_mm | ik_mm | path cube_fixed cube_moving cube_arm floor_min (mm, 음수=관통) | gap_fixed gap_moving q_touch")
    rows = []
    oxs = [0, -5, -10, -15, -20] if not quick else [-5, -15]
    ozs = [14, 18, 22, 26, 30, 34] if not quick else [18, 26]
    rig.model.geom_margin[rig.cube_g] = 0.01
    for ox in oxs:
        for oz in ozs:
            off = (ox / 1000, 0.0, oz / 1000)
            g = approach_geometry(rig, (0.30, 0.0), 30.0, off)
            w = g["worst"]
            fl = min([v for k, v in w.items() if k.startswith("floor_")] or [0.01])
            cl = close_geometry(rig, g["q"], off)
            row = dict(ox_mm=ox, oz_mm=oz, ik_mm=1000 * g["err"], cube_fixed=1000 * w.get("cube_fixed", 0.01),
                       cube_moving=1000 * w.get("cube_moving", 0.01), cube_arm=1000 * w.get("cube_arm", 0.01),
                       floor_min=1000 * fl, **cl)
            rows.append(row)
            log(f"{ox:5d} {oz:5d} | {row['ik_mm']:5.1f} | {row['cube_fixed']:+6.1f} {row['cube_moving']:+8.1f} "
                f"{row['cube_arm']:+8.1f} {row['floor_min']:+8.1f} | {cl.get('gap_fixed_mm', 0):+6.1f} "
                f"{cl.get('gap_moving_mm', 0):+6.1f} {cl.get('q_touch', float('nan')):+.2f}")
    rig.model.geom_margin[rig.cube_g] = 0.0
    return rows


# =====================================================================================
# 1-2 pitch(r) 스케줄
# =====================================================================================
def static_pose_check(rig: Rig, q, grip=None, measure_margin=0.02):
    """정적 자세의 로봇-바닥 최소 거리(m, 음수=관통). 큐브는 멀리 치운다."""
    m, d = rig.model, rig.data
    qq = q.copy()
    if grip is not None:
        qq[GRIPPER_INDEX] = grip
    saved = (m.geom_margin[rig.floor_g], m.geom_gap[rig.floor_g])
    m.geom_margin[rig.floor_g] = measure_margin; m.geom_gap[rig.floor_g] = measure_margin
    rig.set_arm(qq)
    d.qpos[rig.cq:rig.cq + 3] = [0.0, 0.5, 0.5]
    mujoco.mj_forward(m, d)
    c = rig.contacts(thresh=None)
    m.geom_margin[rig.floor_g], m.geom_gap[rig.floor_g] = saved
    fl = [v for k, v in c.items() if k.startswith("floor_") and k != "floor_bracket"]
    return min(fl) if fl else measure_margin, c.get("floor_bracket", measure_margin)


def min_pitch_at(rig: Rig, xy, z, off, branch=1, grip=0.10, pitches=range(20, 91, 5), floor_tol=-0.0005):
    """(xy,z) 에서 IK 오차 < 0.5 mm, 바닥 관통 없음을 만족하는 pitch 목록."""
    ok = []
    q_prev = None
    tgt = np.array([xy[0], xy[1], z])
    for p in pitches:
        err = 1.0
        if q_prev is not None:          # 연속 해(이전 pitch 해에서 출발) 우선, 실패 시 다중 초기값
            q, err, pa = rig.solve(q_prev, tgt, p, 0.0, off, branch, iters=150)
            if rig.family_penalty(q, tgt) > 0:
                err = 1.0
        if err > 5e-4 or abs(pa - p) > 1.0:
            q, err, pa = rig.solve_multi(tgt, p, 0.0, off, branch, grip)
        q_prev = q
        fl, _ = static_pose_check(rig, q, grip)
        ok.append((p, err, pa, fl, err < 5e-4 and abs(pa - p) < 1.0 and fl > floor_tol))
    return ok


def held_cube_lowest(rig: Rig, q, off, R_cube_in_site):
    pos, R = rig.fk(q)
    c = pos + R @ np.asarray(off)
    Rc = R @ R_cube_in_site
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * rig.half
    return float((c + corners @ Rc.T)[:, 2].min()), Rc


def cmd_pitch(rig: Rig, des: Design, quick=False, log=print):
    log("== 1-2 (a) 위치별 도달 가능한 pitch (y=0 직선, 높이: 파지/놓기 z=zc, 운반 z=zc+50mm)")
    log("x     r      | 가능 pitch @zc (grip 0.55 열림)        | 가능 pitch @zc+50mm (grip 0.10)")
    xs = np.arange(0.24, 0.431, 0.01) if not quick else np.array([0.27, 0.33, 0.39])
    table = []
    for x in xs:
        a0 = min_pitch_at(rig, (x, 0.0), rig.zc, des.offset, des.branch, grip=0.55)
        a1 = min_pitch_at(rig, (x, 0.0), rig.zc + 0.05, des.offset, des.branch, grip=0.10)
        okp0 = [p for p, *_, ok in a0 if ok]
        okp1 = [p for p, *_, ok in a1 if ok]
        table.append(dict(x=float(x), r=radial((x, 0)), ok_zc=okp0, ok_carry=okp1))
        log(f"{x:.2f} {radial((x, 0)):.3f} | {str(okp0):38s} | {okp1}")
    return table


def make_schedule(table, p_grasp=30.0, margin=5.0):
    """시작 영역은 p_grasp, 멀리는 '파지·운반 둘 다 가능한 최소 pitch + margin'. 단조 증가로 정리."""
    pts = []
    for row in table:
        both = sorted(set(row["ok_zc"]) & set(row["ok_carry"]))
        if not both:
            continue
        pmin = both[0]
        pts.append((row["r"], max(p_grasp, pmin + (margin if pmin > p_grasp else 0.0))))
    pts.sort()
    out, cur = [], 0.0
    for r, p in pts:
        cur = max(cur, p)
        out.append((round(r, 4), float(cur)))
    return out


def check_transport(rig: Rig, des: Design, start_xy, grasp_q=None, carry_dz=0.05, step=0.005, log=print):
    """시작 → 목표 운반 경로(상승 → 수평 이동 → 하강) 의 IK 오차·관절 연속성·바닥·놓기 높이."""
    goal = np.array(rig.cfg["task"]["goal"]["center_xy"], dtype=float)
    plan = plan_grasp(rig, des, start_xy, 0.0)
    q = plan["q"].copy(); q[GRIPPER_INDEX] = 0.10
    pos, R = rig.fk(q)
    R_cs = R.T @ np.eye(3)                               # 큐브(면 정렬, yaw 0 가정 근사) 의 손 안 자세
    a0 = R[:, 0]; R_cs = R.T @ np.column_stack([[a0[0], a0[1], 0] / np.linalg.norm(a0[:2]),
                                                [-a0[1], a0[0], 0] / np.linalg.norm(a0[:2]), [0, 0, 1]])
    zc, zt = rig.zc, rig.zc + carry_dz
    way = [np.array([*start_xy, zc + s]) for s in np.arange(0, carry_dz + 1e-9, step)]
    n = int(np.ceil(np.linalg.norm(goal - start_xy) / step))
    way += [np.array([*(start_xy + (goal - start_xy) * k / n), zt]) for k in range(1, n + 1)]
    worst = dict(err=0.0, jump=0.0, floor=1.0, pitch_dev=0.0)
    for wpt in way:
        p = des.pitch_at(radial(wpt[:2]))
        qn, err, pa = rig.solve(q, wpt, p, 0.0, des.offset, des.branch, iters=80)
        qn[GRIPPER_INDEX] = 0.10
        worst["err"] = max(worst["err"], err)
        worst["jump"] = max(worst["jump"], float(np.max(np.abs(qn - q)[:5])))
        worst["pitch_dev"] = max(worst["pitch_dev"], abs(pa - p))
        fl, _ = static_pose_check(rig, qn)
        worst["floor"] = min(worst["floor"], fl)
        q = qn
    # 놓기: 목표 위에서 손 안 큐브의 가장 낮은 꼭짓점이 작업면 +1 mm 가 될 때까지 하강
    p_goal = des.pitch_at(radial(goal))
    z = zt
    place = None
    while z > zc - 0.03:
        qn, err, pa = rig.solve(q, np.array([*goal, z]), p_goal, 0.0, des.offset, des.branch, iters=80)
        low, Rc = held_cube_lowest(rig, qn, des.offset, R_cs)
        if low - rig.surface_z <= 0.001:
            fl, _ = static_pose_check(rig, qn)
            tilt = float(np.degrees(np.arccos(np.clip(Rc[2, 2], -1, 1))))
            place = dict(ctrl_z_mm=1000 * (z - zc), ik_mm=1000 * err, floor_mm=1000 * fl, cube_tilt_deg=tilt)
            break
        q = qn
        z -= 0.001
    return worst, place


# =====================================================================================
# 1-3·1-4 스크립트 물리 파지
# =====================================================================================
def plan_grasp(rig: Rig, des: Design, cube_xy, cube_yaw, q_seed=None, phi_override=None):
    """큐브 측정 (xy, yaw) → 파지 자세. yaw 보정 φ 와 잔여 정렬 오차를 함께 반환."""
    target = np.array([cube_xy[0], cube_xy[1], rig.zc])
    p = des.pitch_at(radial(cube_xy))
    q0, err0, _ = rig.solve_multi(target, p, 0.0, des.offset, des.branch, des.grip_open)
    _, R0 = rig.fk(q0)
    t, b = rig.closing_frame(R0[:, 0], des.branch)
    ang_t = np.arctan2(t[1], t[0])
    delta = fold_quarter(cube_yaw - ang_t)                 # 닫힘축(φ=0)에서 본 큐브 면 법선 각
    best = None
    if phi_override is not None:
        cands = [phi_override]
    elif des.yaw_comp:
        base = np.degrees(np.arctan(np.tan(delta) / np.sin(np.radians(p))))
        cands = [np.clip(base, -des.phi_max_deg, des.phi_max_deg),
                 np.clip(-base, -des.phi_max_deg, des.phi_max_deg)]
    else:
        cands = [0.0]
    for phi in cands:
        q, err, pa = rig.solve(q0 if q_seed is None else q_seed, target, p, phi, des.offset, des.branch, iters=150)
        if err > 1e-3:
            q, err, pa = rig.solve_multi(target, p, phi, des.offset, des.branch, des.grip_open)
        _, R = rig.fk(q)
        z = R[:, 2]
        ang_z = np.arctan2(z[1], z[0])
        resid = fold_quarter(cube_yaw - ang_z)             # 닫힘축 수평 투영과 큐브 면 법선 차
        s = abs(resid) + 0.01 * err
        if best is None or s < best[0]:
            best = (s, q, err, pa, float(phi), float(resid))
    _, q, err, pa, phi, resid = best
    q[GRIPPER_INDEX] = des.grip_open
    return dict(q=q, err=err, pitch=pa, phi=phi, delta=float(np.degrees(delta)), resid=float(np.degrees(resid)),
                target=target)


@dataclass
class TrialLog:
    min_floor: float = 1.0          # 로봇-바닥 최소 거리(관통이면 음수)
    min_bracket_floor: float = 1.0
    min_bracket_cube: float = 1.0
    max_drag: float = 0.0

    def watch(self, rig: Rig, start_xy=None):
        c = rig.contacts(thresh=None)
        for k, v in c.items():
            if k.startswith("floor_") and k != "floor_bracket":
                self.min_floor = min(self.min_floor, v)
        if rig.bracket_g >= 0:
            self.min_bracket_floor = min(self.min_bracket_floor, bracket_dist(rig, rig.floor_g))
            self.min_bracket_cube = min(self.min_bracket_cube, bracket_dist(rig, rig.cube_g))


def both_fingers(rig: Rig) -> bool:
    d = rig.data
    f = m_ = False
    for i in range(d.ncon):
        c = d.contact[i]
        for a_, b_ in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            if a_ == rig.cube_g:
                gg = rig.group.get(int(b_))
                f |= gg == "fixed"; m_ |= gg == "moving"
    return f and m_


_READY_CACHE = {}


def front_ready_pose(rig: Rig, des: Design):
    """앞 접근용 준비 자세: 제어점 des.ready_xyz, pitch des.pitch_grasp_deg, φ 0, 그리퍼 열림."""
    key = (id(rig), des.ready_xyz, des.pitch_grasp_deg, des.offset, des.branch)
    if key not in _READY_CACHE:
        q, err, pa = rig.solve_multi(np.array(des.ready_xyz), des.pitch_grasp_deg, 0.0, des.offset, des.branch,
                                     des.grip_open)
        if err > 1e-3:
            raise RuntimeError(f"front ready IK error {err*1000:.1f} mm")
        q[GRIPPER_INDEX] = des.grip_open
        _READY_CACHE[key] = q
    return _READY_CACHE[key].copy()


def run_trial(rig: Rig, des: Design, xy, yaw_deg, rng=None, jitter=0.002, phi_override=None, frames=None):
    """사전자세 → 직선 접근 → 정지 → 닫기(팔 정지) → 잡힘 확인 → 수직 상승. 실패 시 열고 재접근 1회."""
    m, d = rig.model, rig.data
    mujoco.mj_resetData(m, d)
    if rng is not None:
        xy = (xy[0] + rng.uniform(-jitter, jitter), xy[1] + rng.uniform(-jitter, jitter))
    yaw = np.radians(yaw_deg)
    q_ready = front_ready_pose(rig, des)
    rig.set_arm(q_ready)
    rig.set_cube(xy[0], xy[1], yaw)
    mujoco.mj_forward(m, d)
    for _ in range(20):
        mujoco.mj_step(m, d)
    start = rig.cube_pos()
    log = TrialLog()
    cmd = q_ready.copy()
    snap = (lambda tag: frames.append((tag, rig._render(d)))) if frames is not None else (lambda tag: None)

    def drive(qt, n=1):
        nonlocal cmd
        for _ in range(n):
            cmd = rig.step_to(qt, cmd)
            log.watch(rig)

    def goto_joint(qt, max_steps=200, tol=0.01):
        for _ in range(max_steps):
            drive(qt)
            if np.max(np.abs(d.qpos[rig.jq] - qt)[:5]) < tol:
                break

    def arrive(qt, tol=0.001, max_steps=60):
        """멈춤: 제어점 오차 < tol 이고 관절 속도가 거의 0 이 될 때까지 같은 목표 유지."""
        pt = rig.point(qt, des.offset)
        for k in range(max_steps):
            drive(qt)
            if (np.linalg.norm(rig.point(d.qpos[rig.jq], des.offset) - pt) < tol
                    and np.max(np.abs(d.qvel[rig.jd[:5]])) < 0.02):
                return k + 1
        return max_steps

    def line(q_from, p_from, p_to, plan, speed, grip):
        n = max(2, int(np.ceil(np.linalg.norm(p_to - p_from) / (speed * rig.dt))))
        q = q_from.copy()
        for s in np.linspace(0, 1, n + 1)[1:]:
            q, _, _ = rig.solve(q, p_from + s * (p_to - p_from), plan["pitch_cmd"], plan["phi"], des.offset,
                                des.branch, iters=40)
            q[GRIPPER_INDEX] = grip
            drive(q)
        return q

    res = dict(x=xy[0], y=xy[1], yaw=yaw_deg, attempts=0)
    cube_xy, cube_yaw = start[:2].copy(), yaw_from_rot(rig.cube_rot())
    for attempt in range(des.retry + 1):
        res["attempts"] = attempt + 1
        plan = plan_grasp(rig, des, cube_xy, cube_yaw, phi_override=phi_override)
        plan["pitch_cmd"] = des.pitch_at(radial(cube_xy))
        _, R = rig.fk(plan["q"])
        a = R[:, 0]
        p_grasp = plan["target"]
        p_pre = p_grasp - des.pre_back_m * a + np.array([0, 0, des.pre_up_m])
        q_pre, e_pre, _ = rig.solve(plan["q"], p_pre, plan["pitch_cmd"], plan["phi"], des.offset, des.branch)
        q_pre[GRIPPER_INDEX] = des.grip_open
        goto_joint(q_pre)
        arrive(q_pre, tol=0.002)
        if attempt == 0:
            res["vis_pre"] = rig.visibility()
            snap("pre")
        before = rig.cube_pos()[:2].copy()
        q = line(q_pre, rig.point(q_pre, des.offset), p_grasp, plan, des.approach_speed_mps, des.grip_open)
        res["arrive_steps"] = arrive(q)
        drive(q, des.settle_steps)
        if attempt == 0:
            res["vis_grasp"] = rig.visibility()
            snap("grasp")
        res["drag_mm"] = 1000 * float(np.linalg.norm(rig.cube_pos()[:2] - before))
        res["drag_total_mm"] = 1000 * float(np.linalg.norm(rig.cube_pos()[:2] - start[:2]))
        res.update(phi=plan["phi"], delta=plan["delta"], resid=plan["resid"], ik_mm=1000 * plan["err"],
                   pitch=plan["pitch"])
        qc = q.copy(); qc[GRIPPER_INDEX] = des.grip_closed
        prev = d.qpos[rig.jq[GRIPPER_INDEX]]
        c_close0 = rig.cube_pos()[:2].copy()
        c_both = None
        zax = d.site_xmat[rig.site].reshape(3, 3)[:2, 2].copy()
        zax /= np.linalg.norm(zax) + 1e-12                 # 닫힘축 수평 방향 (W3 drag_axis 와 같은 정의)
        for k in range(des.close_steps):
            drive(qc)
            if c_both is None and both_fingers(rig):
                c_both = rig.cube_pos()[:2].copy()
            g = d.qpos[rig.jq[GRIPPER_INDEX]]
            if k > 6 and abs(g - prev) < 0.002:
                break
            prev = g
        q_grip = float(d.qpos[rig.jq[GRIPPER_INDEX]])
        res["q_grip"] = q_grip
        perp = np.array([-zax[1], zax[0]])
        dcl = rig.cube_pos()[:2] - c_close0                 # 닫기 전체(팔 정지) 동안 큐브 변위
        res["close_axis_mm"] = 1000 * abs(float(dcl @ zax)); res["close_perp_mm"] = 1000 * abs(float(dcl @ perp))
        dw = rig.cube_pos()[:2] - (c_both if c_both is not None else rig.cube_pos()[:2])   # W3 창: 양손가락 접촉 → 들기 시작
        res["drag_axis_mm"] = 1000 * abs(float(dw @ zax)); res["drag_perp_mm"] = 1000 * abs(float(dw @ perp))
        res["close_shift_mm"] = 1000 * float(np.linalg.norm(rig.cube_pos()[:2] - before)) - res["drag_mm"]
        if q_grip > des.grasp_detect_rad:
            break
        # 잡힘 실패: 열고 접근축 뒤로 40 mm, 위로 20 mm 물러나 재측정(천장 카메라로 보인다고 가정) 후 재접근
        qo = qc.copy(); qo[GRIPPER_INDEX] = des.grip_open
        drive(qo, 10)
        p_now = rig.point(d.qpos[rig.jq], des.offset)
        qr = line(qo, p_now, p_now - 0.04 * a + np.array([0, 0, 0.02]), plan, des.approach_speed_mps, des.grip_open)
        arrive(qr, tol=0.003)
        cube_xy, cube_yaw = rig.cube_pos()[:2].copy(), yaw_from_rot(rig.cube_rot())
    res["grasp_detect"] = res["q_grip"] > des.grasp_detect_rad
    # 상승: 같은 pitch·φ 로 수직
    _, Rg = rig.fk(d.qpos[rig.jq])
    rel0 = Rg.T @ (rig.cube_pos() - d.site_xpos[rig.site])
    p0 = rig.point(cmd, des.offset)
    q = cmd.copy()
    q = line(q, p0, p0 + np.array([0, 0, des.lift_m]), plan, des.lift_speed_mps, des.grip_closed)
    arrive(q, tol=0.002)
    drive(q, 10)
    snap("lift")
    Rl = d.site_xmat[rig.site].reshape(3, 3)
    rel1 = Rl.T @ (rig.cube_pos() - d.site_xpos[rig.site])
    con = {"fixed": False, "moving": False}
    for i in range(d.ncon):
        c = d.contact[i]
        for a_, b_ in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            if a_ == rig.cube_g and rig.group.get(int(b_)) in ("fixed", "moving"):
                con[rig.group[int(b_)]] = True
    cz = rig.cube_pos()[2] - rig.zc
    res.update(lifted=bool(cz > 0.6 * des.lift_m and con["fixed"] and con["moving"]),
               cube_rise_mm=1000 * float(cz), slip_mm=1000 * float(np.linalg.norm(rel1 - rel0)),
               yaw_in_hand=float(np.degrees(fold_quarter(yaw_from_rot(rig.cube_rot())))),
               yaw_rel_radial=float(np.degrees(fold_quarter(
                   yaw_from_rot(rig.cube_rot()) - np.arctan2(*(rig.cube_pos()[:2] - SHOULDER_XY)[::-1])))),
               floor_pen_mm=1000 * min(0.0, log.min_floor),
               bracket_floor_mm=1000 * log.min_bracket_floor, bracket_cube_mm=1000 * log.min_bracket_cube)
    return res


def cmd_physics_probe(rig: Rig, des: Design, offsets, yaws=(0, 15, 30, 45), comps=(False, True), log=print,
                      positions=((0.27, 0.0), (0.30, 0.0), (0.33, 0.0), (0.30, 0.06), (0.30, -0.06))):
    rows = []
    for off in offsets:
        for comp in comps:
            d2 = Design(**{**des.__dict__, "offset": off, "yaw_comp": comp})
            ok = 0; n = 0
            for xy in positions:
                for yd in yaws:
                    r = run_trial(rig, d2, xy, yd)
                    r.update(off=off, comp=comp)
                    rows.append(r); n += 1; ok += r["lifted"]
                    log(f"off={tuple(round(1000*v) for v in off)} comp={int(comp)} ({xy[0]:.2f},{xy[1]:+.2f}) yaw{yd:>3} | "
                        f"lift={int(r['lifted'])} att={r['attempts']} qg={r['q_grip']:+.3f} drag={r['drag_mm']:4.1f} "
                        f"close={r['close_shift_mm']:+5.1f} ax={r['close_axis_mm']:4.1f}/{r['close_perp_mm']:4.1f} slip={r['slip_mm']:4.1f} phi={r['phi']:+5.1f} "
                        f"resid={r['resid']:+5.1f} yawH={r['yaw_in_hand']:+5.1f} floor={r['floor_pen_mm']:+.1f} vis={r['vis_pre']:.0f}")
            log(f"  -> off={off} comp={comp}: {ok}/{n}")
    return rows


# =====================================================================================
# 1-5 브래킷 간섭·민감도 (실형상 사본 모델 전용, 운동학 경로 검사)
# =====================================================================================
def set_bracket(rig: Rig, scale=1.0, dx_mm=0.0, side="fixed"):
    """브래킷 크기 배율·접근축 방향 이동.
    side='fixed': 안쪽 면을 고정 조 바깥면(site z=-27.3 mm)에 붙인 채 바깥으로 키운다(가정 위치).
    side='under': 최악 가정 — 그리퍼 아랫면(site +y, y=+24.2 mm 바깥, pitch 30 에서 바닥 쪽)에 붙임."""
    m, b = rig.model, rig.bracket_g
    size0, pos0 = rig.bracket_nominal
    sp = m.site_pos[rig.site]
    x_site = -(pos0[2] - sp[2]) + dx_mm / 1000.0
    if side == "fixed":
        size = size0 * scale
        z_site, y_site = -0.0273 - size[2], 0.0
    else:   # 두께(15 mm)를 site y 로 돌려 붙인다
        size = np.array([size0[0], size0[2], size0[1]]) * scale
        z_site, y_site = -0.010, 0.0242 + size[1]
    m.geom_size[b] = size
    # body 좌표: site x → body -z, site y → body +y, site z → body +x (gripperframe quat = Ry(90°))
    m.geom_pos[b] = [sp[0] + z_site, sp[1] + y_site, sp[2] - x_site]
    m.geom_rbound[b] = float(np.linalg.norm(size))
    m.geom_aabb[b] = [0, 0, 0, *size]


def path_poses(rig: Rig, des: Design, xy, yaw_deg, carry=True):
    """한 시도의 계획 자세 목록(사전자세 → 접근 → 파지 → 상승 → 운반 → 놓기)."""
    plan = plan_grasp(rig, des, xy, np.radians(yaw_deg))
    p = des.pitch_at(radial(xy))
    _, R = rig.fk(plan["q"])
    a = R[:, 0]
    tgt = plan["target"]
    out = []
    q = plan["q"].copy()
    for s in np.linspace(1, 0, 13):
        q, _, _ = rig.solve(q, tgt - s * (des.pre_back_m * a - [0, 0, des.pre_up_m]), p, plan["phi"],
                            des.offset, des.branch, iters=60)
        out.append(("approach", q.copy()))
    for dz in np.linspace(0, des.lift_m, 6):
        q, _, _ = rig.solve(q, tgt + [0, 0, dz], p, plan["phi"], des.offset, des.branch, iters=60)
        out.append(("lift", q.copy()))
    if carry:
        goal = np.array(rig.cfg["task"]["goal"]["center_xy"])
        for k in np.linspace(0, 1, 12)[1:]:
            xy_k = np.asarray(xy) + k * (goal - np.asarray(xy))
            q, _, _ = rig.solve(q, np.array([*xy_k, rig.zc + des.lift_m]), des.pitch_at(radial(xy_k)), 0.0,
                                des.offset, des.branch, iters=60)
            out.append(("carry", q.copy()))
        for dz in np.linspace(des.lift_m, 0.004, 6):
            q, _, _ = rig.solve(q, np.array([*goal, rig.zc + dz]), des.pitch_at(radial(goal)), 0.0,
                                des.offset, des.branch, iters=60)
            out.append(("place", q.copy()))
    return out, plan


def bracket_dist(rig: Rig, other, data=None, cap=0.2):
    """브래킷-대상 geom 최소 거리(m, 관통이면 음수). box-box 는 margin 접촉이 보고되지 않아 mj_geomDistance 사용."""
    if rig.bracket_g < 0:
        return 1.0
    m, d = rig.model, (rig.data if data is None else data)
    b = rig.bracket_g
    if other == rig.floor_g:        # 바닥 윗면은 수평면 → 박스 꼭짓점 최저 높이로 정확히 계산
        R = d.geom_xmat[b].reshape(3, 3)
        cs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * m.geom_size[b]
        return float((d.geom_xpos[b] + cs @ R.T)[:, 2].min() - rig.surface_z)
    # 큐브: margin=gap 접촉(힘 없음)으로 거리 측정 (Rig 에서 bracket margin 0.02 → 여기선 0.1 로 잠시 확장)
    m.geom_margin[b] = m.geom_gap[b] = 0.1
    mujoco.mj_collision(m, d)
    best = 0.1
    for i in range(d.ncon):
        c = d.contact[i]
        if {int(c.geom1), int(c.geom2)} == {b, int(other)}:
            best = min(best, float(c.dist))
    m.geom_margin[b] = m.geom_gap[b] = 0.02
    return best


def bracket_clearance(rig: Rig, poses, cube_xy=None, cube_yaw=0.0):
    m, d = rig.model, rig.data
    worst = dict(floor=1.0, cube=1.0)
    where = dict(floor="", cube="")
    for tag, q in poses:
        rig.set_arm(q)
        if cube_xy is not None and tag in ("approach",):
            rig.set_cube(cube_xy[0], cube_xy[1], cube_yaw, z=rig.zc)
        else:
            d.qpos[rig.cq:rig.cq + 3] = [0.0, 0.5, 0.5]
        mujoco.mj_forward(m, d)
        for k, g in (("floor", rig.floor_g), ("cube", rig.cube_g)):
            v = bracket_dist(rig, g)
            if v < worst[k]:
                worst[k], where[k] = v, tag
    return worst, where


def cmd_bracket(rig: Rig, des: Design, quick=False, log=print):
    if rig.bracket_g < 0:
        log("bracket: NOT_RUN (scene 에 wrist_cam_bracket 없음, --scene real 필요)")
        return []
    log("== 1-5 브래킷(가정 30x25x15 mm, 고정 조 바깥면) 최소 거리 [mm] — 경로: 접근·상승·운반·놓기, 큐브는 접근 구간만")
    log("side  scale dx_mm | floor_min(위치·구간)  cube_min(위치·구간)")
    rows = []
    variants = ([(1.0, 0.0, "fixed"), (0.5, 0.0, "fixed"), (1.5, 0.0, "fixed"), (1.0, 20.0, "fixed"), (1.5, 20.0, "fixed"),
                 (1.0, 0.0, "under"), (1.5, 0.0, "under"), (1.0, 20.0, "under")]
                if not quick else [(1.0, 0.0, "fixed"), (1.0, 0.0, "under")])
    yaws = G1_YAWS if not quick else [0, 45]
    m = rig.model
    for sc, dx, side in variants:
        set_bracket(rig, sc, dx, side)
        wf, wc = 1.0, 1.0
        for xy in G1_POSITIONS:
            for yd in yaws:
                poses, plan = path_poses(rig, des, xy, yd)
                w, where = bracket_clearance(rig, poses, xy, np.radians(yd))
                rows.append(dict(side=side, scale=sc, dx_mm=dx, x=xy[0], y=xy[1], yaw=yd, phi=plan["phi"],
                                 floor_mm=1000 * w["floor"], floor_at=where["floor"],
                                 cube_mm=1000 * w["cube"], cube_at=where["cube"]))
                wf, wc = min(wf, w["floor"]), min(wc, w["cube"])
        sub = [r for r in rows if r["scale"] == sc and r["dx_mm"] == dx and r["side"] == side]
        fmin = min(sub, key=lambda r: r["floor_mm"]); cmin = min(sub, key=lambda r: r["cube_mm"])
        log(f"{side:5s} {sc:4.1f} {dx:5.0f} | floor_min {fmin['floor_mm']:+6.1f} mm @({fmin['x']:.2f},{fmin['y']:+.2f}) yaw{fmin['yaw']} "
            f"phi{fmin['phi']:+.0f} {fmin['floor_at']:8s} | cube_min {cmin['cube_mm']:+6.1f} mm @({cmin['x']:.2f},{cmin['y']:+.2f}) "
            f"yaw{cmin['yaw']} {cmin['cube_at']}")
    set_bracket(rig, 1.0, 0.0)
    return rows


# =====================================================================================
# 1-2 실행 래퍼
# =====================================================================================
def cmd_pitch_full(rig: Rig, des: Design, quick=False, log=print):
    table = cmd_pitch(rig, des, quick, log)
    sched = make_schedule(table, des.pitch_grasp_deg)
    log(f"-> pitch(r) 스케줄 (r=어깨축 거리 m, pitch deg): {sched}")
    d2 = Design(**{**des.__dict__, "pitch_table": tuple(sched)})
    log("== 1-2 (b) 운반 경로 (상승 50 mm → 수평 → 목표 (0.39,0) 위) 와 놓기 하강")
    log("start          | 경로 ik_max_mm  joint_jump_max_rad  pitch_dev_deg  floor_min_mm | 놓기 ctrl_z_mm ik_mm floor_mm 손안큐브기울기deg")
    rows = []
    for xy in (G1_POSITIONS if not quick else G1_POSITIONS[:2]):
        w, place = check_transport(rig, d2, np.array(xy))
        rows.append(dict(x=xy[0], y=xy[1], **{f"path_{k}": v for k, v in w.items()}, **(place or {})))
        pl = (f"{place['ctrl_z_mm']:+6.1f} {place['ik_mm']:5.2f} {place['floor_mm']:+6.1f} {place['cube_tilt_deg']:5.1f}"
              if place else "도달 불가")
        log(f"({xy[0]:.2f},{xy[1]:+.2f}) | {1000 * w['err']:8.2f} {w['jump']:12.3f} {w['pitch_dev']:12.2f} "
            f"{1000 * w['floor']:+10.1f} | {pl}")
    return table, sched, rows


# =====================================================================================
# G1 판정
# =====================================================================================
G1_LIMITS = dict(success=0.90, drag_mm=2.0, slip_mm=3.0, vis_pct=90.0)


def summarize(rows, yaws):
    def stats(sub):
        ok = [r for r in sub if r["lifted"]]
        return dict(n=len(sub), success=len(ok) / max(1, len(sub)),
                    drag_max=max([r["drag_mm"] for r in sub] or [0]),
                    drag_p90=float(np.percentile([r["drag_mm"] for r in sub], 90)) if sub else 0.0,
                    slip_p90=float(np.percentile([r["slip_mm"] for r in ok], 90)) if ok else float("nan"),
                    slip_max=max([r["slip_mm"] for r in ok] or [float("nan")]),
                    vis_min=min([r["vis_pre"] for r in sub] or [0]),
                    bracket_hit=sum(1 for r in sub if min(r["bracket_floor_mm"], r["bracket_cube_mm"]) < 0),
                    floor_pen=min([r["floor_pen_mm"] for r in sub] or [0]),
                    retries=sum(1 for r in sub if r["attempts"] > 1),
                    close_axis_mean=float(np.mean([r.get("close_axis_mm", np.nan) for r in sub])) if sub else float("nan"),
                    close_perp_mean=float(np.mean([r.get("close_perp_mm", np.nan) for r in sub])) if sub else float("nan"),
                    drag_axis_mean=float(np.mean([r.get("drag_axis_mm", np.nan) for r in sub])) if sub else float("nan"),
                    drag_perp_mean=float(np.mean([r.get("drag_perp_mm", np.nan) for r in sub])) if sub else float("nan"),
                    yaw_hand_abs_p90=float(np.percentile([abs(r["yaw_in_hand"]) for r in ok], 90)) if ok else float("nan"))
    per_yaw = {y: stats([r for r in rows if r["yaw"] == y]) for y in yaws}
    return stats(rows), per_yaw


def passes(st):
    L = G1_LIMITS
    return (st["success"] >= L["success"] and st["drag_max"] <= L["drag_mm"]
            and (np.isnan(st["slip_p90"]) or st["slip_p90"] <= L["slip_mm"])
            and st["vis_min"] >= L["vis_pct"] and st["bracket_hit"] == 0)


def g1_verdict(rows, yaws):
    tot, per = summarize(rows, yaws)
    if passes(tot):
        return "PASS", None, tot, per
    theta = None
    for y in sorted(yaws):
        sub = [r for r in rows if r["yaw"] <= y]
        if passes(summarize(sub, yaws)[0]):
            theta = y
        else:
            break
    if theta is not None:
        return "HYBRID", theta, tot, per
    return "FAIL", None, tot, per


def g1_verdict_excl_slip(rows, yaws):
    """참고 판정: 상승 중 미끄러짐 기준만 뺀 것 (시뮬 접촉 크리프, 현 수직 파지도 같은 지표 11~19 mm)."""
    saved = G1_LIMITS["slip_mm"]
    G1_LIMITS["slip_mm"] = 1e9
    try:
        v, th, _, _ = g1_verdict(rows, yaws)
    finally:
        G1_LIMITS["slip_mm"] = saved
    return v, th


def cmd_g1(rig: Rig, des: Design, quick=False, log=print, tag="orig"):
    positions = G1_POSITIONS
    yaws = G1_YAWS if not quick else [0, 45]
    seeds = range(3) if not quick else range(1)
    rows = []
    t0 = time.time()
    for i, xy in enumerate(positions):
        for yd in yaws:
            for sd in seeds:
                rng = np.random.default_rng(10007 * i + 101 * yd + sd)
                r = run_trial(rig, des, xy, yd, rng=rng)
                r.update(pos_id=i, seed=sd, scene=tag)
                rows.append(r)
                log(f"[{tag}] ({xy[0]:.2f},{xy[1]:+.2f}) yaw{yd:>3} s{sd} | lift={int(r['lifted'])} att={r['attempts']} "
                    f"qg={r['q_grip']:+.3f} drag={r['drag_mm']:4.1f} ax={r['close_axis_mm']:4.1f}/{r['close_perp_mm']:4.1f} "
                    f"slip={r['slip_mm']:4.1f} phi={r['phi']:+5.1f} resid={r['resid']:+5.1f} yawH={r['yaw_in_hand']:+5.1f} vis={r['vis_pre']:.0f} "
                    f"brk={min(r['bracket_floor_mm'], r['bracket_cube_mm']):+.0f}")
    verdict, theta, tot, per = g1_verdict(rows, yaws)
    v2, th2 = g1_verdict_excl_slip(rows, yaws)
    tot["verdict_excl_slip"], tot["theta_excl_slip"] = v2, th2
    log(f"[{tag}] G1 {verdict} theta*={theta} | 미끄러짐 기준 제외 시 {v2} theta*={th2}  ({time.time() - t0:.0f}s)")
    return rows, verdict, theta, tot, per


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


# =====================================================================================
# 렌더
# =====================================================================================
def render_free(rig: Rig, lookat, azimuth, elevation, distance, w=640, h=480):
    r = mujoco.Renderer(rig.model, height=h, width=w)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat; cam.azimuth = azimuth; cam.elevation = elevation; cam.distance = distance
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    r.update_scene(rig.data, camera=cam, scene_option=opt)
    img = r.render().copy()
    r.close()
    return img


def cmd_render(rig: Rig, des: Design, tag, cases=((0.30, 0.0, 30), (0.30, 0.06, 45)), log=print):
    import cv2
    outs = []
    for (x, y, yd) in cases:
        shots = []

        class Hook(list):
            def append(self_, item):
                tg, top = item
                side = render_free(rig, [x, y, 0.03], 120, -18, 0.32)
                shots.append((tg, top, side))
        run_trial(rig, des, (x, y), yd, frames=Hook())
        rowimgs = []
        for tg, top, side in shots:
            t2 = top.copy(); s2 = side.copy()
            cv2.putText(t2, f"top {tg}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(s2, f"side {tg}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            rowimgs.append(np.vstack([t2, s2]))
        img = np.hstack(rowimgs)
        img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2))
        fn = OUT / f"g1_{tag}_x{int(x*1000)}_y{int(y*1000):+d}_yaw{yd}.png"
        cv2.imwrite(str(fn), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        outs.append(fn)
        log(f"render -> {fn.relative_to(ROOT)}")
    return outs


# =====================================================================================
# 권장 설계 (탐색 결과로 고정) — 결과는 front_grasp_params.yaml 로 저장
# =====================================================================================
DESIGNS = {
    # 원본 모델(학습 환경): 고정 조 볼록 껍질 경사면 때문에 제어점을 손가락 사이 중앙·바깥으로 옮겨야 한다.
    "orig": Design(offset=(-0.010, 0.0, 0.028), yaw_comp=False),
    # 실형상 사본 모델: 고정 조 안쪽 면이 평평 → 고정 조에서 5.5 mm 띄운 기존 수직용 제어점과 같은 깊이.
    "real": Design(offset=(-0.005, 0.0, 0.018), yaw_comp=False),
}


def write_params(path, designs, sched, extra):
    out = {"version": 1, "source": "tools/front_grasp_design.py (docs/24 Phase 1, W2)",
           "frames": {"control_point": "gripperframe + R_site @ offset (m). site +X=접근축, +Z=닫힘축(고정→움직이는 조)",
                      "pitch": "접근축이 수평에서 아래로 기운 각(deg)", "phi": "닫힘축을 수평(φ=0)에서 접근축 둘레로 돌린 각(deg)",
                      "r": "어깨 shoulder_pan 축 (0.0388353, 0) 에서의 수평 거리(m)"},
           "pitch_schedule": {"table_r_pitch": [list(map(float, p)) for p in sched],
                              "rule": "pitch(r) = interp(r, table). 시작 영역 30°, 멀리는 '파지·운반 모두 도달 가능한 최소 pitch + 5°'"},
           "roll_compensation": {"enabled": False,
                                 "formula": "δ = fold_quarter(cube_yaw - atan2(t)) ; φ = atan(tan δ / sin p), 부호는 잔여 정렬오차가 작은 쪽",
                                 "phi_max_deg": None,
                                 "reason_disabled": "1-3 물리 시험: 보정 시 들어올림 real 14/20, orig 4/20 (보정 없음 19~20/20). "
                                                    "φ≥15° 부터 아래쪽 손가락이 바닥에 닿고(-1.4 mm) 기운 손가락이 큐브를 쐐기처럼 밀어냄. "
                                                    "평행 조가 큐브를 스스로 돌려 무는 효과로 충분"},
           "grasp_sequence": {}, "designs": {}}
    for k, d in designs.items():
        out["designs"][k] = {"offset_m": list(d.offset), "pitch_grasp_deg": d.pitch_grasp_deg, "branch": d.branch,
                             "yaw_comp": d.yaw_comp, "phi_max_deg": d.phi_max_deg,
                             "pre_back_m": d.pre_back_m, "pre_up_m": d.pre_up_m,
                             "approach_speed_mps": d.approach_speed_mps, "settle_steps": d.settle_steps,
                             "close_steps": d.close_steps, "grip_open_rad": d.grip_open, "grip_closed_rad": d.grip_closed,
                             "grasp_detect_rad": d.grasp_detect_rad, "lift_m": d.lift_m, "lift_speed_mps": d.lift_speed_mps,
                             "retry": d.retry, "ready_ctrl_point_xyz": list(d.ready_xyz)}
        out["roll_compensation"]["phi_max_deg"] = d.phi_max_deg
    out["grasp_sequence"] = {"steps": ["ready(pitch 30, φ0)", "pre-pose: 파지점 - pre_back·a + pre_up·z (관절 보간 후 정지)",
                                       "직선 접근(approach_speed)", "멈춤: 제어점 오차<1 mm & |qd|<0.02 rad/s + settle_steps",
                                       "닫기(팔 정지, close_steps 또는 그리퍼 정지)", "잡힘 확인 q_grip > grasp_detect_rad",
                                       "성공: 같은 pitch·φ 로 수직 상승 lift_m", "실패: 열기 → 접근축 뒤 40 mm·위 20 mm 후퇴 → 재측정 → 재접근(retry 회)"],
                             "rate_limit": "4관절(+roll) 같은 비율 축소 램프 (docs/24 Phase 5, joint_rate_limit: uniform)"}
    out.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(out, f, allow_unicode=True, sort_keys=False)


# =====================================================================================
# 메인
# =====================================================================================
def cmd_report(log=print):
    """g1_*_summary.json / g1_*.csv → G1_report.md (표)."""
    lines = []
    tags = [t for t in ("orig", "real") if (OUT / f"g1_{t}_summary.json").exists()]
    if not tags:
        log("report: g1 결과 없음")
        return
    hdr = ("| 모델 | yaw | n | 들어올림 | 닫기 전 밀림 max/p90 mm | 닫는 중 큐브 변위 닫힘축/수직 평균 mm | W3 창 drag_axis/perp 평균 mm "
           "| 상승 중 미끄러짐 p90/max mm | 손 안 |yaw| p90 | 접근 직전 가시율 min % | 재접근 | 바닥 관통 min mm | 브래킷 간섭 |")
    sep = "|" + "---|" * 13
    lines += ["# G1 판정 표 (tools/front_grasp_design.py g1)", "", hdr, sep]
    verdicts = {}
    for t in tags:
        js = json.load(open(OUT / f"g1_{t}_summary.json"))
        verdicts[t] = (js["verdict"], js["theta_deg"])
        for k, st in list(js["per_yaw"].items()) + [("전체", js["total"])]:
            lines.append(f"| {t} | {k} | {st['n']} | {100 * st['success']:.0f}% | {st['drag_max']:.1f} / {st['drag_p90']:.1f} | "
                         f"{st.get('close_axis_mean', float('nan')):.1f} / {st.get('close_perp_mean', float('nan')):.1f} | "
                         f"{st.get('drag_axis_mean', float('nan')):.1f} / {st.get('drag_perp_mean', float('nan')):.1f} | "
                         f"{st['slip_p90']:.1f} / {st['slip_max']:.1f} | {st['yaw_hand_abs_p90']:.0f}° | {st['vis_min']:.0f} | "
                         f"{st['retries']} | {st['floor_pen']:.1f} | {st['bracket_hit']} |")
    ex = {t: json.load(open(OUT / f"g1_{t}_summary.json"))["total"] for t in tags}
    lines += ["", "판정: " + ", ".join(f"{t}: {v[0]} (θ*={v[1]})" for t, v in verdicts.items()),
              "참고(미끄러짐 기준 제외): " + ", ".join(f"{t}: {ex[t].get('verdict_excl_slip', 'n/a')} (θ*={ex[t].get('theta_excl_slip')})" for t in tags),
              f"기준: 성공률 ≥ {100 * G1_LIMITS['success']:.0f}%, 닫기 전 밀림 max ≤ {G1_LIMITS['drag_mm']} mm, "
              f"상승 중 미끄러짐 p90 ≤ {G1_LIMITS['slip_mm']} mm (성공 시도), 접근 직전 가시율 min ≥ {G1_LIMITS['vis_pct']}%, 브래킷 간섭 0"]
    (OUT / "G1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for l_ in lines:
        log(l_)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["offset", "probe", "pitch", "bracket", "g1", "render", "report", "all"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--offsets", type=str, default="", help="ox,oy,oz;... (mm)")
    ap.add_argument("--yaws", type=str, default="0,15,30,45")
    ap.add_argument("--comps", type=str, default="0,1")
    ap.add_argument("--scene", choices=["orig", "real"], default="orig",
                    help="orig: 원본 모델(학습 환경과 동일), real: 실형상 고정 조 + 브래킷 사본")
    ap.add_argument("--comp", action="store_true", help="roll 보정 켜기(권장 설계는 끔: 1-3 결과)")
    ap.add_argument("--phi-max", type=float, default=None)
    ap.add_argument("--novis", action="store_true", help="가시율 렌더 생략(빠름)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rig = Rig(SCENE if args.scene == "orig" else SCENE_BRACKET, render=not args.novis)
    des = Design(**DESIGNS[args.scene].__dict__)
    if args.comp:
        des.yaw_comp = True
    if args.phi_max is not None:
        des.phi_max_deg = args.phi_max
    tag = args.scene + ("_comp" if args.comp else "") + (f"_phi{int(args.phi_max)}" if args.phi_max is not None else "") \
        + ("_quick" if args.quick else "")
    sfx = "_quick" if args.quick else ""
    lines = []
    def log(msg):
        print(msg, flush=True)
        lines.append(msg)
    if args.cmd in ("offset", "all"):
        write_csv(OUT / f"offset_scan_{args.scene}{sfx}.csv", cmd_offset(rig, args.quick, log))
    if args.cmd == "probe":
        offs = [tuple(float(v) / 1000 for v in s.split(",")) for s in args.offsets.split(";")] if args.offsets else [des.offset]
        cmd_physics_probe(rig, des, offs, yaws=[int(v) for v in args.yaws.split(",")],
                          comps=[bool(int(v)) for v in args.comps.split(",")], log=log,
                          positions=G1_POSITIONS)
    if args.cmd in ("pitch", "all"):
        table, sched, rows = cmd_pitch_full(rig, des, args.quick, log)
        write_csv(OUT / f"transport_{args.scene}{sfx}.csv", rows)
        with open(OUT / f"pitch_schedule_{args.scene}{sfx}.json", "w") as f:
            json.dump({"table": table, "schedule": sched}, f, indent=1)
    if args.cmd in ("bracket", "all") and args.scene == "real":
        write_csv(OUT / f"bracket_sensitivity{sfx}.csv", cmd_bracket(rig, des, args.quick, log))
    if args.cmd in ("g1", "all"):
        sched_file = OUT / f"pitch_schedule_{args.scene}.json"
        if sched_file.exists():
            des.pitch_table = tuple(tuple(p) for p in json.load(open(sched_file))["schedule"])
        rows, verdict, theta, tot, per = cmd_g1(rig, des, args.quick, log, tag)
        write_csv(OUT / f"g1_{tag}.csv", rows)
        with open(OUT / f"g1_{tag}_summary.json", "w") as f:
            json.dump({"verdict": verdict, "theta_deg": theta, "total": tot,
                       "per_yaw": {str(k): v for k, v in per.items()}, "limits": G1_LIMITS,
                       "design": {k: (list(v) if isinstance(v, tuple) else v) for k, v in des.__dict__.items()}},
                      f, indent=1, default=float)
    if args.cmd in ("render", "all") and not args.quick:
        cmd_render(rig, des, args.scene, log=log)
    if args.cmd == "report" or (args.cmd == "all" and not args.quick):
        cmd_report(log)
        sched = []
        for sc in ("real", "orig"):
            f = OUT / f"pitch_schedule_{sc}.json"
            if f.exists():
                sched = json.load(open(f))["schedule"]
                break
        extra = {"ready_pose_proposal": {"ctrl_point_xyz_m": list(des.ready_xyz), "pitch_deg": des.pitch_grasp_deg,
                                         "phi_deg": 0.0, "gripper_rad": des.grip_open,
                                         "note": "현 ready_tcp (0.24,0,0.085) 수직 자세 대신 pitch 30 자세. 접근 전 관절 이동량 감소"},
                 "model_note": "orig = models/pickplace_scene.xml(학습 환경, 고정 조 볼록 껍질), "
                               "real = models/pickplace_scene_bracket.xml(실형상 고정 조 + 브래킷). 실물 이식은 real 값 사용 권장"}
        write_params(OUT / "front_grasp_params.yaml", DESIGNS, sched, extra)
        log(f"params -> {(OUT / 'front_grasp_params.yaml').relative_to(ROOT)}")
    with open(OUT / f"log_{args.cmd}_{tag}.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
