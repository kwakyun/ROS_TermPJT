"""로봇 기구학(FK/IK) — 시뮬레이션 환경과 실물 policy_runner가 같은 코드를 사용한다.

핵심 정의 (models/robot.xml 의 gripperframe site 기준, 실측으로 확인)
- site +X : 접근 축 (손목 → 손가락 끝). Top-down 자세에서는 world -Z 를 향해야 함
- site +Z : 그리퍼 닫힘 축 (고정 손가락 → 움직이는 손가락 방향)
- gripperframe 원점은 '고정 손가락 끝' 근처이다.
- 제어점(grasp point) = gripperframe + 18 mm(+Z) - 5 mm(+X). 고정 손가락 안쪽 면이 site z=0 이므로
  큐브 반변 12.5 mm + 여유 5.5 mm. 닫으면 움직이는 손가락이 큐브를 고정 손가락 쪽으로 밀어 붙여 잡는다.
  (실측: 그리퍼 0.55 rad 에서 손가락 간격 약 50 mm, 0.10 rad 에서 23 mm)

IK: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex 4관절로
    approach="down"(기본, 기존 정책): (1) 제어점 위치 3개 + (2) 접근 축이 아래를 향하는 자세를 DLS 로 푼다.
        wrist_roll(그리퍼 yaw)과 gripper는 IK 밖에서 직접 명령한다.
    approach="front_tilt"(구 docs/24(→ docs/27 §6) Phase 2, W2 설계): 제어점 위치 3개 + 접근 축 pitch(수평에서 아래로 기운 각) 1개를
        4관절 DLS 로 풀고, 매 반복 wrist_roll 을 해석적으로 맞춰 닫힘 축(site +Z)을 접근 축 둘레 φ 에 둔다.
        φ=0 이면 닫힘 축은 수평, 방향 t = branch·(-h_y, h_x, 0) (h = 접근 축 수평 방향).
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np

JOINT_NAMES = (
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
)
IK_JOINTS = 4
ROLL_INDEX = 4
GRIPPER_INDEX = 5
GRASP_OFFSET_LOCAL = np.array([-0.005, 0.0, 0.018])   # gripperframe 기준 (고정 손가락 안쪽 면에서 18 mm)
DOWN = np.array([0.0, 0.0, -1.0])
SHOULDER_XY = np.array([0.0388353, 0.0])               # shoulder_pan 축 (robot.xml) — 해 가족 판정용
APPROACHES = ("down", "front_tilt")
FRONT_W_PITCH = 0.5                                    # front_tilt 자세 오차 가중치 (W2 Rig.solve 와 같음)


def wrap_pi(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


class ArmKinematics:
    """MuJoCo 모델을 '계산기'로만 쓰는 FK/IK. 물리 스텝은 진행하지 않는다."""

    def __init__(self, model_path: str | Path | None = None,
                 model: mujoco.MjModel | None = None,
                 iterations: int = 40, damping: float = 0.02,
                 orientation_weight: float = 0.08) -> None:
        if model is None:
            model = mujoco.MjModel.from_xml_path(str(model_path))
        self.model = model
        self.data = mujoco.MjData(model)
        self.iterations = int(iterations)
        self.damping = float(damping)
        self.w_ori = float(orientation_weight)
        jid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES]
        if min(jid) < 0:
            raise ValueError("robot joints not found in model")
        self.qadr = model.jnt_qposadr[jid].astype(int)
        self.dadr = model.jnt_dofadr[jid].astype(int)
        self.ranges = model.jnt_range[jid].copy()
        self.site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))
        # 제어점 오프셋(gripperframe 기준). 기본 = GRASP_OFFSET_LOCAL. 설정(control.grasp_offset_local)은
        # controller.configure_kinematics 가 한 곳에서만 바꾼다 → FK 관측·IK·실물 PolicyCore 가 같은 값을 쓴다.
        self.grasp_offset = GRASP_OFFSET_LOCAL.copy()
        self.last_pitch_err_deg = 0.0

    # ------------------------------------------------------------------ FK
    def _set(self, q: Sequence[float]) -> None:
        self.data.qpos[self.qadr] = np.asarray(q, dtype=float)
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def site_pose(self, q: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        self._set(q)
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    @staticmethod
    def grasp_point_from_pose(pos: np.ndarray, rot: np.ndarray, offset=None) -> np.ndarray:
        return pos + rot @ (GRASP_OFFSET_LOCAL if offset is None else np.asarray(offset, dtype=float))

    @staticmethod
    def pitch_of(rot: np.ndarray) -> float:
        """접근 축(site +X)이 수평에서 아래로 기운 각 [deg]."""
        return float(np.degrees(np.arcsin(np.clip(-rot[2, 0], -1.0, 1.0))))

    @staticmethod
    def closing_frame(a: np.ndarray, branch: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """접근 축 a 에 수직인 수평 단위벡터 t (φ=0 닫힘 축)와 b = a × t."""
        h = np.array([a[0], a[1], 0.0])
        h /= np.linalg.norm(h) + 1e-12
        t = branch * np.array([-h[1], h[0], 0.0])
        return t, np.cross(a, t)

    @classmethod
    def phi_of(cls, rot: np.ndarray, branch: int = 1) -> float:
        """닫힘 축을 수평(t)에서 접근 축 둘레로 돌린 각 φ [deg]."""
        t, b = cls.closing_frame(rot[:, 0], branch)
        z = rot[:, 2]
        return float(np.degrees(np.arctan2(z @ b, z @ t)))

    @staticmethod
    def gripper_yaw_from_rot(rot: np.ndarray) -> float:
        """닫힘 축(site +Z)의 수평면 방향각. 그리퍼는 180° 대칭이므로 [-π/2, π/2)로 접는다."""
        axis = rot[:, 2]
        yaw = float(np.arctan2(axis[1], axis[0]))
        return float((yaw + np.pi / 2) % np.pi - np.pi / 2)

    def fk(self, q: Sequence[float]) -> dict:
        pos, rot = self.site_pose(q)
        return {
            "tcp": pos,
            "grasp_point": pos + rot @ self.grasp_offset,
            "gripper_yaw": self.gripper_yaw_from_rot(rot),
            "approach_down_cos": float(rot[:, 0] @ DOWN),
        }

    # ------------------------------------------------------------------ IK
    def solve(self, q_now: Sequence[float], target_grasp_point: Sequence[float],
              approach: str = "down", pitch_deg: float | None = None, phi_deg: float = 0.0,
              offset=None, branch: int = 1, iterations: int | None = None
              ) -> tuple[np.ndarray, float]:
        """4관절 IK. 반환: (6관절 목표, 위치 오차[m]).

        approach="down"(기본): 기존과 비트 단위로 같은 계산. roll·gripper 는 q_now 값을 유지한다.
        approach="front_tilt": pitch_deg(필수)·phi_deg·branch 로 접근 자세를 고정하고 roll 도 함께 정한다.
            gripper 는 q_now 값 유지. 실제 pitch 오차[deg]는 self.last_pitch_err_deg 에 남긴다.
        offset: 제어점 오프셋(gripperframe 기준). None 이면 self.grasp_offset.
        """
        if approach == "front_tilt":
            if pitch_deg is None:
                raise ValueError("front_tilt IK needs pitch_deg")
            return self._solve_front_tilt(q_now, target_grasp_point, float(pitch_deg), float(phi_deg),
                                          self.grasp_offset if offset is None else np.asarray(offset, float),
                                          int(branch), self.iterations if iterations is None else int(iterations))
        if approach != "down":
            raise ValueError(f"unknown approach {approach!r} (expected one of {APPROACHES})")
        off = self.grasp_offset if offset is None else np.asarray(offset, dtype=float)
        q = np.asarray(q_now, dtype=float).copy()
        target = np.asarray(target_grasp_point, dtype=float)
        err_norm = np.inf
        dofs = self.dadr[:IK_JOINTS]
        for _ in range(self.iterations):
            self._set(q)
            pos = self.data.site_xpos[self.site]
            rot = self.data.site_xmat[self.site].reshape(3, 3)
            point = pos + rot @ off
            e_pos = target - point
            e_ori = np.cross(rot[:, 0], DOWN)          # 접근 축을 아래로 돌리는 회전 벡터
            err_norm = float(np.linalg.norm(e_pos))
            if err_norm < 2e-4 and np.linalg.norm(e_ori) < 2e-3:
                break
            self._jacp[:] = 0.0
            self._jacr[:] = 0.0
            mujoco.mj_jac(self.model, self.data, self._jacp, self._jacr, point,
                          self.model.site_bodyid[self.site])
            jac = np.vstack((self._jacp[:, dofs], self.w_ori * self._jacr[:, dofs]))
            err = np.concatenate((e_pos, self.w_ori * e_ori))
            dq = jac.T @ np.linalg.solve(jac @ jac.T + self.damping ** 2 * np.eye(6), err)
            dq = np.clip(dq, -0.15, 0.15)
            q[:IK_JOINTS] = np.clip(q[:IK_JOINTS] + dq,
                                    self.ranges[:IK_JOINTS, 0], self.ranges[:IK_JOINTS, 1])
        self._set(q)
        pos = self.data.site_xpos[self.site]
        rot = self.data.site_xmat[self.site].reshape(3, 3)
        err_norm = float(np.linalg.norm(target - (pos + rot @ off)))
        self.last_pitch_err_deg = 0.0
        return q, err_norm

    # ------------------------------------------------------------------ front_tilt IK (W2 Rig.solve 이식)
    def _solve_front_tilt(self, q_now, target, pitch_deg: float, phi_deg: float, off: np.ndarray,
                          branch: int, iterations: int, tol_pos: float = 1e-4, tol_ori: float = 1e-3
                          ) -> tuple[np.ndarray, float]:
        m = self.model
        q = np.asarray(q_now, dtype=float).copy()
        target = np.asarray(target, dtype=float)
        p, phi = np.radians(pitch_deg), np.radians(phi_deg)
        sp, cp = np.sin(p), np.cos(p)
        cphi, sphi = np.cos(phi), np.sin(phi)
        dofs = self.dadr[:IK_JOINTS]
        lo_r, hi_r = self.ranges[ROLL_INDEX]
        w = FRONT_W_PITCH
        for _ in range(iterations):
            self._set(q)
            rot = self.data.site_xmat[self.site].reshape(3, 3)
            a, z = rot[:, 0], rot[:, 2]
            t, b = self.closing_frame(a, branch)
            z_des = cphi * t + sphi * b
            dr = float(np.arctan2(np.cross(z, z_des) @ a, z @ z_des))
            q[ROLL_INDEX] = float(np.clip(q[ROLL_INDEX] - dr, lo_r, hi_r))    # roll 관절축 = -a
            self._set(q)
            pos = self.data.site_xpos[self.site]
            rot = self.data.site_xmat[self.site].reshape(3, 3)
            a = rot[:, 0]
            point = pos + rot @ off
            h = a[:2] / (np.linalg.norm(a[:2]) + 1e-9)
            a_t = np.array([cp * h[0], cp * h[1], -sp])
            e = np.concatenate((target - point, w * np.cross(a, a_t)))
            if np.linalg.norm(e[:3]) < tol_pos and np.linalg.norm(e[3:]) < tol_ori and abs(dr) < 1e-3:
                break
            self._jacp[:] = 0.0
            self._jacr[:] = 0.0
            mujoco.mj_jac(m, self.data, self._jacp, self._jacr, point, m.site_bodyid[self.site])
            jac = np.vstack((self._jacp[:, dofs], w * self._jacr[:, dofs]))
            dq = jac.T @ np.linalg.solve(jac @ jac.T + self.damping ** 2 * np.eye(6), e)
            q[:IK_JOINTS] = np.clip(q[:IK_JOINTS] + np.clip(dq, -0.1, 0.1),
                                    self.ranges[:IK_JOINTS, 0], self.ranges[:IK_JOINTS, 1])
        self._set(q)
        pos = self.data.site_xpos[self.site]
        rot = self.data.site_xmat[self.site].reshape(3, 3)
        self.last_pitch_err_deg = abs(self.pitch_of(rot) - pitch_deg)
        return q, float(np.linalg.norm(target - (pos + rot @ off)))

    def family_ok(self, q: Sequence[float], target: Sequence[float], margin: float = 0.02) -> bool:
        """front_tilt 해 가족: 접근 방위가 어깨→목표 바깥쪽이고, 관절 0..4 가 한계에서 margin 이상 떨어짐."""
        q = np.asarray(q, dtype=float)
        _, rot = self.site_pose(q)
        rad = np.asarray(target[:2], dtype=float) - SHOULDER_XY
        if float(rot[:2, 0] @ rad) <= 0.0:
            return False
        lo, hi = self.ranges[:5, 0], self.ranges[:5, 1]
        return bool(np.all(np.minimum(q[:5] - lo, hi - q[:5]) >= margin))

    def solve_multi(self, target: Sequence[float], pitch_deg: float, phi_deg: float = 0.0, offset=None,
                    branch: int = 1, grip: float = 0.55, iterations: int = 150) -> tuple[np.ndarray, float]:
        """front_tilt 계획용 다중 초기값(lift × elbow 4×4) IK. 해 가족 밖의 해는 크게 감점해 고른다."""
        target = np.asarray(target, dtype=float)
        pan = float(np.arctan2(target[1] - SHOULDER_XY[1], target[0] - SHOULDER_XY[0]))
        best = None
        for lift in (-0.6, 0.0, 0.5, 1.0):
            for elbow in (-0.8, 0.0, 0.8, 1.4):
                q0 = np.array([pan, lift, elbow, 0.8, branch * 1.6, grip])
                q, err = self.solve(q0, target, "front_tilt", pitch_deg, phi_deg, offset, branch, iterations)
                score = err * 1000.0 + self.last_pitch_err_deg + (0.0 if self.family_ok(q, target) else 1000.0)
                if best is None or score < best[0]:
                    best = (score, q, err, self.last_pitch_err_deg)
        _, q, err, perr = best
        self.last_pitch_err_deg = perr
        return q, err
