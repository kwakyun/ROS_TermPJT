"""실물 픽앤플레이스 복구 상태 머신 래퍼 (ROS 비의존 순수 파이썬 모듈).

PolicyRunner / 시뮬레이션 루프에서 RealRunnerAdapter 를 감싸 빈 닫힘(empty_close)과
팔 정지 교착(arm_stall)을 감지하고, 안전한 열기 -> 후퇴 -> 준비 자세 ->
큐브 재검출 대기(WAIT_DETECT) 순으로 복구한 뒤 정책 제어로 복귀한다.
후퇴(LIFT_Z08 상태, 이름은 로그 호환으로 유지): down = 수직 상승 z=0.08 m,
front_tilt = 접근축 뒤로 40 mm·위로 20 mm (앞 접근 파지 순서: 후퇴 -> 사전자세(ready) -> 재접근).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from pickplace.kinematics import GRIPPER_INDEX, JOINT_NAMES, ROLL_INDEX

RECOVERY_STATES = ("POLICY", "OPEN", "LIFT_Z08", "MOVE_READY", "WAIT_DETECT")
_RECOVERY_ACTION = np.array([0.0, 0.0, 0.0, 0.0, -1.0], dtype=float)


class RecoveryWrapper:
    """RealRunnerAdapter 를 감싸는 상태 머신 기반 실물 복구 래퍼."""

    def __init__(self, adapter: Any, rn_cfg: dict | None) -> None:
        self.adapter = adapter
        self.core = adapter.core
        self.kin = adapter.kin
        self.q_ready = np.asarray(adapter.q_ready, dtype=float)

        cfg = rn_cfg or {}
        self.recovery_enabled = bool(cfg.get("recovery_enabled", True))
        self.empty_close_detect_s = float(cfg.get("empty_close_detect_s", 0.3))
        self.stall_detect_s = float(cfg.get("stall_detect_s", 2.5))
        self.retreat_lift_z_m = float(cfg.get("retreat_lift_z_m", 0.08))
        self.wait_visible_frames = int(cfg.get("wait_visible_frames", 5))
        self.max_retries = int(cfg.get("max_retries", 3))
        self.open_timeout_s = float(cfg.get("open_timeout_s", 1.5))
        self.lift_timeout_s = float(cfg.get("lift_timeout_s", 1.5))
        self.ready_timeout_s = float(cfg.get("ready_timeout_s", 2.5))
        self.release_hold_guard_s = float(cfg.get("release_hold_guard_s", 2.5))
        # WAIT_DETECT 타임아웃(<=0 이면 비활성). 만료 시 ready 자세 유지 + trigger/reason 표기
        self.wait_detect_timeout_s = float(cfg.get("wait_detect_timeout_s", 4.0))
        self.reset_time_on_retry = bool(cfg.get("recovery_reset_time_fraction", False))
        # 후퇴 기하: 정책 run_config 의 접근 방식(core.mapper)을 따른다.
        #   down       : 제어점 수직 상승 z = retreat_lift_z_m (기존)
        #   front_tilt : 접근축(수평 성분) 뒤로 retreat_back_m, 위로 retreat_up_m (W2 1-4 파지 순서 ⑤), 같은 pitch 계약 IK
        self.front = bool(getattr(self.core.mapper, "front", False))
        self.retreat_back_m = float(cfg.get("retreat_back_m", 0.04))
        self.retreat_up_m = float(cfg.get("retreat_up_m", 0.02))
        self.retreat_tol_m = float(cfg.get("retreat_tol_m", 0.005))

        self.reset()

    def __getattr__(self, name: str) -> Any:
        # PolicyRunner / sim_faults 가 adapter 속성(raw_to_policy_q 등)에 직접 접근해도 위임
        return getattr(self.adapter, name)

    def reset(self) -> None:
        self.adapter.reset()
        self.state = "POLICY"
        self.recovery_count = 0
        self.trigger: str | None = None
        self.reason: str | None = None
        self.entry_trigger: str | None = None
        self._state_t0 = 0.0
        self._hold_arm_q: np.ndarray | None = None
        self._lift_target_q: np.ndarray | None = None
        self._lift_ik_err = 0.0
        self._lift_xyz: np.ndarray | None = None
        self._rec_trim = np.zeros(5, dtype=float)
        self._empty_acc = 0.0
        self._stall_acc = 0.0
        self._vis_streak = 0
        self._last_cube_seq: int | None = None
        self._q_prev: np.ndarray | None = None
        self._prev_grasped = False
        self._release_t: float | None = None

    def _enter_open(self, t: float, q_meas: np.ndarray, reason: str) -> None:
        self.recovery_count += 1
        self.state = "OPEN"
        self.trigger = reason
        self.entry_trigger = reason
        self.reason = None
        self._state_t0 = float(t)
        self._hold_arm_q = q_meas[:5].copy()
        self._lift_target_q = None
        self._lift_ik_err = 0.0
        self._rec_trim[:] = 0.0
        self._empty_acc = 0.0
        self._stall_acc = 0.0
        self._vis_streak = 0

    def _enter_lift(self, t: float, q_meas: np.ndarray, gp: np.ndarray, g_open: float) -> None:
        self.state = "LIFT_Z08"
        self._state_t0 = float(t)
        self._rec_trim[:] = 0.0
        if self.front:
            _, rot = self.kin.site_pose(q_meas)
            h = np.asarray(rot[:2, 0], dtype=float)
            h = h / (float(np.linalg.norm(h)) + 1e-9)
            lift_xyz = np.array([float(gp[0]) - self.retreat_back_m * h[0], float(gp[1]) - self.retreat_back_m * h[1],
                                 float(gp[2]) + self.retreat_up_m], dtype=float)
        else:
            lift_xyz = np.array([float(gp[0]), float(gp[1]), self.retreat_lift_z_m], dtype=float)
        self._lift_xyz = lift_xyz
        # 계약 IK(core.mapper.solve): down = 기존 kin.solve 와 비트 동일, front_tilt = pitch·해 가족 검사 포함
        q_ik, ik_err, ik_ok = self.core.mapper.solve(q_meas, lift_xyz)
        max_ik = float(self.core.mapper.max_ik_err)
        if (not np.isfinite(ik_err)) or not ik_ok:
            self._lift_target_q = self.q_ready.copy()
            self._lift_target_q[GRIPPER_INDEX] = g_open
            self._lift_ik_err = float(ik_err) if np.isfinite(ik_err) else max_ik
        else:
            q_ik = np.asarray(q_ik, dtype=float).copy()
            if not self.front:              # front_tilt 의 roll 은 IK 계약이 정한다(닫힘축 수평)
                q_ik[ROLL_INDEX] = float(self.q_ready[ROLL_INDEX])
            q_ik[GRIPPER_INDEX] = g_open
            self._lift_target_q = q_ik
            self._lift_ik_err = float(ik_err)

    def _lift_reached(self, gp: np.ndarray) -> bool:
        if self.front:
            return float(np.linalg.norm(np.asarray(gp, dtype=float) - self._lift_xyz)) <= self.retreat_tol_m
        return float(gp[2]) >= (self.retreat_lift_z_m - 0.005)

    def _enter_move_ready(self, t: float) -> None:
        self.state = "MOVE_READY"
        self._state_t0 = float(t)
        self._rec_trim[:] = 0.0

    def _enter_wait_detect(self, t: float) -> None:
        self.state = "WAIT_DETECT"
        self._state_t0 = float(t)
        self._vis_streak = 0
        self._last_cube_seq = None
        self._rec_trim[:] = 0.0

    def _finish_wait_detect(self, q_meas: np.ndarray) -> None:
        # recovery_reset_time_fraction=True 이면 정책 입력 time_fraction 만 재시도 기준으로 초기화한다
        # (실제 30 s 물리 타이머는 policy_runner 의 time.monotonic()-t0 가 별도 소유).
        saved_steps = int(self.core.steps)
        self.adapter.reset()
        if not self.reset_time_on_retry:
            self.core.steps = saved_steps
        self.state = "POLICY"
        self.trigger = None
        self.reason = None
        self._empty_acc = 0.0
        self._stall_acc = 0.0
        self._vis_streak = 0
        self._rec_trim[:] = 0.0
        self._q_prev = q_meas[:5].copy()
        self._prev_grasped = False
        self._release_t = None

    def _apply_recovery_trim(self, q_target: np.ndarray, q_meas: np.ndarray) -> np.ndarray:
        q_cmd = q_target.copy()
        if getattr(self.adapter, "trim_mode", "integral") != "integral":
            return q_cmd
        trim_ki = float(getattr(self.adapter, "trim_ki", 0.0))
        trim_max = float(getattr(self.adapter, "trim_max", 0.0))
        trim_max_vec = getattr(self.adapter, "trim_max_vec", None)
        trim_dz = float(getattr(self.adapter, "trim_dz", 0.0))
        dt = float(self.core.dt)
        has_vec = trim_max_vec is not None and len(trim_max_vec) == 5
        max_cap = float(np.max(trim_max_vec)) if has_vec else trim_max
        if trim_ki > 0.0 and max_cap > 0.0:
            shortfall = q_target[:5] - q_meas[:5]
            for idx in range(5):
                cap_i = float(trim_max_vec[idx]) if has_vec else trim_max
                if cap_i <= 0.0:
                    continue
                if abs(shortfall[idx]) > trim_dz:
                    self._rec_trim[idx] = float(np.clip(
                        self._rec_trim[idx] + trim_ki * shortfall[idx] * dt,
                        -cap_i, cap_i,
                    ))
        q_cmd[:5] += self._rec_trim
        return q_cmd

    def _recovery_outputs(
        self,
        q_cmd: np.ndarray,
        q_target: np.ndarray,
        gp: np.ndarray,
        ik_err: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict, dict]:
        est_xy = getattr(self.core.estimator, "xy", None)
        if est_xy is not None:
            cube_est = np.array([float(est_xy[0]), float(est_xy[1]), float(self.core.rest_z)], dtype=float)
        else:
            cube_est = np.array([0.0, 0.0, float(self.core.rest_z)], dtype=float)

        q_trim_full = np.zeros(len(JOINT_NAMES), dtype=float)
        q_trim_full[:5] = self._rec_trim
        info = {
            "cube_est": cube_est,
            "grasped_est": False,
            "ik_error": float(ik_err),
            "grasp_point": gp.copy(),
        }
        meta = {
            "vision_frozen": False,
            "hold_close": False,
            "q_trim": q_trim_full,
            "recovery_state": self.state,
            "recovery_count": self.recovery_count,
            "recovery_trigger": self.trigger,
            "recovery_reason": self.reason,
        }
        return q_cmd, q_target, _RECOVERY_ACTION.copy(), info, meta

    def _detect_trigger(
        self,
        t: float,
        q_meas: np.ndarray,
        q_cmd: np.ndarray,
        action: np.ndarray,
        info: dict,
        meta: dict,
    ) -> str | None:
        dt = float(self.core.dt)
        grasped_est = bool(info.get("grasped_est", False))
        if (grasped_est or meta.get("post_place_active", False)):
            self._release_t = None
        elif self._prev_grasped and not grasped_est:
            self._release_t = float(t)
        self._prev_grasped = grasped_est

        empty_cond = (
            float(action[4]) > 0.0
            and float(q_meas[GRIPPER_INDEX]) < float(self.core.grasp_detect)
        )
        self._empty_acc = (self._empty_acc + dt) if empty_cond else 0.0

        arm_req = float(np.max(np.abs(q_cmd[:5] - q_meas[:5])))
        arm_stalled = (
            self._q_prev is not None
            and float(np.max(np.abs(q_meas[:5] - self._q_prev))) < 0.001
        )
        self._q_prev = q_meas[:5].copy()

        hold_block = (
            bool(meta.get("hold_close", False))
            or bool(meta.get("hold_open", False))
            or bool(meta.get("post_place_active", False))
        )
        grasp_block = grasped_est
        release_guard = (
            self._release_t is not None
            and (float(t) - self._release_t) <= (self.release_hold_guard_s + 1e-9)
            and float(q_meas[GRIPPER_INDEX]) > 0.35
        )
        stall_cond = (
            (not hold_block)
            and (not grasp_block)
            and (not release_guard)
            and arm_req > 0.005
            and arm_stalled
        )
        self._stall_acc = (self._stall_acc + dt) if stall_cond else 0.0

        if self.recovery_count >= self.max_retries:
            return None
        if (self._empty_acc + 1e-9) >= self.empty_close_detect_s:
            return "empty_close"
        if (self._stall_acc + 1e-9) >= self.stall_detect_s:
            return "arm_stall"
        return None

    def step(
        self,
        t: float,
        q_meas_pol: np.ndarray,
        cxy: np.ndarray | None,
        cyaw: float | None,
        cube_seq: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict, dict]:
        # cube_seq: 검출마다 증가하는 일련번호(없으면 틱 단위 카운트로 폴백).
        q_meas = np.asarray(q_meas_pol, dtype=float)
        if not self.recovery_enabled:
            q_cmd, q_target, action, info, meta = self.adapter.step(t, q_meas, cxy, cyaw)
            out_meta = dict(meta)
            out_meta["recovery_state"] = "POLICY"
            out_meta["recovery_count"] = 0
            out_meta["recovery_trigger"] = None
            return q_cmd, q_target, action, info, out_meta

        if self.state == "POLICY":
            q_cmd, q_target, action, info, meta = self.adapter.step(t, q_meas, cxy, cyaw)
            trigger_reason = self._detect_trigger(t, q_meas, q_cmd, action, info, meta)
            if trigger_reason is not None:
                self._enter_open(t, q_meas, trigger_reason)
                gp = np.asarray(info.get("grasp_point", self.kin.fk(q_meas)["grasp_point"]), dtype=float)
                g_open = float(self.core.mapper.g_open)
                rec_tgt = np.concatenate([self._hold_arm_q, [g_open]])
                return self._recovery_outputs(rec_tgt.copy(), rec_tgt, gp, 0.0)

            out_meta = dict(meta)
            out_meta["recovery_state"] = "POLICY"
            out_meta["recovery_count"] = self.recovery_count
            out_meta["recovery_trigger"] = None
            return q_cmd, q_target, action, info, out_meta

        # 복구 상태 머신 진행 중에는 core.step() 이 호출되지 않으므로 경과 스텝을 동기화
        self.core.steps += 1
        gp = self.kin.fk(q_meas)["grasp_point"]
        g_open = float(self.core.mapper.g_open)

        if self.state == "OPEN":
            if float(q_meas[GRIPPER_INDEX]) >= 0.44 or (float(t) - self._state_t0) >= self.open_timeout_s:
                self._enter_lift(t, q_meas, gp, g_open)
            else:
                q_target = np.concatenate([self._hold_arm_q, [g_open]])
                return self._recovery_outputs(q_target.copy(), q_target, gp, 0.0)

        elif self.state == "LIFT_Z08":
            if self._lift_reached(gp) or (float(t) - self._state_t0) >= self.lift_timeout_s:
                self._enter_move_ready(t)
            else:
                q_target = self._lift_target_q.copy()
                q_cmd = self._apply_recovery_trim(q_target, q_meas)
                return self._recovery_outputs(q_cmd, q_target, gp, self._lift_ik_err)

        elif self.state == "MOVE_READY":
            err_arm = float(np.max(np.abs(q_meas[:5] - self.q_ready[:5])))
            err_g = abs(float(q_meas[GRIPPER_INDEX] - g_open))
            if (err_arm <= 0.05 and err_g <= 0.12) or (float(t) - self._state_t0) >= self.ready_timeout_s:
                self._enter_wait_detect(t)
                q_target = self.q_ready.copy()
                return self._recovery_outputs(q_target.copy(), q_target, gp, 0.0)
            q_target = self.q_ready.copy()
            q_cmd = self._apply_recovery_trim(q_target, q_meas)
            return self._recovery_outputs(q_cmd, q_target, gp, 0.0)

        else:  # WAIT_DETECT
            if cxy is None:
                self._vis_streak = 0
            elif cube_seq is None:
                self._vis_streak += 1
            elif self._last_cube_seq is None or int(cube_seq) != self._last_cube_seq:
                # 새 검출만 카운트. 같은 검출의 캐시 재사용 틱은 증가/리셋 모두 하지 않는다.
                self._vis_streak += 1
                self._last_cube_seq = int(cube_seq)
            q_target = self.q_ready.copy()
            if self._vis_streak >= self.wait_visible_frames:
                self._finish_wait_detect(q_meas)
            elif (
                self.reason is None
                and self.wait_detect_timeout_s > 0.0
                and (float(t) - self._state_t0) >= self.wait_detect_timeout_s
            ):
                # 큐브 미검출: ready 자세 유지, 검출 재개 시 POLICY 복귀. 재복구 루프 없음.
                self.reason = "wait_detect_timeout"
                self.trigger = "wait_detect_timeout"
            return self._recovery_outputs(q_target.copy(), q_target, gp, 0.0)

        # OPEN -> LIFT_Z08 / LIFT_Z08 -> MOVE_READY 전이 직후 첫 명령 생성
        if self.state == "LIFT_Z08":
            q_target = self._lift_target_q.copy()
            q_cmd = self._apply_recovery_trim(q_target, q_meas)
            return self._recovery_outputs(q_cmd, q_target, gp, self._lift_ik_err)

        q_target = self.q_ready.copy()
        q_cmd = self._apply_recovery_trim(q_target, q_meas)
        return self._recovery_outputs(q_cmd, q_target, gp, 0.0)
