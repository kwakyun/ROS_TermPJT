"""단계형(staged) 보상.

r = max(단계 보상들) + 정렬 항(sym 전용) - 밀기 패널티 - 행동 비용 (+ 종료 보너스/패널티)

- 단계 보상은 '최댓값'으로 합치기 때문에 앞 단계 보상을 반복해서 모으는 꼼수가 통하지 않는다.
- carry(운반)는 '들린 상태'에서만, release/hold는 '목표 안 + 해제' 상태에서만 준다
  → 밀기 전략, 잡은 채로 목표 위에 머무는 전략을 막는다 (TERM_PROJECT 1.3 반영).
"""
from __future__ import annotations

import numpy as np

from .geometry import align_error, fold_quarter


def staged_reward(s: dict, cfg: dict, variant: str) -> tuple[float, dict]:
    """s: 환경이 넘겨주는 한 스텝 상태(시뮬레이션 참값 사용 가능)."""
    d_reach = float(np.linalg.norm(s["grasp_point"] - s["cube_pos"]))
    d_goal_xy = float(np.linalg.norm(s["cube_pos"][:2] - s["goal_xy"]))
    stage = {
        "reach": cfg["reach_scale"] * (1.0 - np.tanh(10.0 * d_reach)),
        "pre_grasp": (0.5 * (cfg["reach_scale"] + cfg["grasp"])
                      if (d_reach < 0.015 and s.get("grip_closed_cmd", False)
                          and not s["grasped"] and not s["ever_lifted"])
                      else 0.0),
        "grasp": cfg["grasp"] if s["grasped"] else 0.0,
        "lift": (cfg["lift"] * (0.7 + 0.3 * min(s["clearance"] / 0.03, 1.0))
                 if s["lifted"] else 0.0),
        "carry": (cfg["carry"] * (0.6 + 0.4 * (1.0 - np.tanh(10.0 * d_goal_xy)))
                  if s["lifted"] else 0.0),
        "place": cfg["place"] if (s["grasped"] and s["on_floor"] and s["inside_goal"]) else 0.0,
        "place_near": (cfg["carry"] * (0.6 + 0.4 * (1.0 - np.tanh(10.0 * d_goal_xy)))
                       if (s["grasped"] and s["on_floor"] and s["ever_lifted"]
                           and not s["inside_goal"] and d_goal_xy < 0.020)
                       else 0.0),
        "opening": (cfg["place"] + (cfg["release"] - cfg["place"]) * s.get("gripper_open_frac", 0.0)
                    if (s["ever_lifted"] and s["on_floor"] and s["inside_goal"]
                        and not s.get("grip_closed_cmd", True))
                    else 0.0),
        "release": (cfg["release"] + cfg["hold"] * s["hold_fraction"]
                    if (s["released"] and s["on_floor"] and s["inside_goal"] and s["ever_lifted"])
                    else 0.0),
    }
    terms = {"stage": float(max(stage.values()))}
    if variant == "sym":
        w = cfg["align_weight"]
        e_grasp = align_error(s["cube_yaw"], s["gripper_yaw"])
        near = d_reach < 0.04 and not s["grasped"]
        terms["align_grasp"] = w * np.cos(4.0 * e_grasp) if near else 0.0
        carrying_near = s["lifted"] and d_goal_xy < 0.04
        terms["align_place"] = w * np.cos(4.0 * fold_quarter(s["cube_yaw"])) if carrying_near else 0.0
    terms["closed_far"] = (-cfg.get("closed_far_penalty", 0.05)
                           if (s.get("grip_closed_cmd", False) and not s["grasped"]
                               and not s["ever_lifted"] and d_reach > 0.025)
                           else 0.0)
    terms["push"] = -cfg["push_penalty_per_m"] * s["push_displacement"]
    terms["drop"] = -float(cfg.get("drop_penalty", 0.0)) if s.get("dropped_now", False) else 0.0
    opening_now = (s["ever_lifted"] and s["on_floor"] and s["inside_goal"]
                   and not s.get("grip_closed_cmd", True) and not s["released"])
    terms["opening_drift"] = (
        -float(cfg.get("opening_drift_penalty", 0.0))
        * (float(np.linalg.norm(s["action"][:2])) + 0.5 * abs(float(s["action"][3])))
        if opening_now else 0.0
    )
    in_goal_placed = s["ever_lifted"] and s["on_floor"] and s["inside_goal"]
    terms["margin_bonus"] = (
        float(cfg.get("margin_bonus_weight", 0.0)) * float(np.clip(s.get("goal_margin_m", 0.0) / 0.010, 0.0, 1.0))
        if in_goal_placed else 0.0
    )
    outside_idle = s["ever_lifted"] and s["on_floor"] and s["released"] and not s["inside_goal"]
    terms["outside_idle"] = -float(cfg.get("outside_idle_penalty", 0.0)) if outside_idle else 0.0
    carry_scrape = (s["grasped"] and s["ever_lifted"] and d_goal_xy > 0.025
                    and (s["on_floor"] or s["clearance"] < 0.008))
    terms["carry_scrape"] = -float(cfg.get("carry_scrape_penalty", 0.0)) if carry_scrape else 0.0
    terms["action"] = -cfg["action_cost"] * float(np.sum(np.square(s["action"][:4])))
    # ---- 구 docs/24(→ docs/27 §6) Phase 2-4 / W3 권고 항 (가중치 기본 0 → 기존 보상과 같은 값)
    w_gm = float(cfg.get("grasp_motion_penalty", 0.0))       # 닫는 중(손가락 접촉 시작~들기 전) 제어점 수평 이동
    terms["grasp_motion"] = (-w_gm * min(s.get("grasp_motion_m", 0.0) / 0.001, 2.0)) if w_gm else 0.0
    w_fp = float(cfg.get("finger_push_penalty_per_m", 0.0))  # 들기 전, 열린 손가락이 닿아 큐브가 밀린 거리
    terms["finger_push"] = (-w_fp * s.get("finger_push_m", 0.0)) if w_fp else 0.0
    w_hv = float(cfg.get("hover_penalty", 0.0))              # 목표 반경 안에서 잡은 채 공중에 머문 시간 > grace
    terms["hover"] = (-w_hv if s.get("hover_s", 0.0) > float(cfg.get("hover_grace_s", 3.5)) else 0.0) if w_hv else 0.0
    w_ar = float(cfg.get("action_rate_penalty", 0.0))        # 행동 변화량 ‖a_t − a_{t−1}‖ (이동·회전 4축)
    terms["action_rate"] = (-w_ar * float(np.linalg.norm(np.asarray(s["action"][:4]) - np.asarray(s["prev_action"][:4])))
                            if (w_ar and s.get("prev_action") is not None) else 0.0)
    # ---- 놓은 뒤 후퇴 (12/11 실물 3회차: 연 직후 낮은 높이 수평 이동이 큐브를 15 mm 끌어 영역 이탈). 기본 0 → 보상 불변
    w_rl = float(cfg.get("release_lateral_penalty", 0.0))     # 큐브 윗면 근처 높이에서 제어점 수평 이동 (mm/스텝, 3 상한)
    terms["release_lateral"] = (-w_rl * min(s.get("release_lateral_m", 0.0) / 0.001, 3.0)) if w_rl else 0.0
    w_rd = float(cfg.get("release_disturb_penalty_per_m", 0.0))  # 놓은 뒤 로봇 접촉으로 큐브가 밀린 거리
    terms["release_disturb"] = (-w_rd * s.get("release_disturb_m", 0.0)) if w_rd else 0.0
    w_rlift = float(cfg.get("release_lift_bonus", 0.0))       # 놓은 뒤 제어점 높이 (수직 이탈 유도, 0~1)
    terms["release_lift"] = (w_rlift * s.get("release_lift_frac", 0.0)
                             if (w_rlift and s["released"] and s["inside_goal"]) else 0.0)
    # ---- 12/18 첫 닫힘 정렬 (실물 빈 닫힘: 그립점이 큐브 중심보다 10~20 mm 짧고 옆으로 10~20 mm 어긋난 채 닫음).
    # 들기 전 닫힘 지령 전환 순간의 그립점–큐브 중심 수평 거리가 tol 을 넘으면 1회 감점(full 에서 최대). 기본 0 → 보상 불변
    w_fc = float(cfg.get("first_close_penalty", 0.0))
    if w_fc and s.get("close_onset", False) and not s["ever_lifted"]:
        d_xy = float(np.linalg.norm(np.asarray(s["grasp_point"][:2]) - np.asarray(s["cube_pos"][:2])))
        tol, full = float(cfg.get("first_close_tol_m", 0.005)), float(cfg.get("first_close_full_m", 0.015))
        terms["first_close"] = -w_fc * float(np.clip((d_xy - tol) / max(full - tol, 1e-6), 0.0, 1.0))
    else:
        terms["first_close"] = 0.0
    terms["success"] = cfg["success_bonus"] if s["success"] else 0.0
    terms["failure"] = -cfg["failure_penalty"] if s["failure"] else 0.0
    terms["_stage_name"] = max(stage, key=stage.get)  # 디버그용(합산 제외)
    total = sum(v for k, v in terms.items() if not k.startswith("_"))
    return float(total), terms
