"""1일차 실물 궤적 및 추가 시작 자세의 MuJoCo top_view 재렌더링 기반 가림(occlusion) 분석.

1) 실물 로그(logs/real/*.csv)의 첫 1 s 검출 평균을 큐브 참값으로 고정하고(물리 스텝 없이 qpos+mj_forward),
   매 행의 관절각을 재현해 top_view 렌더링 → real/vision.py detect_cube_hsv 실행.
2) 실물 real.yaml 필터(min_area_px, max_area_px, max_aspect_ratio, min_fill_ratio)를
   시뮬레이션 카메라 해상도/배율에 맞게 비례 환산해 적용하고, 무필터(raw contour) 결과도 병행 기록.
3) 추가 시작 위치 3곳 × yaw 2종(0°, 45°)에 대한 정책(A_sym_v8) 시뮬 접근 궤적에도 동일 평가 수행.
4) 실물/시뮬 각각 가림 모델(bias_start_m, loss_dist_m, bias_max_m)을 적합해 occlusion_model.yaml 과
   day1_sim_vs_real.png 를 생성한다.

실행:
  MUJOCO_GL=glfw python -m tools.occlusion_replay \
    --csv logs/real/20261130_214814_trial1.csv logs/real/20261130_215457_trial2.csv \
    --out reports/occlusion --extra-starts
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import yaml

from pickplace.env import ROOT, PickPlaceEnv
from pickplace.evaluate import load_policy
from pickplace.kinematics import JOINT_NAMES

sys.path.insert(0, str(ROOT / "real"))
from vision import color_mask, detect_cube_hsv, load_homography  # noqa: E402

W, H = 640, 480
SIM_HSV_RANGES = [{"low": [40, 80, 60], "high": [85, 255, 255]}]
EXTRA_START_XY = [(0.27, 0.0), (0.33, 0.06), (0.30, -0.06)]
EXTRA_START_YAWS = [0.0, float(np.pi / 4.0)]


def resolve_path(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (ROOT / path)


def project(env: PickPlaceEnv, p_world: np.ndarray) -> np.ndarray:
    cam = env.cam_top
    cp = env.data.cam_xpos[cam]
    R = env.data.cam_xmat[cam].reshape(3, 3)
    pc = R.T @ (p_world - cp)
    f = 0.5 * H / np.tan(0.5 * np.deg2rad(env.model.cam_fovy[cam]))
    return np.array([0.5 * W + f * pc[0] / -pc[2], 0.5 * H - f * pc[1] / -pc[2]])


def build_sim_calibration(env: PickPlaceEnv) -> dict:
    world = np.array([[0.270 + 0.06 * i, 0.06 * j] for i in (-2, 0, 2) for j in (-2, 0, 2)])
    px = np.array([project(env, np.array([x, y, env.surface_z])) for x, y in world])
    Hm, _ = cv2.findHomography(px, world, 0)
    cam = env.data.cam_xpos[env.cam_top]
    return {
        "H": Hm,
        "camera_height_m": float(cam[2] - env.surface_z),
        "camera_nadir_xy": cam[:2].tolist(),
    }


def px_per_m2_at_top(calib: dict, xy: tuple[float, float], cube_top_h: float) -> float:
    """호모그래피 역야코비안 행렬식 * 시차배율^2 로 큐브 윗면의 px/m^2 밀도를 계산한다."""
    H_inv = np.linalg.inv(np.asarray(calib["H"], dtype=float))

    def to_px(x: float, y: float) -> np.ndarray:
        v = H_inv @ np.array([x, y, 1.0])
        return v[:2] / v[2]

    eps = 1e-4
    x0, y0 = xy
    J = np.column_stack([
        (to_px(x0 + eps, y0) - to_px(x0 - eps, y0)) / (2.0 * eps),
        (to_px(x0, y0 + eps) - to_px(x0, y0 - eps)) / (2.0 * eps),
    ])
    h_cam = float(calib["camera_height_m"])
    par = h_cam / (h_cam - cube_top_h)
    return float(abs(np.linalg.det(J)) * (par ** 2))


def measure_unoccluded_sim_area(env: PickPlaceEnv, calib_sim: dict,
                                xy: tuple[float, float] = (0.303, 0.0),
                                yaw: float = 0.047) -> float:
    env.reset(seed=0, options={"cube_xy": list(xy), "cube_yaw": yaw})
    env.data.qpos[env.jq[1]] = -1.2
    mujoco.mj_forward(env.model, env.data)
    img = cv2.cvtColor(env.render("top_view"), cv2.COLOR_RGB2BGR)
    cfg_raw = {
        "hsv_ranges": SIM_HSV_RANGES,
        "min_area_px": 10,
        "max_area_px": 5000,
        "cube_top_height_m": 0.025,
    }
    det, _ = detect_cube_hsv(img, cfg_raw, calib_sim)
    return float(det.area_px) if det is not None else 234.0


def build_sim_detector_configs(real_cfg: dict, real_calib: dict, sim_calib: dict,
                               env: PickPlaceEnv) -> tuple[dict, dict, dict]:
    det_r = real_cfg["detector"]
    cube_h = float(det_r["cube_top_height_m"])
    rho_real = px_per_m2_at_top(real_calib, (0.303, 0.0), cube_h)
    rho_sim = px_per_m2_at_top(sim_calib, (0.303, 0.0), cube_h)
    area_scale = rho_sim / rho_real
    intact_sim_area = measure_unoccluded_sim_area(env, sim_calib)

    filtered_cfg = {
        "hsv_ranges": SIM_HSV_RANGES,
        "min_area_px": float(det_r["label_assist"]["min_area_px"]) * area_scale,
        "max_area_px": float(det_r["label_assist"]["max_area_px"]) * area_scale,
        "max_aspect_ratio": float(det_r["label_assist"]["max_aspect_ratio"]),
        "min_fill_ratio": float(det_r["label_assist"]["min_fill_ratio"]),
        "cube_top_height_m": cube_h,
    }
    raw_cfg = {
        "hsv_ranges": SIM_HSV_RANGES,
        "min_area_px": 12.0,
        "max_area_px": 5000.0,
        "cube_top_height_m": cube_h,
    }
    scaling_info = {
        "rho_real_px_per_m2": round(rho_real, 1),
        "rho_sim_px_per_m2": round(rho_sim, 1),
        "area_scale": round(area_scale, 4),
        "real_min_area_px": float(det_r["label_assist"]["min_area_px"]),
        "sim_min_area_px": round(filtered_cfg["min_area_px"], 2),
        "sim_intact_cube_area_px": round(intact_sim_area, 1),
        "max_aspect_ratio": float(det_r["label_assist"]["max_aspect_ratio"]),
        "min_fill_ratio": float(det_r["label_assist"]["min_fill_ratio"]),
    }
    return filtered_cfg, raw_cfg, scaling_info


def contour_shape(img_bgr: np.ndarray) -> tuple[float, float]:
    mask = color_mask(img_bgr, SIM_HSV_RANGES)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.nan, np.nan
    c = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    w, h = cv2.minAreaRect(c)[1]
    if min(w, h) <= 1e-6:
        return np.nan, np.nan
    return float(max(w, h) / min(w, h)), float(area / (w * h))


def detect_both(env: PickPlaceEnv, filtered_cfg: dict, raw_cfg: dict,
                sim_calib: dict, true_xy: np.ndarray) -> dict:
    img = cv2.cvtColor(env.render("top_view"), cv2.COLOR_RGB2BGR)
    det_f, _ = detect_cube_hsv(img, filtered_cfg, sim_calib)
    det_r, _ = detect_cube_hsv(img, raw_cfg, sim_calib)
    asp, fill = contour_shape(img)
    return {
        "sim_vis": int(det_f is not None),
        "sim_dx": float(det_f.xy[0] - true_xy[0]) if det_f is not None else np.nan,
        "sim_dy": float(det_f.xy[1] - true_xy[1]) if det_f is not None else np.nan,
        "sim_area": float(det_f.area_px) if det_f is not None else np.nan,
        "sim_raw_vis": int(det_r is not None),
        "sim_raw_dx": float(det_r.xy[0] - true_xy[0]) if det_r is not None else np.nan,
        "sim_raw_dy": float(det_r.xy[1] - true_xy[1]) if det_r is not None else np.nan,
        "sim_raw_area": float(det_r.area_px) if det_r is not None else 0.0,
        "sim_raw_asp": asp,
        "sim_raw_fill": fill,
    }


def replay_real_csv(env: PickPlaceEnv, csv_path: Path, filtered_cfg: dict,
                    raw_cfg: dict, sim_calib: dict, stride: int = 1) -> tuple[list[dict], dict]:
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ts = np.array([float(r["t"]) for r in rows])
    vis_r = np.array([int(r["cube_visible"]) for r in rows])
    cx_r = np.array([float(r["cube_x"]) if r["cube_x"] else np.nan for r in rows])
    cy_r = np.array([float(r["cube_y"]) if r["cube_y"] else np.nan for r in rows])
    cyaw_r = np.array([float(r["cube_yaw"]) if r["cube_yaw"] else np.nan for r in rows])
    ag = np.array([float(r["a_grip"]) for r in rows])
    qs = np.array([[float(r[f"q_{n}"]) for n in JOINT_NAMES] for r in rows])

    m1 = (ts <= 1.0) & (vis_r == 1)
    if not np.any(m1):
        raise ValueError(f"{csv_path}: no visible frames in first 1 s")
    true_x = float(np.mean(cx_r[m1]))
    true_y = float(np.mean(cy_r[m1]))
    true_yaw = float(np.mean(cyaw_r[m1]))
    true_xy = np.array([true_x, true_y])

    close_indices = np.where(ag > 0.0)[0]
    first_close_idx = int(close_indices[0]) if len(close_indices) else len(rows)

    half = 0.5 * true_yaw
    cube_qpos = (true_x, true_y, env.rest_z, np.cos(half), 0.0, 0.0, np.sin(half))
    cache: dict[tuple, dict] = {}
    records: list[dict] = []

    env.reset(seed=0, options={"cube_xy": [true_x, true_y], "cube_yaw": true_yaw})

    for i in range(0, len(rows), stride):
        q = qs[i]
        gp = env.kin.fk(q)["grasp_point"]
        d_m = float(np.linalg.norm(gp[:2] - true_xy))
        key = tuple(np.round(q, 5))
        if key not in cache:
            env.data.qpos[env.jq] = q
            env.data.qpos[env.cube_qadr:env.cube_qadr + 7] = cube_qpos
            mujoco.mj_forward(env.model, env.data)
            cache[key] = detect_both(env, filtered_cfg, raw_cfg, sim_calib, true_xy)

        s = cache[key]
        rv = int(vis_r[i])
        rec = {
            "source": csv_path.stem,
            "row_idx": i,
            "t_s": float(ts[i]),
            "phase": "approach" if i < first_close_idx else "post_close",
            "d_m": d_m,
            "gp_z_m": float(gp[2]),
            "real_vis": rv,
            "real_dx_m": float(cx_r[i] - true_x) if rv else np.nan,
            "real_dy_m": float(cy_r[i] - true_y) if rv else np.nan,
            "real_dyaw_rad": float(cyaw_r[i] - true_yaw) if rv else np.nan,
            "sim_vis": s["sim_vis"],
            "sim_dx_m": s["sim_dx"],
            "sim_dy_m": s["sim_dy"],
            "sim_area_px": s["sim_area"],
            "sim_raw_vis": s["sim_raw_vis"],
            "sim_raw_dx_m": s["sim_raw_dx"],
            "sim_raw_dy_m": s["sim_raw_dy"],
            "sim_raw_area_px": s["sim_raw_area"],
            "sim_raw_asp": s["sim_raw_asp"],
            "sim_raw_fill": s["sim_raw_fill"],
        }
        records.append(rec)

    meta = {
        "csv": csv_path.name,
        "rows": len(records),
        "unique_renders": len(cache),
        "true_xy": [round(true_x, 4), round(true_y, 4)],
        "true_yaw_rad": round(true_yaw, 4),
        "first_close_t_s": float(ts[first_close_idx]) if first_close_idx < len(rows) else None,
        "real_vis_count": int(sum(r["real_vis"] for r in records)),
        "sim_vis_count": int(sum(r["sim_vis"] for r in records)),
        "sim_raw_vis_count": int(sum(r["sim_raw_vis"] for r in records)),
    }
    return records, meta


def run_extra_starts(env: PickPlaceEnv, filtered_cfg: dict, raw_cfg: dict,
                     sim_calib: dict, run_name: str = "A_sym_v8",
                     quick: bool = False) -> tuple[list[dict], list[dict]]:
    run_dir = ROOT / "runs" / run_name
    cfg = yaml.safe_load((run_dir / "run_config.yaml").read_text(encoding="utf-8"))
    policy = load_policy(run_dir / "policy_best.zip", cfg["training"]["algorithm"])
    policy_env = PickPlaceEnv(config=cfg)

    starts = EXTRA_START_XY[:2] if quick else EXTRA_START_XY
    yaws = EXTRA_START_YAWS[:1] if quick else EXTRA_START_YAWS

    records: list[dict] = []
    summaries: list[dict] = []

    for xy in starts:
        for yaw in yaws:
            obs, _ = policy_env.reset(seed=0, options={"cube_xy": list(xy), "cube_yaw": yaw})
            q_traj = [policy_env.joint_q()]
            done = False
            grasp_step = None
            steps = 0
            while not done:
                act, _ = policy.predict(obs, deterministic=True)
                obs, _, term, trunc, info = policy_env.step(act)
                steps += 1
                q_traj.append(policy_env.joint_q())
                if grasp_step is None and policy_env.tracker.max_stage >= 1:
                    grasp_step = steps
                done = term or trunc
                if grasp_step is not None and steps >= grasp_step + 5:
                    break

            # 고정 큐브(시작 자세) 위에 접근 궤적 qpos 설정 + mj_forward 재렌더링
            env.reset(seed=0, options={"cube_xy": list(xy), "cube_yaw": yaw})
            half = 0.5 * yaw
            cube_qpos = (xy[0], xy[1], env.rest_z, np.cos(half), 0.0, 0.0, np.sin(half))
            true_xy = np.asarray(xy, dtype=float)
            tag = f"start_{xy[0]:.2f}_{xy[1]:+.2f}_yaw{int(round(np.degrees(yaw)))}"

            ep_recs = []
            for k, q in enumerate(q_traj):
                env.data.qpos[env.jq] = q
                env.data.qpos[env.cube_qadr:env.cube_qadr + 7] = cube_qpos
                mujoco.mj_forward(env.model, env.data)
                gp = env.kin.fk(q)["grasp_point"]
                d_m = float(np.linalg.norm(gp[:2] - true_xy))
                s = detect_both(env, filtered_cfg, raw_cfg, sim_calib, true_xy)
                rec = {
                    "source": tag,
                    "row_idx": k,
                    "t_s": round(k * policy_env.dt, 3),
                    "phase": "approach" if (grasp_step is None or k < grasp_step) else "post_close",
                    "d_m": d_m,
                    "gp_z_m": float(gp[2]),
                    "sim_vis": s["sim_vis"],
                    "sim_dx_m": s["sim_dx"],
                    "sim_dy_m": s["sim_dy"],
                    "sim_area_px": s["sim_area"],
                    "sim_raw_vis": s["sim_raw_vis"],
                    "sim_raw_dx_m": s["sim_raw_dx"],
                    "sim_raw_dy_m": s["sim_raw_dy"],
                    "sim_raw_area_px": s["sim_raw_area"],
                    "sim_raw_asp": s["sim_raw_asp"],
                    "sim_raw_fill": s["sim_raw_fill"],
                }
                ep_recs.append(rec)
                records.append(rec)

            # 소실 거리 요약
            vis_arr = np.array([r["sim_vis"] for r in ep_recs])
            d_arr = np.array([r["d_m"] for r in ep_recs])
            loss_d = float(np.max(d_arr[vis_arr == 0])) if np.any(vis_arr == 0) else 0.0
            raw_vis = np.array([r["sim_raw_vis"] for r in ep_recs])
            raw_loss_d = float(np.max(d_arr[raw_vis == 0])) if np.any(raw_vis == 0) else 0.0
            summaries.append({
                "tag": tag,
                "start_xy": list(xy),
                "yaw_deg": round(float(np.degrees(yaw)), 1),
                "frames": len(ep_recs),
                "sim_vis_frames": int(vis_arr.sum()),
                "sim_loss_first_d_m": round(loss_d, 4),
                "sim_raw_loss_first_d_m": round(raw_loss_d, 4),
            })

    policy_env.close()
    return records, summaries


def piecewise_bias(d: np.ndarray, d_bias: float, d_loss: float, b_max: float) -> np.ndarray:
    if d_bias <= d_loss + 1e-6:
        return np.zeros_like(d)
    frac = np.clip((d_bias - d) / (d_bias - d_loss), 0.0, 1.0)
    return b_max * frac


def fit_occlusion_params(records: list[dict], vis_key: str, dx_key: str,
                         approach_only: bool = True) -> dict:
    """접근 구간(approach) 데이터에서 d_loss, d_bias, b_max 를 적합한다."""
    sub = [r for r in records if (not approach_only or r["phase"] == "approach")]
    d = np.array([r["d_m"] for r in sub], dtype=float)
    z = np.array([r["gp_z_m"] for r in sub], dtype=float)
    v = np.array([r[vis_key] for r in sub], dtype=int)
    dx = np.array([r[dx_key] for r in sub], dtype=float)

    # 각 궤적(source)별 최초 소실 경계 추출
    loss_boundaries = []
    loss_z_vals = []
    for src in sorted({r["source"] for r in sub}):
        idx = [k for k, r in enumerate(sub) if r["source"] == src]
        ds = d[idx]
        zs = z[idx]
        vs = v[idx]
        lost_idx = np.where(vs == 0)[0]
        if len(lost_idx) == 0:
            continue
        k_first_lost = int(lost_idx[0])
        if k_first_lost > 0:
            d_hi = ds[k_first_lost - 1]
            d_lo = ds[k_first_lost]
            loss_boundaries.append(0.5 * (d_hi + d_lo))
            loss_z_vals.append(0.5 * (zs[k_first_lost - 1] + zs[k_first_lost]))

    if loss_boundaries:
        d_loss = float(np.mean(loss_boundaries))
        z_loss = float(np.mean(loss_z_vals))
    else:
        # fallback: max d where invisible
        d_loss = float(np.max(d[v == 0])) if np.any(v == 0) else 0.0
        z_loss = float(np.mean(z[v == 0])) if np.any(v == 0) else np.nan

    # d > d_loss 이고 가시인 점들에서 piecewise-linear bias_x(d) 적합
    m = (v == 1) & np.isfinite(dx) & (d >= d_loss - 0.002)
    d_fit = d[m]
    dx_fit = dx[m]

    # 기준 오차(원거리 baseline, d >= 0.048 m) 제거 여부 확인용
    far_m = d_fit >= 0.048
    baseline_dx = float(np.mean(dx_fit[far_m])) if np.any(far_m) else 0.0

    best = (np.inf, d_loss + 0.010, 0.0)
    if len(d_fit) >= 5:
        for d_bias in np.linspace(d_loss + 0.003, max(d_loss + 0.035, 0.055), 160):
            u = np.clip((d_bias - d_fit) / (d_bias - d_loss), 0.0, 1.0)
            denom = float(np.dot(u, u))
            if denom <= 1e-12:
                continue
            b_max = max(0.0, float(np.dot(u, dx_fit) / denom))
            pred = b_max * u
            sse = float(np.sum((dx_fit - pred) ** 2))
            if sse < best[0]:
                best = (sse, float(d_bias), float(b_max))

    rmse = float(np.sqrt(best[0] / max(len(d_fit), 1))) if np.isfinite(best[0]) else np.nan
    obs_max_dx = float(np.max(dx_fit)) if len(dx_fit) else 0.0
    return {
        "bias_start_m": round(best[1], 4),
        "loss_dist_m": round(d_loss, 4),
        "bias_max_m": round(best[2], 4),
        "observed_max_dx_m": round(obs_max_dx, 4),
        "far_baseline_dx_m": round(baseline_dx, 4),
        "loss_gp_z_m": round(z_loss, 4) if np.isfinite(z_loss) else None,
        "fit_rmse_m": round(rmse, 5) if np.isfinite(rmse) else None,
        "n_fit_points": int(len(d_fit)),
        "per_trial_loss_m": [round(float(x), 4) for x in loss_boundaries],
    }


def save_csv(records: list[dict], out_path: Path) -> None:
    if not records:
        return
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)


def make_plot(day1_records: list[dict], extra_records: list[dict],
              real_fit: dict, sim_fit: dict, sim_raw_fit: dict,
              intact_area_px: float, out_png: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 8.0), sharex=True,
                                   gridspec_kw={"height_ratios": [1.3, 1.0]})

    app = [r for r in day1_records if r["phase"] == "approach"]
    d_app = np.array([r["d_m"] * 1000.0 for r in app])

    # Real approach points
    rv = np.array([r["real_vis"] for r in app]) == 1
    rdx = np.array([r["real_dx_m"] * 1000.0 for r in app])
    ax1.scatter(d_app[rv], rdx[rv], s=24, alpha=0.8, color="#d62728", label="Real log (pre-close)", zorder=4)

    # Sim filtered approach points
    sv = np.array([r["sim_vis"] for r in app]) == 1
    sdx = np.array([r["sim_dx_m"] * 1000.0 for r in app])
    ax1.scatter(d_app[sv], sdx[sv], s=26, marker="^", alpha=0.85, color="#1f77b4",
                label="Sim render (scaled real.yaml filter)", zorder=4)

    # Sim raw (unfiltered contour) approach points
    srv = np.array([r["sim_raw_vis"] for r in app]) == 1
    srdx = np.array([r["sim_raw_dx_m"] * 1000.0 for r in app])
    ax1.scatter(d_app[srv], srdx[srv], s=14, marker="x", alpha=0.55, color="#2ca02c",
                label="Sim render (unfiltered contour)", zorder=3)

    if extra_records:
        ext_app = [r for r in extra_records if r["phase"] == "approach"]
        de = np.array([r["d_m"] * 1000.0 for r in ext_app])
        esv = np.array([r["sim_vis"] for r in ext_app]) == 1
        esdx = np.array([r["sim_dx_m"] * 1000.0 for r in ext_app])
        ax1.scatter(de[esv], esdx[esv], s=12, marker="s", alpha=0.35, color="#9467bd",
                    label="Sim extra starts (filtered)", zorder=2)

    # Fitted curves
    d_grid = np.linspace(15.0, 68.0, 400)
    y_real = piecewise_bias(d_grid / 1000.0, real_fit["bias_start_m"],
                            real_fit["loss_dist_m"], real_fit["bias_max_m"]) * 1000.0
    y_real[d_grid / 1000.0 <= real_fit["loss_dist_m"]] = np.nan
    ax1.plot(d_grid, y_real, color="#d62728", lw=2.2,
             label=f"Real fit (d_bias={real_fit['bias_start_m']*1000:.1f} mm, "
                   f"d_loss={real_fit['loss_dist_m']*1000:.1f} mm, b_max={real_fit['bias_max_m']*1000:.1f} mm)")

    y_raw = piecewise_bias(d_grid / 1000.0, sim_raw_fit["bias_start_m"],
                           sim_raw_fit["loss_dist_m"], sim_raw_fit["bias_max_m"]) * 1000.0
    y_raw[d_grid / 1000.0 <= sim_raw_fit["loss_dist_m"]] = np.nan
    ax1.plot(d_grid, y_raw, color="#2ca02c", lw=1.8, ls="--",
             label=f"Sim unfiltered fit (d_bias={sim_raw_fit['bias_start_m']*1000:.1f} mm, "
                   f"d_loss={sim_raw_fit['loss_dist_m']*1000:.1f} mm, b_max={sim_raw_fit['bias_max_m']*1000:.1f} mm)")

    ax1.axvline(real_fit["loss_dist_m"] * 1000.0, color="#d62728", ls=":", lw=1.5, label="Real loss dist")
    ax1.axvline(sim_fit["loss_dist_m"] * 1000.0, color="#1f77b4", ls=":", lw=1.5, label="Sim filtered loss dist")
    ax1.axhline(0.0, color="gray", lw=0.8, alpha=0.6)
    ax1.set_ylabel("Detection X error dx [mm]")
    ax1.set_title("Day 1 Approach: Cube Detection Bias & Visibility (Real Log vs MuJoCo top_view Replay)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.5, ncol=1)
    ax1.set_ylim(-4.0, 15.0)

    # Bottom panel: binned visibility fraction & sim normalized area
    bins = np.arange(0.0, 72.0, 3.0)
    centers = 0.5 * (bins[:-1] + bins[1:])
    r_vis_bin, s_vis_bin, sr_vis_bin, area_bin = [], [], [], []
    r_vis_all = np.array([r["real_vis"] for r in app], dtype=float)
    s_vis_all = np.array([r["sim_vis"] for r in app], dtype=float)
    sr_vis_all = np.array([r["sim_raw_vis"] for r in app], dtype=float)
    s_area_norm = np.array([r["sim_raw_area_px"] / intact_area_px for r in app], dtype=float)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (d_app >= lo) & (d_app < hi)
        r_vis_bin.append(np.mean(r_vis_all[m]) if np.any(m) else np.nan)
        s_vis_bin.append(np.mean(s_vis_all[m]) if np.any(m) else np.nan)
        sr_vis_bin.append(np.mean(sr_vis_all[m]) if np.any(m) else np.nan)
        area_bin.append(np.mean(s_area_norm[m]) if np.any(m) else np.nan)

    ax2.plot(centers, r_vis_bin, "o-", color="#d62728", lw=2.0, label="Real visibility fraction")
    ax2.plot(centers, s_vis_bin, "^-", color="#1f77b4", lw=2.0, label="Sim visibility (scaled real.yaml filter)")
    ax2.plot(centers, sr_vis_bin, "x--", color="#2ca02c", lw=1.5, label="Sim visibility (unfiltered contour)")
    ax2.plot(centers, area_bin, "s:", color="#ff7f0e", lw=1.6, label="Sim contour area / intact cube area")
    ax2.axvline(real_fit["loss_dist_m"] * 1000.0, color="#d62728", ls=":", lw=1.5)
    ax2.axvline(sim_fit["loss_dist_m"] * 1000.0, color="#1f77b4", ls=":", lw=1.5)
    ax2.set_xlabel("Horizontal distance d = ||grasp_point_xy - cube_xy|| [mm]")
    ax2.set_ylabel("Visibility / Normalized Area")
    ax2.set_ylim(-0.05, 1.12)
    ax2.set_xlim(0.0, 68.0)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="center left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+",
                    default=["logs/real/20261130_214814_trial1.csv",
                             "logs/real/20261130_215457_trial2.csv"])
    ap.add_argument("--out", default="reports/occlusion")
    ap.add_argument("--extra-starts", action="store_true")
    ap.add_argument("--run", default="A_sym_v8")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    out_dir = resolve_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    real_cfg = yaml.safe_load((ROOT / "real/config/real.yaml").read_text(encoding="utf-8"))
    real_calib = load_homography(str(ROOT / real_cfg["detector"]["homography"]))

    env = PickPlaceEnv(render_size=(W, H))
    env.reset(seed=0)
    sim_calib = build_sim_calibration(env)
    filtered_cfg, raw_cfg, scaling_info = build_sim_detector_configs(real_cfg, real_calib, sim_calib, env)

    stride = 3 if args.quick else 1
    day1_records: list[dict] = []
    trial_metas: list[dict] = []
    for p in args.csv:
        recs, meta = replay_real_csv(env, resolve_path(p), filtered_cfg, raw_cfg, sim_calib, stride=stride)
        day1_records.extend(recs)
        trial_metas.append(meta)

    extra_records: list[dict] = []
    extra_summaries: list[dict] = []
    if args.extra_starts:
        extra_records, extra_summaries = run_extra_starts(
            env, filtered_cfg, raw_cfg, sim_calib, run_name=args.run, quick=args.quick
        )

    save_csv(day1_records, out_dir / "day1_replay.csv")
    if extra_records:
        save_csv(extra_records, out_dir / "extra_starts_replay.csv")

    real_fit = fit_occlusion_params(day1_records, "real_vis", "real_dx_m", approach_only=True)
    sim_day1_fit = fit_occlusion_params(day1_records, "sim_vis", "sim_dx_m", approach_only=True)
    sim_raw_fit = fit_occlusion_params(day1_records, "sim_raw_vis", "sim_raw_dx_m", approach_only=True)
    sim_all_fit = fit_occlusion_params(day1_records + extra_records, "sim_vis", "sim_dx_m", approach_only=True)

    make_plot(day1_records, extra_records, real_fit, sim_day1_fit, sim_raw_fit,
              scaling_info["sim_intact_cube_area_px"], out_dir / "day1_sim_vs_real.png")

    bias_dir_desc = "+x (away from robot base / along arm approach axis)"
    model_yaml = {
        "source": "real_log_and_sim_render",
        "real": {
            "bias_start_m": real_fit["bias_start_m"],
            "loss_dist_m": real_fit["loss_dist_m"],
            "bias_max_m": real_fit["bias_max_m"],
            "bias_dir": bias_dir_desc,
        },
        "sim": {
            "bias_start_m": sim_day1_fit["bias_start_m"],
            "loss_dist_m": sim_day1_fit["loss_dist_m"],
            "bias_max_m": sim_day1_fit["bias_max_m"],
            "bias_dir": bias_dir_desc,
        },
        "recommended_for_harness": "real",
        "diagnostics": {
            "filter_scaling": scaling_info,
            "real_fit": real_fit,
            "sim_day1_filtered_fit": sim_day1_fit,
            "sim_day1_unfiltered_fit": sim_raw_fit,
            "sim_all_starts_filtered_fit": sim_all_fit,
            "day1_trials": trial_metas,
            "extra_starts": extra_summaries,
        },
    }
    (out_dir / "occlusion_model.yaml").write_text(
        yaml.safe_dump(model_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    env.close()

    print("=== Filter Scaling (real.yaml -> sim 640x480) ===")
    print(scaling_info)
    print("=== Day 1 Trials ===")
    for m in trial_metas:
        print(m)
    if extra_summaries:
        print("=== Extra Starts ===")
        for s in extra_summaries:
            print(s)
    print("=== Fitted Occlusion Params ===")
    print("REAL:", real_fit)
    print("SIM (filtered, day1):", sim_day1_fit)
    print("SIM (unfiltered, day1):", sim_raw_fit)
    print("SIM (filtered, day1+extra):", sim_all_fit)


if __name__ == "__main__":
    main()
