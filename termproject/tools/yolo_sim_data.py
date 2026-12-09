"""YOLO 사전학습용 합성 프레임 생성 (docs/28 Y2). 실물 /top_cam 과 같은 기하·같은 저장 형식.

실물 카메라 정합 (real/config/homography.yaml 에서 유도, 실측 근거):
- 직하점 camera_nadir_xy·높이 camera_height_m 고정 + 작업판 호모그래피에 아핀 카메라 적합
  → fx 296.7, fy 395.9 px(640x480 기준), fx/fy 0.749 (= 1920x1080→640x480 비등방 축소 0.75 와 일치),
     영상 오른쪽 = 세계 +y 에서 3.4° 회전, 주점(직하점 픽셀) (306.7, 298.3), 아핀 잔차 0.14 px.
- 렌더: 정사각 픽셀로 큰 캔버스를 그린 뒤 960x540(16:9) 창을 잘라 640x480 으로 INTER_AREA 축소(Jetson 과 같은 방식).
라벨: 큐브 윗면 4꼭짓점을 같은 카메라 모델로 투영(원본 프레임 픽셀, OpenCV 규약).
가시율(분할 렌더, 팔 있음 / 팔 숨김 큐브 픽셀 비) ≥ vis_pos 면 양성(전체 박스), < vis_neg 면 음성(큐브 없음으로 학습 → 가림 시 놓침, G5),
그 사이는 ignore. ROI 밖에 걸친 큐브도 ignore.

실행: MUJOCO_GL=egl python -m tools.yolo_sim_data --n 3000 --out logs/yolo/sim/v1
     python -m tools.yolo_sim_data --check      # 카메라 정합 오차만 출력
"""
from __future__ import annotations

import argparse
import colorsys
import math
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
import yaml

from pickplace.env import ROOT, PickPlaceEnv
from tools.yolo_data import make_row, write_labels

OUT_W, OUT_H = 640, 480
WIN_W, WIN_H = 960, 540              # 16:9 센서 창 (렌더 픽셀)
CUBE_HALF = 0.0125
LIGHT_LO, LIGHT_HI = 0.45, 0.85      # 기본 diffuse 0.7 × 배율 (두 광원)
ROBOT_BODIES = ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")


def fit_real_camera(homography_path: Path) -> dict:
    """작업판 호모그래피 → 아핀 핀홀(직하점·높이 고정). 반환: fx, fy, theta, c(주점), nadir, Z, rms_px."""
    d = yaml.safe_load(homography_path.read_text(encoding="utf-8"))
    G = np.linalg.inv(np.asarray(d["H"], float))
    nadir, Z = np.asarray(d["camera_nadir_xy"], float), float(d["camera_height_m"])
    xs, ys = np.meshgrid(np.linspace(0.18, 0.45, 10), np.linspace(-0.12, 0.12, 10))
    W = np.column_stack([xs.ravel(), ys.ravel()])
    P = cv2.perspectiveTransform(W.reshape(-1, 1, 2), G).reshape(-1, 2)
    X = np.column_stack([W - nadir, np.ones(len(W))])
    sol, *_ = np.linalg.lstsq(X, P, rcond=None)
    A, c = sol[:2].T, sol[2]
    rms = float(np.sqrt(((P - X @ sol) ** 2).mean()))
    fx, fy = np.linalg.norm(A[0]) * Z, np.linalg.norm(A[1]) * Z
    theta = math.atan2(A[0, 1], A[0, 0])            # 영상 오른쪽(u)이 가리키는 세계 방향
    return {"fx": fx, "fy": fy, "theta": theta, "c": c, "nadir": nadir, "Z": Z, "affine_rms_px": rms, "G": G}


class SimTopCam:
    """실물 정합 천장 카메라를 PickPlaceEnv 모델에 설치하고 640x480 프레임·투영을 만든다."""

    def __init__(self, env: PickPlaceEnv, cam: dict) -> None:
        self.env, m = env, env.model
        self.f_r = 0.5 * (cam["fy"] * WIN_H / OUT_H + cam["fx"] * WIN_W / OUT_W)
        cu, cv_ = cam["c"]
        pp_win = np.array([(cu + 0.5) * WIN_W / OUT_W - 0.5, (cv_ + 0.5) * WIN_H / OUT_H - 0.5])
        need_x = max(pp_win[0], WIN_W - 1 - pp_win[0])
        need_y = max(pp_win[1], WIN_H - 1 - pp_win[1])
        self.cw, self.ch = int(2 * math.ceil(need_x) + 4), int(2 * math.ceil(need_y) + 4)
        self.x0 = int(round((self.cw - 1) / 2 - pp_win[0]))
        self.y0 = int(round((self.ch - 1) / 2 - pp_win[1]))
        cid = env.cam_top
        m.cam_pos[cid] = [cam["nadir"][0], cam["nadir"][1], env.surface_z + cam["Z"]]
        th = cam["theta"]
        m.cam_quat[cid] = [math.cos(th / 2), 0.0, 0.0, math.sin(th / 2)]
        m.cam_fovy[cid] = math.degrees(2 * math.atan((self.ch / 2) / self.f_r))
        m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), self.cw)
        m.vis.global_.offheight = max(int(m.vis.global_.offheight), self.ch)
        self.rgb = mujoco.Renderer(m, height=self.ch, width=self.cw)
        self.seg = mujoco.Renderer(m, height=self.ch, width=self.cw)
        self.seg.enable_segmentation_rendering()
        bodies = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ROBOT_BODIES}
        self.robot_geoms = np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies])
        self.opt = mujoco.MjvOption()

    def project(self, p_world: np.ndarray) -> np.ndarray:
        """세계 점 (N,3) → 640x480 프레임 픽셀 (OpenCV 규약)."""
        d, cid = self.env.data, self.env.cam_top
        R, cp = d.cam_xmat[cid].reshape(3, 3), d.cam_xpos[cid]
        pc = (np.atleast_2d(p_world) - cp) @ R
        xc = (self.cw - 1) / 2 + self.f_r * pc[:, 0] / -pc[:, 2]
        yc = (self.ch - 1) / 2 - self.f_r * pc[:, 1] / -pc[:, 2]
        u = (xc - self.x0 + 0.5) * OUT_W / WIN_W - 0.5
        v = (yc - self.y0 + 0.5) * OUT_H / WIN_H - 0.5
        return np.column_stack([u, v])

    def _crop(self, img: np.ndarray) -> np.ndarray:
        return img[self.y0:self.y0 + WIN_H, self.x0:self.x0 + WIN_W]

    def frame(self) -> np.ndarray:
        self.rgb.update_scene(self.env.data, camera=self.env.cam_top, scene_option=self.opt)
        rgb = self._crop(self.rgb.render())
        return cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)

    def cube_pixels(self, hide_robot: bool) -> int:
        m = self.env.model
        saved = m.geom_group[self.robot_geoms].copy()
        opt = mujoco.MjvOption()
        if hide_robot:
            m.geom_group[self.robot_geoms] = 5
            opt.geomgroup[5] = 0
        self.seg.update_scene(self.env.data, camera=self.env.cam_top, scene_option=opt)
        s = self._crop(self.seg.render())
        m.geom_group[self.robot_geoms] = saved
        return int(((s[:, :, 0] == self.env.cube_geom) & (s[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))).sum())


def cube_top_corners(env: PickPlaceEnv) -> np.ndarray:
    p, R = env.cube_pos(), env.cube_rot()
    h = CUBE_HALF
    local = np.array([[h, h, h], [-h, h, h], [-h, -h, h], [h, -h, h]])
    up = int(np.argmax(np.abs(R[2])))               # 위를 향한 면 축 (큐브가 넘어져도 윗면)
    if up != 2:
        perm = [i for i in range(3) if i != up] + [up]
        local = local[:, np.argsort(perm)]
    sign = np.sign(R[2, up]) or 1.0
    local[:, up] = h * sign
    return p + local @ R.T


def check(cam_model: SimTopCam, cam: dict) -> dict:
    env = cam_model.env
    mujoco.mj_forward(env.model, env.data)
    xs, ys = np.meshgrid(np.linspace(0.18, 0.45, 10), np.linspace(-0.12, 0.12, 10))
    W = np.column_stack([xs.ravel(), ys.ravel()])
    real = cv2.perspectiveTransform(W.reshape(-1, 1, 2), cam["G"]).reshape(-1, 2)
    sim = cam_model.project(np.column_stack([W, np.full(len(W), env.surface_z)]))
    e = np.linalg.norm(sim - real, axis=1)
    return {"board_reproj_px_rms": float(np.sqrt((e ** 2).mean())), "board_reproj_px_max": float(e.max()),
            "affine_rms_px": float(cam["affine_rms_px"]), "fx": float(cam["fx"]), "fy": float(cam["fy"]),
            "theta_deg": float(math.degrees(cam["theta"])), "fovy_deg": float(env.model.cam_fovy[env.cam_top])}


def randomize_scene(env: PickPlaceEnv, rng: np.random.Generator, base_light: np.ndarray) -> None:
    m = env.model
    hue = rng.uniform(5, 28) / 360.0
    r, g, b = colorsys.hsv_to_rgb(hue, rng.uniform(0.7, 1.0), rng.uniform(0.7, 1.0))
    mid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "object_cube_material")
    m.mat_rgba[mid] = [r, g, b, 1.0]
    # 조명 과노출이면 주황이 노랑으로 포화된다(R 포화, G 상승). 실물 큐브 HSV(H 3~15, S≥100, V≥110) 비율로 범위를 맞췄다.
    m.mat_specular[mid] = rng.uniform(0.0, 0.3)
    m.light_diffuse[:] = base_light * rng.uniform(LIGHT_LO, LIGHT_HI, size=(len(base_light), 1))
    m.light_ambient[:] = rng.uniform(0.0, 0.08)
    m.vis.headlight.diffuse[:] = rng.uniform(0.0, 0.15)        # 기본 헤드라이트(0.4 + 주변 0.1)가 더해져 포화되던 원인
    m.vis.headlight.ambient[:] = rng.uniform(0.0, 0.05)
    m.vis.headlight.specular[:] = 0.0
    m.light_dir[:, :2] = rng.normal(0, 0.15, size=(m.nlight, 2))


def place_arm(env: PickPlaceEnv, rng: np.random.Generator, cube_xy: np.ndarray, mode: str) -> None:
    q = env.data.qpos[env.jq].copy()
    if mode == "hover":
        tgt = np.array([cube_xy[0] + rng.normal(0, 0.03), cube_xy[1] + rng.normal(0, 0.03),
                        env.surface_z + rng.uniform(0.015, 0.16)])
        try:
            if rng.random() < 0.5:
                qs, err = env.kin.solve(q, tgt)
            else:
                qs, err = env.kin.solve(q, tgt, approach="front_tilt", pitch_deg=30.0, phi_deg=rng.uniform(-30, 30))
            if err < 0.02:
                q = np.asarray(qs, float)
        except Exception:
            pass
        q[4] = rng.uniform(-2.7, 2.8) if rng.random() < 0.3 else q[4]
    elif mode == "random":
        q[:5] = [rng.uniform(-1.0, 1.0), rng.uniform(-1.2, 1.5), rng.uniform(-1.5, 1.5),
                 rng.uniform(-1.6, 1.6), rng.uniform(-2.7, 2.8)]
    else:                                             # away: 시야 밖으로 치움
        q[1] = -1.2
    q[5] = rng.uniform(-0.17, 1.2)
    env.data.qpos[env.jq] = q


def augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    f = img.astype(np.float32)
    f = f * rng.uniform(0.9, 1.1, size=3)[None, None, :]                  # 색온도
    f = (f - 128) * rng.uniform(0.8, 1.2) + 128 + rng.uniform(-20, 20)    # 대비·밝기
    f = 255 * np.clip(f / 255, 0, 1) ** rng.uniform(0.8, 1.25)            # 감마
    if rng.random() < 0.3:
        f = cv2.GaussianBlur(f, (3, 3), rng.uniform(0.3, 1.0))
    f += rng.normal(0, rng.uniform(0, 4), f.shape)
    return np.clip(f, 0, 255).astype(np.uint8)


def generate(n: int, out: Path, seed: int, vis_pos: float, vis_neg: float, roi: list, session_size: int) -> dict:
    cam = fit_real_camera(ROOT / "real" / "config" / "homography.yaml")
    env = PickPlaceEnv(render_size=(64, 48))
    env.reset(seed=0)
    sc = SimTopCam(env, cam)
    info = check(sc, cam)
    rng = np.random.default_rng(seed)
    base_light = env.model.light_diffuse.copy()
    (out / "frames").mkdir(parents=True, exist_ok=True)
    rows, counts, t0 = [], {"pos": 0, "neg": 0, "ignore": 0}, time.time()
    x0, y0, x1, y1 = roi
    for k in range(n):
        u = rng.random()
        if u < 0.10:
            xy = np.array([0.9, 0.9])                                       # 큐브 없음
        elif u < 0.55:
            xy = np.array([rng.uniform(0.265, 0.335), rng.uniform(-0.065, 0.065)])   # 시작 영역
        elif u < 0.70:
            xy = np.array([0.39 + rng.normal(0, 0.012), rng.normal(0, 0.012)])        # 목표
        else:
            xy = np.array([rng.uniform(0.20, 0.44), rng.uniform(-0.11, 0.11)])       # 판 전체
        env.reset(seed=int(rng.integers(1 << 30)), options={"cube_xy": xy.tolist(), "cube_yaw": float(rng.uniform(-np.pi, np.pi))})
        randomize_scene(env, rng, base_light)
        mode = rng.choice(["hover", "random", "away"], p=[0.55, 0.25, 0.20])
        place_arm(env, rng, xy, mode)
        if mode == "hover" and rng.random() < 0.15:                         # 들린 큐브
            env.data.qpos[env.cube_qadr + 2] = env.surface_z + CUBE_HALF + rng.uniform(0.01, 0.10)
        mujoco.mj_forward(env.model, env.data)
        img = augment(sc.frame(), rng)
        corners = sc.project(cube_top_corners(env))
        full = sc.cube_pixels(hide_robot=True)
        vis = sc.cube_pixels(hide_robot=False) / full if full > 0 else 0.0
        inside = (corners[:, 0] >= x0 + 2) & (corners[:, 0] <= x1 - 3) & (corners[:, 1] >= y0 + 2) & (corners[:, 1] <= y1 - 3)
        if full == 0 or not inside.any():
            c, ign = None, False
        elif not inside.all():
            c, ign = corners, True
        elif vis >= vis_pos:
            c, ign = corners, False
        elif vis < vis_neg:
            c, ign = None, False
        else:
            c, ign = corners, True
        name = f"frames/{out.name}_{k:05d}.png"
        cv2.imwrite(str(out / name), img)
        rows.append(make_row(name, f"{out.name}_{k // session_size:03d}", c, "sim", vis=vis, ignore=ign, tag=str(mode)))
        counts["ignore" if ign else ("pos" if c is not None else "neg")] += 1
        if (k + 1) % 250 == 0:
            print(f"  {k + 1}/{n}  {counts}  {(time.time() - t0) / (k + 1) * 1e3:.0f} ms/장", flush=True)
    write_labels(out / "labels.csv", rows)
    meta = {"n": n, "seed": seed, "vis_pos": vis_pos, "vis_neg": vis_neg, "counts": counts,
            "camera_check": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items()}}
    (out / "meta.yaml").write_text(yaml.safe_dump(meta, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--out", default="logs/yolo/sim/v1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vis-pos", type=float, default=0.6)
    ap.add_argument("--vis-neg", type=float, default=0.25)
    ap.add_argument("--session-size", type=int, default=200)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--overlay", type=int, default=0, help="라벨 겹침 확인 이미지 N장 저장 (<out>/overlay)")
    args = ap.parse_args()
    det = yaml.safe_load((ROOT / "real/config/real.yaml").read_text(encoding="utf-8"))["detector"]
    if args.check:
        cam = fit_real_camera(ROOT / "real/config/homography.yaml")
        env = PickPlaceEnv(render_size=(64, 48))
        env.reset(seed=0)
        print(yaml.safe_dump(check(SimTopCam(env, cam), cam), sort_keys=False))
        return
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    meta = generate(args.n, out, args.seed, args.vis_pos, args.vis_neg, det["roi_px"], args.session_size)
    print(yaml.safe_dump(meta, allow_unicode=True, sort_keys=False))
    if args.overlay:
        from tools.yolo_data import corners_of, read_labels

        (out / "overlay").mkdir(exist_ok=True)
        for r in read_labels(out / "labels.csv")[: args.overlay]:
            img = cv2.imread(str(out / r["file"]))
            c = corners_of(r)
            if c is not None:
                cv2.polylines(img, [np.round(c).astype(np.int32)], True,
                              (0, 0, 255) if r["ignore"] == "1" else (0, 255, 0), 1)
            cv2.putText(img, f"vis={r['vis']} ign={r['ignore']} {r['tag']}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            cv2.imwrite(str(out / "overlay" / Path(r["file"]).name), img)


if __name__ == "__main__":
    main()
