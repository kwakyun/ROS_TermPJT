"""실물 수집 프레임 라벨 초안 (docs/28 Y5a·Y7): HSV 초안 → labels.csv + 사람 확인용 대조 시트.

  python -m tools.yolo_label_assist 'logs/yolo/real/20261210/*'                # 세션 폴더마다 labels.csv, review/*.png
  python -m tools.yolo_label_assist logs/yolo/real/20261210/grid --reject 12 57  # 시트 번호로 틀린 라벨 제외(labels_human.csv)
  python -m tools.yolo_label_assist logs/yolo/real/20261210/grid --empty 80      # 큐브 없음으로 확정
  python -m tools.yolo_label_assist logs/yolo/real/20261210/trial_1 --model real/models/cube_obb.pt   # 모델 초안(가림 프레임)

HSV 는 여기서만 쓴다(오프라인 라벨 초안). 실행 경로 탐지는 YOLO 다(조교 공지 12/09).
규칙 (src=hsv, 가림 의심은 ignore 로 두고 사람 확인):
- 태그 empty* : 큐브 없음. HSV 가 무언가 찾으면 ignore(note hsv_fp).
- 그 외 : HSV 검출 → 라벨. 미검출 → ignore(hsv_miss).
  index.csv 관절로 계산한 제어점이 큐브에서 xy near_arm_m 안이고 높이 near_arm_z_m 아래면 ignore(near_arm).
- --model 을 주면 HSV 가 ignore 로 둔 프레임에 YOLO 초안을 넣는다(src=model, 여전히 ignore=1 → 시트에서 확인 후 --accept).
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np
import yaml

from pickplace.env import ROOT
from real.vision import detect_cube_hsv, load_homography
from tools.train_yolo import expand  # noqa: F401  (glob 규칙 공유)
from tools.yolo_data import LABEL_COLUMNS, corners_of, make_row, merged_labels, read_labels, write_labels

SHEET_COLS, SHEET_ROWS = 6, 4


def session_dirs(patterns: list[str]) -> list[Path]:
    import glob

    out = []
    for p in patterns:
        for h in sorted(glob.glob(str(ROOT / p) if not Path(p).is_absolute() else p)):
            if (Path(h) / "index.csv").exists():
                out.append(Path(h))
    if not out:
        raise SystemExit(f"index.csv 가 있는 세션 폴더가 없다: {patterns}")
    return out


def grasp_points(rows: list[dict]) -> list[np.ndarray]:
    from pickplace.env import DEFAULT_MODEL
    from pickplace.kinematics import ArmKinematics

    kin = ArmKinematics(DEFAULT_MODEL)          # 근접 판정용(기본 제어점 오프셋이면 충분)
    out = []
    for r in rows:
        q = [float(r.get(f"q_{n}", "nan")) for n in
             ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]
        out.append(None if any(math.isnan(v) for v in q[:5]) else kin.fk(q)["grasp_point"])
    return out


def draft(sess: Path, det: dict, calib: dict, near_xy: float, near_z: float, model: str | None) -> dict:
    idx = list(csv.DictReader(open(sess / "index.csv", encoding="utf-8")))
    gps = grasp_points(idx)
    hsv_cfg = dict(det["label_assist"], roi_px=det["roi_px"], cube_top_height_m=det["cube_top_height_m"])
    yolo = None
    if model:
        from real.vision_yolo import YoloCubeDetector

        yolo = YoloCubeDetector(dict(det, model=model, conf=0.25))
    rows, cnt = [], {}
    for r, gp in zip(idx, gps):
        img = cv2.imread(str(sess / r["file"]))
        tag = r.get("tag", "")
        d, _ = detect_cube_hsv(img, hsv_cfg, calib)
        note, ign, corners = "", False, None
        if tag.startswith("empty"):
            if d is not None:
                ign, note, corners = True, "hsv_fp", d.corners_px
        elif d is None:
            ign, note = True, "hsv_miss"
        else:
            corners = d.corners_px
            if gp is not None and np.linalg.norm(gp[:2] - d.xy) < near_xy and gp[2] < near_z:
                ign, note = True, "near_arm"
        src = "hsv"
        if ign and yolo is not None and not tag.startswith("empty"):
            dy, dbg = yolo.detect(img, calib)
            if dy is not None:
                corners, src, note = dy.corners_px, "model", f"{note}|model_conf={dbg['conf']:.2f}"
        rows.append(make_row(r["file"], f"{sess.parent.name}_{sess.name}", corners, src, ignore=ign, tag=tag, note=note))
        key = "ignore" if ign else ("pos" if corners is not None else "neg")
        cnt[key] = cnt.get(key, 0) + 1
    write_labels(sess / "labels.csv", rows)
    return cnt


def sheets(sess: Path, det: dict) -> int:
    """ROI 잘라 6x4 대조 시트. 칸 번호 = labels.csv 행 번호(0부터). 초록=라벨, 빨강=ignore 초안."""
    rows = merged_labels(sess)
    x0, y0, x1, y1 = det["roi_px"]
    out = sess / "review"
    out.mkdir(exist_ok=True)
    for f in out.glob("sheet_*.png"):
        f.unlink()
    per = SHEET_COLS * SHEET_ROWS
    for s in range(0, len(rows), per):
        tiles = []
        for i in range(s, s + per):
            if i >= len(rows):
                tiles.append(np.zeros((y1 - y0 + 18, x1 - x0, 3), np.uint8))
                continue
            r = rows[i]
            img = cv2.imread(str(sess / r["file"]))[y0:y1, x0:x1].copy()
            c = corners_of(r)
            col = (0, 0, 255) if r["ignore"] == "1" else (0, 255, 0)
            if c is not None:
                cv2.polylines(img, [np.round(c - [x0, y0]).astype(np.int32)], True, col, 1)
            head = np.zeros((18, x1 - x0, 3), np.uint8)
            cv2.putText(head, f"#{i} {r['tag'][:14]} {r['src']} {r['note'][:12]}", (2, 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
            tiles.append(np.vstack([head, img]))
        grid = [np.hstack(tiles[k:k + SHEET_COLS]) for k in range(0, per, SHEET_COLS)]
        cv2.imwrite(str(out / f"sheet_{s // per:03d}.png"), np.vstack(grid))
    return len(rows)


def human_edit(sess: Path, ids: list[int], mode: str) -> None:
    base = read_labels(sess / "labels.csv")
    hp = sess / "labels_human.csv"
    human = {r["file"]: r for r in read_labels(hp)} if hp.exists() else {}
    for i in ids:
        r = dict(base[i])                              # 시트 번호 = labels.csv 행 번호
        r.update(human.get(r["file"], {}))
        if mode == "reject":
            r.update(ignore=1, src="human", note="rejected")
        elif mode == "empty":
            r = make_row(r["file"], r["session"], None, "human", tag=r.get("tag", ""), note="human_empty")
        elif mode == "accept":
            if corners_of(r) is None:
                raise SystemExit(f"#{i} 에 꼭짓점이 없어 accept 할 수 없다")
            r.update(ignore=0, src="human", note="accepted")
        human[r["file"]] = r
    with open(hp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LABEL_COLUMNS)
        w.writeheader()
        for r in human.values():
            w.writerow({k: r.get(k, "") for k in LABEL_COLUMNS})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--near-arm-m", type=float, default=0.06)
    ap.add_argument("--near-arm-z-m", type=float, default=0.12)
    ap.add_argument("--model", default=None)
    ap.add_argument("--reject", type=int, nargs="*", default=None)
    ap.add_argument("--empty", type=int, nargs="*", default=None)
    ap.add_argument("--accept", type=int, nargs="*", default=None)
    args = ap.parse_args()
    det = yaml.safe_load((ROOT / "real/config/real.yaml").read_text(encoding="utf-8"))["detector"]
    calib = load_homography(str(ROOT / det["homography"]))
    for sess in session_dirs(args.sessions):
        edits = [(m, v) for m, v in (("reject", args.reject), ("empty", args.empty), ("accept", args.accept)) if v]
        if edits:
            for m, v in edits:
                human_edit(sess, v, m)
            n = sheets(sess, det)
            print(f"{sess}: 사람 수정 {edits} → labels_human.csv, 시트 {math.ceil(n / (SHEET_COLS * SHEET_ROWS))}장 재생성")
            continue
        cnt = draft(sess, det, calib, args.near_arm_m, args.near_arm_z_m, args.model)
        n = sheets(sess, det)
        print(f"{sess}: {cnt}  시트 {math.ceil(n / (SHEET_COLS * SHEET_ROWS))}장 → {sess / 'review'}")


if __name__ == "__main__":
    main()
