"""YOLO 큐브 탐지 평가 + 같은 프레임 HSV(Before) 비교 (docs/28 §1 G2~G6, §5 V1).

  python -m tools.eval_yolo_cube --model real/models/cube_obb_sim.pt --frames logs/yolo/sim/v1b --split test
  python -m tools.eval_yolo_cube --model real/models/cube_obb.pt --frames 'logs/yolo/real/20261210/*' --split test --out reports/yolo/v1_real.yaml

- YOLO 는 실행 경로와 같은 vision_yolo.YoloCubeDetector(real.yaml detector)로 돌린다.
- 참값은 라벨 꼭짓점을 같은 corners_to_detection 으로 변환한 값 → 탐지기 오차만 본다(호모그래피 오차 제외).
- 지표: 재현율(가림 없는 양성), 위치 오차 중앙값·p95 [mm], yaw 오차(90° 접음) [deg], 틀린 위치(> 10 mm, G5),
  음성 프레임 오검출률, 추론 지연 p50·p95 [ms]. 태그 묶음(occl/trial 등)별로도 낸다.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from pickplace.env import ROOT
from pickplace.geometry import fold_quarter
from real.vision import corners_to_detection, detect_cube_hsv, load_homography
from real.vision_yolo import YoloCubeDetector
from tools.train_yolo import expand
from tools.yolo_data import corners_of, merged_labels, split_of

WRONG_MM = 10.0


def summarize(rows: list[dict]) -> dict:
    pos = [r for r in rows if r["has"]]
    neg = [r for r in rows if not r["has"]]
    det_pos = [r for r in pos if r["det"]]
    e = np.array([r["err_mm"] for r in det_pos]) if det_pos else np.array([np.nan])
    ye = np.array([r["yaw_deg"] for r in det_pos]) if det_pos else np.array([np.nan])
    wrong = sum(1 for r in det_pos if r["err_mm"] > WRONG_MM) + sum(1 for r in neg if r["det"])
    return {
        "n_pos": len(pos), "n_neg": len(neg),
        "recall": round(len(det_pos) / len(pos), 4) if pos else None,
        "err_mm_med": round(float(np.median(e)), 2), "err_mm_p95": round(float(np.percentile(e, 95)), 2),
        "yaw_deg_med": round(float(np.median(ye)), 2), "yaw_deg_p95": round(float(np.percentile(ye, 95)), 2),
        "wrong_gt10mm_or_fp": int(wrong),
        "fp_rate_neg": round(sum(r["det"] for r in neg) / len(neg), 4) if neg else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--frames", nargs="+", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    ap.add_argument("--split-override", nargs="*", default=[])
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--no-hsv", action="store_true")
    ap.add_argument("--max", type=int, default=0, help="최대 프레임 수 (0 = 전부)")
    ap.add_argument("--out", default=None, help="결과 yaml (예: reports/yolo/<이름>.yaml)")
    args = ap.parse_args()

    det_cfg = yaml.safe_load((ROOT / "real/config/real.yaml").read_text(encoding="utf-8"))["detector"]
    det_cfg = dict(det_cfg, model=args.model)
    if args.conf is not None:
        det_cfg["conf"] = args.conf
    calib = load_homography(str(ROOT / det_cfg["homography"]))
    yolo = YoloCubeDetector(det_cfg)
    hsv_cfg = dict(det_cfg["label_assist"], roi_px=det_cfg["roi_px"], cube_top_height_m=det_cfg["cube_top_height_m"])
    override = dict(s.split("=", 1) for s in args.split_override)
    h = float(det_cfg["cube_top_height_m"])

    res = {"yolo": [], "hsv": []}
    lat = []
    n = 0
    for fd in expand(args.frames):
        for r in merged_labels(fd):
            if str(r.get("ignore", "0")) == "1":
                continue
            sp = override.get(r["session"]) or split_of(r["session"], args.val_frac, args.test_frac)
            if args.split != "all" and sp != args.split:
                continue
            img = cv2.imread(str(fd / r["file"]))
            c = corners_of(r)
            truth = corners_to_detection(c, 0.0, h, calib) if c is not None else None
            t0 = time.perf_counter()
            dy, _ = yolo.detect(img, calib)
            lat.append((time.perf_counter() - t0) * 1e3)
            tag = r.get("tag", "")
            for name, d in (("yolo", dy), ("hsv", None if args.no_hsv else detect_cube_hsv(img, hsv_cfg, calib)[0])):
                if name == "hsv" and args.no_hsv:
                    continue
                row = {"has": truth is not None, "det": d is not None, "tag": tag, "err_mm": np.nan, "yaw_deg": np.nan}
                if truth is not None and d is not None:
                    row["err_mm"] = float(np.linalg.norm(d.xy - truth.xy) * 1000)
                    row["yaw_deg"] = float(abs(np.degrees(fold_quarter(d.yaw - truth.yaw))))
                res[name].append(row)
            n += 1
            if args.max and n >= args.max:
                break
        if args.max and n >= args.max:
            break

    out = {"model": args.model, "frames": args.frames, "split": args.split, "n_frames": n,
           "latency_ms": {"p50": round(float(np.percentile(lat, 50)), 1), "p95": round(float(np.percentile(lat, 95)), 1)}}
    for name, rows in res.items():
        if not rows:
            continue
        out[name] = {"all": summarize(rows)}
        for tg in sorted({r["tag"] for r in rows}):
            sub = [r for r in rows if r["tag"] == tg]
            if len(sub) >= 10 and tg:
                out[name][tg] = summarize(sub)
    text = yaml.safe_dump(out, allow_unicode=True, sort_keys=False)
    print(text)
    if args.out:
        p = ROOT / args.out
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
