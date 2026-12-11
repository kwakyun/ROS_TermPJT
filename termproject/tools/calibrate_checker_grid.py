"""Refit a checker-board camera transform with a user-confirmed fixed robot-frame goal."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import yaml
from real.checker_calibration import find_grid_points, fit_grid, project


def workspace_points(points):
    # Surround the task x=0.18..0.45, y=+-0.13; exclude distant distorted board edges.
    return [p for p in points if .15-1e-6 <= p["world"][0] <= .45+1e-6
            and abs(p["world"][1]) <= .12+1e-6]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True)
    ap.add_argument("--reference-image", required=True)
    ap.add_argument("--reference-pixel", type=float, nargs=2, required=True)
    ap.add_argument("--reference-world", type=float, nargs=2, default=[.390, 0.])
    ap.add_argument("--base-calibration", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--overlay")
    args = ap.parse_args()
    old = yaml.safe_load(Path(args.base_calibration).read_text(encoding="utf-8"))
    image = cv2.imread(args.image); ref_image = cv2.imread(args.reference_image)
    if image is None or ref_image is None:
        raise ValueError("Cannot read both source images")
    points = workspace_points(find_grid_points(image, old["H"], args.reference_pixel, args.reference_world))
    ref_points = workspace_points(find_grid_points(ref_image, old["H"], args.reference_pixel, args.reference_world))
    lookup = {(p["i"], p["j"]): p for p in ref_points}
    pairs = [(lookup[(p["i"],p["j"])]["px"],p["px"]) for p in points if (p["i"],p["j"]) in lookup
             and (p["i"],p["j"]) != (0,0)]
    if len(pairs) < 8:
        raise ValueError("Insufficient cross-image checker matches")
    a,b = np.asarray(pairs).transpose(1,0,2)
    registration, inliers = cv2.findHomography(a,b,cv2.RANSAC,.8)
    if registration is None or int(inliers.sum()) < 8:
        raise ValueError("Cannot register the user reference to current frame")
    registered = project(registration,[args.reference_pixel])[0]
    H,metrics = fit_grid(points,registered,args.reference_world)
    world=np.array([p["world"] for p in points]); px=np.array([p["px"] for p in points])
    metrics["old_grid_rms_mm"] = float(np.sqrt(np.mean(np.linalg.norm(project(old["H"],px)-world,axis=1)**2))*1000)
    metrics["registration_rms_px"] = float(np.sqrt(np.mean(np.linalg.norm(project(registration,a)-b,axis=1)**2)))
    if metrics["registration_rms_px"] > .8:
        metrics["pass"] = False
    data = dict(old, H=H.tolist(), points_px=px.tolist(), points_base=world.tolist(),
                rms_error_mm=metrics["rms_error_mm"], max_error_mm=metrics["max_error_mm"])
    nadir_px=project(np.linalg.inv(np.asarray(old["H"])),[old["camera_nadir_xy"]])[0]
    data["camera_nadir_xy"]=project(H,[nadir_px])[0].tolist()
    data["camera_source"]="grid frame refit; prior estimated nadir re-expressed, camera height preserved"
    data["grid_calibration"]={"reference_pixel":args.reference_pixel,"registered_reference_pixel":registered.tolist(),
        "reference_world_m":args.reference_world,"pitch_m":.06,"metrics":metrics,
        "source_sha256":hashlib.sha256(Path(args.image).read_bytes()).hexdigest(),
        "reference_image_sha256":hashlib.sha256(Path(args.reference_image).read_bytes()).hexdigest(),
        "assumptions":"Task checker axes and 60mm pitch; user reference is fixed in robot frame. FK and camera height not independently remeasured."}
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(yaml.safe_dump(data,sort_keys=False),encoding="utf-8")
    if args.overlay:
        view=image.copy(); inverse=np.linalg.inv(H)
        for p in points:
            cv2.circle(view,tuple(np.round(p["px"]).astype(int)),3,(0,255,0),1)
        for i in range(-5,3):
            ends=project(inverse,[[.39+i*.06,-.24],[.39+i*.06,.24]])
            cv2.line(view,tuple(ends[0].astype(int)),tuple(ends[1].astype(int)),(0,220,220),1)
        for j in range(-4,5):
            ends=project(inverse,[[.09,j*.06],[.51,j*.06]])
            cv2.line(view,tuple(ends[0].astype(int)),tuple(ends[1].astype(int)),(0,220,220),1)
        center=project(inverse,[args.reference_world])[0]
        cv2.drawMarker(view,tuple(np.round(center).astype(int)),(0,0,255),cv2.MARKER_CROSS,18,2)
        cv2.imwrite(args.overlay,view)
    print(json.dumps(metrics))
    if not metrics["pass"]:
        raise SystemExit("Calibration gate failed; candidate must not be activated")


if __name__ == "__main__":
    main()
