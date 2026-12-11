"""Headless board-plane calibration from a confirmed grid anchor and 60 mm checker."""
from __future__ import annotations
import cv2
import numpy as np


def project(H, points):
    return cv2.perspectiveTransform(np.asarray(points, float).reshape(-1, 1, 2), np.asarray(H, float)).reshape(-1, 2)


def find_grid_points(image, prior_H, reference_px, reference_xy, pitch=.060):
    """The prior is only a cell-association seed; fit uses newly localized intersections."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ref = np.asarray(reference_xy, float)
    correction = np.eye(3)
    correction[:2, 2] = ref - project(prior_H, [reference_px])[0]
    inverse = np.linalg.inv(correction @ prior_H)
    points = []
    height, width = gray.shape
    for i in range(-5, 3):
        for j in range(-4, 5):
            world = ref + pitch*np.array([i, j])
            seed = project(inverse, [world])[0]
            if not (24 < seed[0] < width-24 and 24 < seed[1] < height-24):
                continue
            pt = cv2.cornerSubPix(gray, np.float32(seed).reshape(1, 1, 2),
                                 (7, 7), (-1, -1), (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_MAX_ITER, 40, .001))[0, 0]
            if np.linalg.norm(pt-seed) > 8:
                continue
            u, v = np.round(pt).astype(int)
            means = [gray[v+dy-2:v+dy+3, u+dx-2:u+dx+3].mean()
                     for dy, dx in [(-5,-5),(-5,5),(5,-5),(5,5)]]
            score = abs(means[0]+means[3]-means[1]-means[2])/2
            similarity = max(abs(means[0]-means[3]), abs(means[1]-means[2]))
            if score < 80 or similarity > 70:
                continue
            points.append({"i": i, "j": j, "px": pt.tolist(), "world": world.tolist(), "score": float(score)})
    return points


def fit_grid(points, reference_px, reference_xy):
    if len(points) < 16:
        raise ValueError("Need at least 16 visible checker intersections")
    px = np.array([p["px"] for p in points], float)
    world = np.array([p["world"] for p in points], float)
    if np.ptp(world[:, 0]) < .18 or np.ptp(world[:, 1]) < .24:
        raise ValueError("Insufficient spatial coverage")
    # Higher weight at the user-confirmed goal, while validation points remain excluded.
    ref_px = np.repeat(np.array([reference_px], float), 4, axis=0)
    ref_xy = np.repeat(np.array([reference_xy], float), 4, axis=0)

    def fit(mask):
        H, _ = cv2.findHomography(np.vstack([px[mask], ref_px]), np.vstack([world[mask], ref_xy]), 0)
        if H is None or not np.all(np.isfinite(H)):
            raise ValueError("Degenerate grid fit")
        return H

    held = np.array([(p["i"]+p["j"]) % 2 == 0 and (p["i"], p["j"]) != (0, 0) for p in points])
    if min(held.sum(), (~held).sum()) < 6:
        raise ValueError("Insufficient holdout coverage")
    train_H = fit(~held)
    validation = np.linalg.norm(project(train_H, px[held])-world[held], axis=1)*1000
    final_H = fit(np.ones(len(points), bool))
    errors = np.linalg.norm(project(final_H, px)-world, axis=1)*1000
    reference_error = float(np.linalg.norm(project(final_H, [reference_px])[0]-reference_xy)*1000)
    metrics = {"n_points": len(points), "held_out_points": int(held.sum()),
               "holdout_rms_mm": float(np.sqrt(np.mean(validation**2))),
               "holdout_max_mm": float(validation.max()),
               "rms_error_mm": float(np.sqrt(np.mean(errors**2))),
               "max_error_mm": float(errors.max()), "reference_error_mm": reference_error}
    metrics["pass"] = bool(metrics["holdout_rms_mm"] < 2 and metrics["holdout_max_mm"] < 4
                           and reference_error < 1.)
    return final_H, metrics
