"""Synthetic board warp and holdout checks for physical camera calibration."""
import cv2
import numpy as np
from real.checker_calibration import find_grid_points,fit_grid,project


def main():
    H=np.array([[0.,.0012,-.006],[.0015,0.,-.48],[0.,0.,1.]])
    yy,xx=np.mgrid[:480,:640]
    world=project(H,np.column_stack([xx.ravel(),yy.ravel()])).reshape(480,640,2)
    parity=(np.floor((world[:,:,0]-.39)/.06)+np.floor(world[:,:,1]/.06)).astype(int)%2
    gray=np.where(parity==0,215,35).astype(np.uint8)
    image=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    image[60:240,270:370]=90  # occluded intersections must be rejected
    prior=H.copy();prior[0,2]+=.013;prior[1,2]+=.003
    anchor=project(np.linalg.inv(H),[[.39,0.]])[0]
    points=find_grid_points(image,prior,anchor,[.39,0.])
    fit,metrics=fit_grid(points,anchor,[.39,0.])
    assert metrics["pass"], metrics
    assert metrics["held_out_points"] < metrics["n_points"]
    assert metrics["holdout_rms_mm"] < 1.
    assert np.linalg.norm(project(fit,[anchor])[0]-[.39,0.]) < .001
    try:
        fit_grid(points[:4],anchor,[.39,0.])
        raise AssertionError("insufficient points accepted")
    except ValueError:
        pass
    print("PASS synthetic checker localization, occlusion rejection and held-out projection",metrics)


if __name__ == "__main__":
    main()
