#!/bin/bash
B=/mnt/c/Users/내문서/orca/workspaces/ROS_TermPJT; P=~/termproject/.venv/bin/python
cd $B/loop2-r2b/termproject && sed -i 's/{shoulder_pan: 0.014}/{shoulder_pan: 0.010}/' real/config/real.yaml && PYTHONPATH=$PWD $P -m tools.make_r1_configs >/dev/null && grep -n "by_joint" real/config/real.yaml | grep -v '#'
cd $B/loop2-r2a/termproject && sed -i 's/unfreeze_dy_m: 0.0040/unfreeze_dy_m: 0.0030/' real/config/real.yaml && PYTHONPATH=$PWD $P -m tools.make_r1_configs >/dev/null && grep -n "unfreeze_dy_m:" real/config/real.yaml
