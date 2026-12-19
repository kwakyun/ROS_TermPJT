#!/bin/bash
B=/mnt/c/Users/내문서/orca/workspaces/ROS_TermPJT
S=/mnt/c/Users/내문서/AppData/Roaming/orca/chat-scratch/a18e7cc176fdd5deaae72d23d971f8b4
P=~/termproject/.venv/bin/python
setv() { # wt sed-expr
  cd $B/loop2-$1/termproject && sed -i "$2" real/config/real.yaml && PYTHONPATH=$PWD $P -m tools.make_r1_configs >/dev/null 2>&1
}
run() { echo "[$(date +%T)] start $2"; grep -n "by_joint\|unfreeze_dy_m:" $B/loop2-$1/termproject/real/config/real.yaml | grep -v '#'; bash $S/run_gate.sh $B/loop2-$1/termproject $2; echo "[$(date +%T)] done $2: $(tail -1 $S/loop2_$2.log)"; }
setv r2b 's/ref_trim_slew_by_joint: {shoulder_pan: 0.012}/ref_trim_slew_by_joint: {shoulder_pan: 0.008}/'
run r2b r2b_v2
setv r2b 's/ref_trim_engage_by_joint: {shoulder_pan: 0.010}/ref_trim_engage_by_joint: {shoulder_pan: 0.014}/; s/ref_trim_slew_by_joint: {shoulder_pan: 0.008}/ref_trim_slew_by_joint: {shoulder_pan: 0.012}/'
run r2b r2b_v3
setv r2a 's/freeze_vision_unfreeze_dy_m: 0.0030/freeze_vision_unfreeze_dy_m: 0.0040/'
run r2a r2a_v2
