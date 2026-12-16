#!/bin/bash
B=/mnt/c/Users/내문서/orca/workspaces/ROS_TermPJT
S=/mnt/c/Users/내문서/AppData/Roaming/orca/chat-scratch/a18e7cc176fdd5deaae72d23d971f8b4
for c in r2b r2c r2a; do
  echo "[$(date +%T)] start $c"
  bash $S/run_gate.sh $B/loop2-$c/termproject $c
  echo "[$(date +%T)] done $c: $(tail -1 $S/loop2_$c.log)"
done
