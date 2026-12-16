#!/bin/bash
S=/mnt/c/Users/내문서/AppData/Roaming/orca/chat-scratch/a18e7cc176fdd5deaae72d23d971f8b4
while pgrep -f run_variants.sh >/dev/null; do
  echo "$(date +%T) $(free -m | awk '/Mem/{print "used="$3" avail="$7}') py=$(pgrep -fc 'python') load=$(cut -d' ' -f1 /proc/loadavg)" >> $S/mem.log
  sleep 10
done
echo "$(date +%T) seq ended" >> $S/mem.log
