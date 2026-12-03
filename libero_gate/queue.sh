#!/bin/bash
# Runs arms from ~/libero_runs/<Q>.txt one at a time (lines: NAME|client args), then exits when none
# are left. Q defaults to "queue"; e.g. `queue.sh queue_pi0`. Each arm splits the 10 libero_10 tasks
# over 5 sim workers sharing one policy server (names starting l90 split libero_90's 90 tasks).
# Lines may be appended while it runs. Done lines go to <Q>.done, start/end times to <Q>.log.
# (An earlier version looped forever waiting for lines, so a script waiting for it to exit hung.)
Q=${1:-queue}
cd ~/openpi && source examples/libero/.venv/bin/activate
export PYTHONPATH=$PWD/third_party/libero MUJOCO_GL=egl
R=~/libero_runs; done_f=$R/$Q.done; touch $done_f
while true; do
  line=$(grep -vxF -f $done_f $R/$Q.txt | grep -v '^#' | head -1)
  [ -z "$line" ] && break
  name=${line%%|*}; args=${line#*|}
  echo "$(date) start $name" >> $R/$Q.log
  splits="0,1 2,3 4,5 6,7 8,9"
  case "$name" in l90*) splits=$(python3 -c "print(' '.join(','.join(str(t) for t in range(i,90,5)) for i in range(5)))");; esac
  for ts in $splits; do
    python ~/research_vla/libero_gate/client.py --tasks $ts $args --out $R/$name.jsonl > $R/$name.$ts.log 2>&1 &
  done
  wait; echo "$line" >> $done_f; echo "$(date) end $name" >> $R/$Q.log
done
