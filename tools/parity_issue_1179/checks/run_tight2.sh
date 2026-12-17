#!/bin/sh
# Second part of the Picard stopping rule experiment, spread over the cores left free (4 threads each, as before):
# sub-009 on both sides, and EEGPrep from the EEGLAB step 3 file (same input) for the three recordings.
cd /mnt/v1/arno/parity_ica/fix1179/dec17
PY=/mnt/v1/arno/parity_ica/venv/bin/python
export PYTHONPATH=/mnt/v1/arno/parity_ica/fix1179/develop/src
TOLS="0 1e-9 1e-10 1e-11 1e-12"; SAME="0 1e-10 1e-12"; MAXIT=1500
SUB=sub-009 TOLS="$TOLS" MAXIT=$MAXIT taskset -c 0,2,4,6 /usr/local/bin/matlab -batch "run('/mnt/v1/arno/parity_ica/fix1179/dec17/matl_tight.m')" > tight/log/matlab-sub-009.log 2>&1 &
( taskset -c 8,10,12,14 $PY -u py_tight.py sub-009 own $MAXIT $TOLS > tight/log/python_own-sub-009.log 2>&1
  taskset -c 8,10,12,14 $PY -u py_tight.py sub-009 matlab $MAXIT $SAME > tight/log/python_matlab-sub-009.log 2>&1 ) &
taskset -c 24,25,26,27 $PY -u py_tight.py sub-001 matlab $MAXIT $SAME > tight/log/python_matlab-sub-001.log 2>&1 &
( until grep -q "ALL DONE" run_side.log; do sleep 10; done
  taskset -c 28,29,30,31 $PY -u py_tight.py sub-003 matlab $MAXIT $SAME > tight/log/python_matlab-sub-003.log 2>&1 ) &
wait
echo "$(date +%FT%T) PART 2 DONE"
