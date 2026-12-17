#!/bin/sh
# Picard stopping rule experiment: sub-001 then sub-009 on the cores of their December 10 group (0 to 7), sub-003 on cores 16 to 23.
cd /mnt/v1/arno/parity_ica/fix1179/dec17
mkdir -p tight/log
PY=/mnt/v1/arno/parity_ica/venv/bin/python
export PYTHONPATH=/mnt/v1/arno/parity_ica/fix1179/develop/src
TOLS="0 1e-9 1e-10 1e-11 1e-12"; MAXIT=1500
chain() {  # $1 MATLAB cores, $2 Python cores, rest recordings
    mc=$1; pc=$2; shift 2
    for s in "$@"; do
        SUB=$s TOLS="$TOLS" MAXIT=$MAXIT taskset -c $mc /usr/local/bin/matlab -batch "run('/mnt/v1/arno/parity_ica/fix1179/dec17/matl_tight.m')" > tight/log/matlab-$s.log 2>&1 &
        ( taskset -c $pc $PY -u py_tight.py $s own $MAXIT $TOLS > tight/log/python_own-$s.log 2>&1
          taskset -c $pc $PY -u py_tight.py $s matlab $MAXIT $TOLS > tight/log/python_matlab-$s.log 2>&1 ) &
        wait
        echo "$(date +%FT%T) $s finished"
    done
}
chain 0,2,4,6 1,3,5,7 sub-001 sub-009 &
chain 16,18,20,22 17,19,21,23 sub-003 &
wait
echo "$(date +%FT%T) ALL DONE"
