#!/bin/sh
# Swap-in isolation and the memory against reloaded chain for the 12 recordings, on the cores the Picard experiment does not use.
cd /mnt/v1/arno/parity_ica/fix1179/dec17
mkdir -p log
PY=/mnt/v1/arno/parity_ica/venv/bin/python
export PYTHONPATH=/mnt/v1/arno/parity_ica/fix1179/develop/src
worker() {  # $1 cores, rest recordings
    c=$1; shift
    for s in "$@"; do
        taskset -c $c $PY -u swapin.py $s > log/swapin-$s.log 2>&1
        taskset -c $c $PY -u savechain2.py $s > log/savechain-$s.log 2>&1
        echo "$(date +%FT%T) $s $(tail -1 log/savechain-$s.log | cut -c1-80)"
    done
}
worker 8,10,12,14 sub-001 sub-005 sub-009 &
worker 9,11,13,15 sub-002 sub-006 sub-010 &
worker 24,25,26,27 sub-003 sub-007 sub-011 &
worker 28,29,30,31 sub-004 sub-008 sub-013 &
wait
echo "$(date +%FT%T) ALL DONE"
