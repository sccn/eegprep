#!/bin/sh
# Issue 1182: the branch source on the 12 recordings, saved and reloaded between steps, and kept in memory.
cd /mnt/v1/arno/parity_ica/fix1179/dbl
mkdir -p log
PY=/mnt/v1/arno/parity_ica/venv/bin/python
SRC=${SRC:-/mnt/v1/arno/parity_ica/fix1179/dbl/src_1182}
TAG=${TAG:-1182}
w() { c=$1; shift; for s in "$@"; do
    PYTHONPATH=$SRC taskset -c $c $PY -u chain_py.py $s py_${TAG}_reload > log/${TAG}-reload-$s.log 2>&1
    PYTHONPATH=$SRC taskset -c $c $PY -u chain_py.py $s py_${TAG}_memory --memory > log/${TAG}-memory-$s.log 2>&1
    echo "$(date +%FT%T) $s $(grep -c DONE log/${TAG}-reload-$s.log log/${TAG}-memory-$s.log | paste -sd' ')"
done; }
w 0,1,2,3 sub-001 sub-007 &
w 4,5,6,7 sub-002 sub-008 &
w 8,9,10,11 sub-003 sub-009 &
w 12,13,14,15 sub-004 sub-010 &
w 16,17,18,19 sub-005 sub-011 &
w 20,21,22,23 sub-006 sub-013 &
wait
echo "$(date +%FT%T) 1182 DONE"
