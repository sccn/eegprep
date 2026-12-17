#!/bin/sh
# Checks of the three sub-012 investigations: the burst rejection line on the 13 recordings, and the cut recording.
cd /mnt/v1/arno/parity_ica/fix1179/dbl
mkdir -p log
PY=/mnt/v1/arno/parity_ica/venv/bin/python
D=/mnt/v1/arno/parity_ica/fix1179/develop/src
P=/mnt/v1/arno/parity_ica/fix1179/dbl/src_preasr
$PY flat_check.py > log/flat_check.log 2>&1 &
w() { c=$1; shift; for s in "$@"; do PYTHONPATH=$P taskset -c $c $PY -u chain_py.py $s py_preasr --stop 3 > log/preasr-$s.log 2>&1; done; }
w 8,9,10,11 sub-001 sub-005 sub-009 sub-013 &
w 12,13,14,15 sub-002 sub-006 sub-010 sub-003 &
w 24,25,26,27 sub-004 sub-007 sub-011 sub-008 &
(
PYTHONPATH=$D taskset -c 28,29,30,31 $PY -u chain_py.py sub-012 py_trim --trim 24576 > log/trim-py.log 2>&1
PYTHONPATH=$P taskset -c 28,29,30,31 $PY -u chain_py.py sub-012 py_preasr --stop 3 > log/preasr-sub-012.log 2>&1
TRIM=24576 MODE=double CHAIN=reload SUB=sub-012 taskset -c 28,29,30,31 matlab -batch "run('/mnt/v1/arno/parity_ica/fix1179/dbl/matl_chain.m')" > log/trim-double.log 2>&1
TRIM=24576 MODE=single CHAIN=reload SUB=sub-012 taskset -c 28,29,30,31 matlab -batch "run('/mnt/v1/arno/parity_ica/fix1179/dbl/matl_chain.m')" > log/trim-single.log 2>&1
) &
wait
echo "$(date +%FT%T) SUB012 CHECKS DONE"
