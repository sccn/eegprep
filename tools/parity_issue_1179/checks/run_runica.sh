#!/bin/sh
# runica instead of Picard, memory against reloaded, 12 recordings, 2 cores each (Arno, December 17, 2026).
cd /mnt/v1/arno/parity_ica/fix1179/runica17
PY=/mnt/v1/arno/parity_ica/venv/bin/python
export PYTHONPATH=/mnt/v1/arno/parity_ica/fix1179/develop/src
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
c=4
for s in sub-008 sub-013 sub-001 sub-002 sub-003 sub-004 sub-005 sub-006 sub-007 sub-009 sub-010 sub-011; do
    taskset -c $c,$((c+1)) $PY -u savechain_runica.py $s > log/$s.log 2>&1 &
    c=$((c+2))
done
wait
echo "$(date +%FT%T) ALL DONE" > log/DONE
