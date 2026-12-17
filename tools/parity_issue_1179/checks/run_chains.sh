#!/bin/sh
# Four chains (single or double session, with or without reload) for the 13 recordings, four cores each.
cd /mnt/v1/arno/parity_ica/fix1179/dbl
mkdir -p log
SUBS="sub-001 sub-002 sub-003 sub-004 sub-005 sub-006 sub-007 sub-008 sub-009 sub-010 sub-011 sub-012 sub-013"
worker() {  # $1 cores, $2 mode, $3 chain
    for s in $SUBS; do
        MODE=$2 CHAIN=$3 SUB=$s taskset -c $1 matlab -batch "run('/mnt/v1/arno/parity_ica/fix1179/dbl/matl_chain.m')" > log/$2-$3-$s.log 2>&1
        echo "$(date +%FT%T) $2 $3 $s $(grep -c 'DONE' log/$2-$3-$s.log)"
    done
}
worker 0,1,2,3 single reload &
worker 4,5,6,7 single memory &
worker 16,17,18,19 double reload &
worker 20,21,22,23 double memory &
wait
echo "$(date +%FT%T) ALL DONE"
