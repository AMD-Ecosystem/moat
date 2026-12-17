#!/bin/bash
# usage: var.sh <tag> <precision> <comma list of ops kept in fp32>
ulimit -c 0
J=/var/lib/jenkins/fleet/jobs/mi300c-20261216-165237-fix4-autoware-universe-prompt
source $J/env/env.sh >/dev/null 2>&1
T=$1; P=$2; export FX_EXCLUDE=$3
E=$J/w/fx/eng-$T; O=$J/w/fx/out-$T; rm -rf $E $O; mkdir -p $E $O
t0=$(date +%s)
timeout 1500 $J/w/fx/build/probe $P $E $J/w/sp_models/simplify_pts_head_memory.onnx $J/w/fx/in $O 3 > $J/w/fx/log-$T.txt 2>&1; rc=$?
echo "$T rc=$rc $(( $(date +%s) - t0 )) s $(grep -E 'EXCLUDED|MEAN_US' $J/w/fx/log-$T.txt | tr '\n' ' ')"
$FLEET_VENV/bin/python -I $J/w/fx/cmp.py $O
