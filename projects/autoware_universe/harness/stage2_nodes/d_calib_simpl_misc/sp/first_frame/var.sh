#!/bin/bash
# usage: var.sh <tag> <precision> <comma list of fp16_excluded_ops>
ulimit -c 0
J=/var/lib/jenkins/fleet/jobs/mi300b-20261221-175916-fix6-autoware-universe-prompt
source $J/env/env.sh >/dev/null 2>&1
T=$1; P=$2; export FX_EXCLUDE=$3
E=$J/w/fx/eng-$T; O=$J/w/fx/out-$T; rm -rf $E $O; mkdir -p $E $O
t0=$(date +%s)
timeout 1500 $J/w/fx/build/probe $P $E $J/w/sp_models/simplify_pts_head_memory.onnx $J/w/fx/in $O 3 > $J/w/fx/log-$T.txt 2>&1; rc=$?
echo "$T rc=$rc $(( $(date +%s) - t0 )) s $(grep -E 'EXCLUDED|MEAN_US' $J/w/fx/log-$T.txt | tr '\n' ' ')"
echo "   key: $(grep fp16-excluded $E/*.key 2>/dev/null)"
$FLEET_VENV/bin/python -I $J/w/fx/cmp.py $O
