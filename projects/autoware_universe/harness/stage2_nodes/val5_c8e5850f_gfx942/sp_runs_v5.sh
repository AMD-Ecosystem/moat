#!/bin/bash
J=/var/lib/jenkins/fleet/jobs/mi300b-20261221-204441-val5-autoware-universe-gfx942-prompt
cd $J/w/sp
F32=$J/w/sp/sp_params_fp32_003.yaml
run() { echo "=== $1 $(date +%T)"; bash diff_run.sh "$@"; }
rm -f $J/w/sp_models/*.mxr*
run v5_fp32 $J/w/spd_c2 0 $F32
run v5_fp16_1 $J/w/spd_c2 0
run v5_fp16_2 $J/w/spd_c2 0
run v5_fp16_3 $J/w/spd_c2 0
run v5_fp16_4 $J/w/spd_c2 0
run v5_fp16_ff $J/w/spd_c2 1
echo "=== shipped $(date +%T)"; bash run_dump.sh v5_ship $J/w/sp/sp_params.yaml 20
ls $J/w/sp_models
echo ALLDONE
