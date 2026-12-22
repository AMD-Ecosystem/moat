#!/bin/bash
# StreamPETR runs at c8e5850f (spd_c2) and the ba3ca78f control (spd_c1); each a fresh node process.
cd /var/lib/jenkins/fleet/jobs/rx7900-20261221-204445-val5-autoware-universe-gfx1100-prompt/w/sp; export FLEET_VENV=/var/lib/jenkins/fleet/jobs/rx7900-20261221-204445-val5-autoware-universe-gfx1100-prompt/venv; ulimit -c 0
P32=/var/lib/jenkins/fleet/jobs/rx7900-20261221-204445-val5-autoware-universe-gfx1100-prompt/w/sp/sp_params_fp32_003.yaml
for r in "c2_fp32 spd_c2 0 $P32" "c2_fp32_ff spd_c2 1 $P32" "c2_fp16_1 spd_c2 0" "c2_fp16_2 spd_c2 0" "c2_fp16_3 spd_c2 0" "c2_fp16_ff_1 spd_c2 1" "c2_fp16_ff_2 spd_c2 1" "c2_fp16_ff_3 spd_c2 1" "c1_fp16_ff spd_c1 1" "c1_fp16 spd_c1 0"; do
  set -- $r; echo "=== $1 $(date +%T)"; bash diff_run.sh $1 /var/lib/jenkins/fleet/jobs/rx7900-20261221-204445-val5-autoware-universe-gfx1100-prompt/w/$2 $3 $4
done
echo ALLDONE
