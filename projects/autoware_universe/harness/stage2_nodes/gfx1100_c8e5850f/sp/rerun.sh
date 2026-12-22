#!/bin/bash
# second fp16 set at c8e5850f, each a fresh process, cached fp16 programs
cd /var/lib/jenkins/fleet/jobs/rx7900-20261221-204445-val5-autoware-universe-gfx1100-prompt/w/sp; export FLEET_VENV=/var/lib/jenkins/fleet/jobs/rx7900-20261221-204445-val5-autoware-universe-gfx1100-prompt/venv; ulimit -c 0
until grep -q ALLDONE /var/lib/jenkins/fleet/jobs/rx7900-20261221-204445-val5-autoware-universe-gfx1100-prompt/logs/sp_all.log; do sleep 10; done
for r in "c2_fp16_r1 spd_c2 0" "c2_fp16_r2 spd_c2 0" "c2_fp16_r3 spd_c2 0" "c2_fp16_rff1 spd_c2 1" "c2_fp16_rff2 spd_c2 1"; do
  set -- $r; echo "=== $1 $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"; bash diff_run.sh $1 /var/lib/jenkins/fleet/jobs/rx7900-20261221-204445-val5-autoware-universe-gfx1100-prompt/w/$2 $3
done
echo ALLDONE
