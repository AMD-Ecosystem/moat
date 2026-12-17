#!/bin/bash
# the three stage-2 tests killed by their ctest TIMEOUT while MIGraphX compiled, run directly (fresh programs)
J=/var/lib/jenkins/fleet/jobs/rx7900-20261216-230514-val4-autoware-universe-gfx1100-prompt
source $J/env/env.sh >/dev/null 2>&1; source $J/w/ws_h/install/setup.bash
export HOME=$J/env; ulimit -c 0
B=$J/w/ws_h/build
for t in autoware_calibration_status_classifier/test_model_inference autoware_traffic_light_classifier/test_cnn_classifier autoware_traffic_light_pipeline/test_traffic_light_recognition_node; do
  t0=$(date +%s); cd $B/$(dirname $t)
  timeout 3600 ./$(basename $t) > $J/logs/direct_$(basename $t).log 2>&1; rc=$?
  echo "$t rc=$rc $(( $(date +%s) - t0 )) s: $(grep -aE '^\[  (PASSED|FAILED)  \]' $J/logs/direct_$(basename $t).log | tr '\n' ' ') handler=$(grep -c 'failed to set the handler' $J/logs/direct_$(basename $t).log)"
done
