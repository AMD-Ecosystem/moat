#!/bin/bash
# usage: run.sh <prec fp32|fp16> <calibrated|miscalibrated> [amdlog]
J=/var/lib/jenkins/fleet/jobs/mi300c-20261210-114246-val3-autoware-universe-gfx942-prompt
A=/tmp/awv3xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
source $A/env/env.sh >/dev/null 2>&1; source $J/w/ws_h/install/setup.bash
export ROS_DOMAIN_ID=84; export HOME=$AW_HOME
D=$J/w/s2nodes/d_calib_simpl_misc/calib
DATA=$J/w/src_h/sensing/autoware_calibration_status_classifier/test/data/sample_102
ulimit -c 0
tag=$1_$2
if [ "$3" = amdlog ]; then
  ( export AMD_LOG_LEVEL=3; timeout 1200 ros2 run autoware_calibration_status_classifier calibration_status_classifier_node --ros-args --params-file $D/params_$1.yaml 2>&1 | grep -oE 'ShaderName : [^ ]+|hipModuleLaunchKernel|hipLaunchKernel|\[INFO\].*|\[ERROR\].*|\[WARN\].*' | sed -E 's/\[[0-9.]+\]//' | sort | uniq -c | sort -rn | head -c 20000 > $D/node_$tag.amdlog.summary ) &
else
  ( timeout 1200 ros2 run autoware_calibration_status_classifier calibration_status_classifier_node --ros-args --params-file $D/params_$1.yaml > $D/node_$tag.log 2>&1 ) &
fi
sleep 3
timeout 1200 /usr/bin/python3 $D/pub_capture.py $DATA $2 $D/result_$tag.json 1150 2>&1 | tail -20
pkill -f 'calibration_status_classifier_node.*params_'$1 ; sleep 2; wait
