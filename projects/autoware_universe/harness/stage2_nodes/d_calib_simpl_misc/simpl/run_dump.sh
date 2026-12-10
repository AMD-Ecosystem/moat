#!/bin/bash
# usage: run.sh <fp32|fp16> [amdlog]
J=/var/lib/jenkins/fleet/jobs/mi300c-20261210-114246-val3-autoware-universe-gfx942-prompt
source /tmp/awv3xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx/env/env.sh >/dev/null 2>&1; source $J/w/ws_h/install/setup.bash
export ROS_DOMAIN_ID=84; export HOME=$AW_HOME; ulimit -c 0
D=$J/w/s2nodes/d_calib_simpl_misc/simpl
tag=$1${2:+_$2}
if [ "$2" = amdlog ]; then
  ( export AMD_LOG_LEVEL=3; timeout 1200 ros2 run autoware_simpl_prediction autoware_simpl_prediction_exe --ros-args --params-file $D/params_$1.yaml 2>&1 | grep -oE 'ShaderName : [^ ]+|hipLaunchKernel|\[(INFO|WARN|ERROR)\].*' | sed -E 's/\[[0-9.]+\]//' | sort | uniq -c | sort -rn | head -c 20000 > $D/node_$tag.amdlog.summary ) &
else
  ( LD_PRELOAD=$D/shim/libdumpshim.so DUMP_DIR=$D/dump timeout 1200 ros2 run autoware_simpl_prediction autoware_simpl_prediction_exe --ros-args --params-file $D/params_$1.yaml > $D/node_$tag.log 2>&1 ) &
fi
timeout 1200 /usr/bin/python3 $D/pub_capture.py $D $D/node_out_$tag.json 2>&1 | tail -20
pkill -f "autoware_simpl_prediction_exe --ros-args --params-file $D/params_$1.yaml"; sleep 2; wait
