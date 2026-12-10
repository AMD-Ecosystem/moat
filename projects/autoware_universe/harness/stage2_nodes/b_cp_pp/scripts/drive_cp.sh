#!/bin/bash
# usage: drive_cp.sh <override.yaml> <tag> <n_outputs> [AMD_LOG_LEVEL]
# Starts the centerpoint node, waits for "ready", publishes cloud.npy, captures outputs, stops node.
J=/var/lib/jenkins/fleet/jobs/mi300c-20261210-114246-val3-autoware-universe-gfx942-prompt
A=/tmp/awv3xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
D=$J/w/s2nodes/b_cp_pp
source $A/env/env.sh >/dev/null 2>&1; source $J/w/ws_h/install/setup.bash
export ROS_DOMAIN_ID=82 ROS_LOG_DIR=$D/logs/ros
LOG=$D/logs/cp_$2.log
if [ -n "$4" ]; then
  (AMD_LOG_LEVEL=$4 $D/scripts/run_cp_node.sh $1 /dev/stdout | grep --line-buffered -oE 'ShaderName : [A-Za-z0-9_]+|\[(INFO|WARN|ERROR)\][^\n]{0,200}|\[[IEW]\] \[TRT\][^\n]{0,200}' > $LOG) &
else
  $D/scripts/run_cp_node.sh $1 $LOG &
fi
for i in $(seq 1 600); do grep -q 'CudaBlackboardSubscriber' $LOG 2>/dev/null && break; sleep 1; done
timeout 200 /usr/bin/python3 $D/scripts/pub_cp.py ${CLOUD:-$D/data/cloud.npy} /b82/pointcloud /b82/objects $D/data/cp_$2_gpu.json $3 ${FRAME:-base_link} ${PERIOD:-1.0}
pkill -INT -f "lidar_centerpoint_node.*$(basename $1)"; sleep 3; pkill -KILL -f "lidar_centerpoint_node.*$(basename $1)"
wait
