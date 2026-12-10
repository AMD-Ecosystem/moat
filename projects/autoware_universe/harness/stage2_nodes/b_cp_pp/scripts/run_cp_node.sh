#!/bin/bash
# usage: run_cp_node.sh <override.yaml> <logfile> [extra env assignments via env]
J=/var/lib/jenkins/fleet/jobs/mi300c-20261210-114246-val3-autoware-universe-gfx942-prompt
A=/tmp/awv3xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
source $A/env/env.sh >/dev/null 2>&1; source $J/w/ws_h/install/setup.bash
export ROS_DOMAIN_ID=82 HOME=$AW_HOME ROS_LOG_DIR=$J/w/s2nodes/b_cp_pp/logs/ros
SH=$J/w/ws_h/install/autoware_lidar_centerpoint/share/autoware_lidar_centerpoint
ulimit -c 0
exec timeout ${TMO:-1200} ros2 run autoware_lidar_centerpoint autoware_lidar_centerpoint_node --ros-args \
  -r __node:=lidar_centerpoint -r "~/input/pointcloud:=/b82/pointcloud" -r "~/output/objects:=/b82/objects" \
  --params-file $J/w/s2nodes/b_cp_pp/models/cp_base/ml_package.param.yaml \
  --params-file $SH/config/centerpoint_common.param.yaml \
  --params-file $1 -p build_only:=false -p logger_name:=lidar_centerpoint > $2 2>&1
