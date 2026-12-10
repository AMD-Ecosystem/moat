#!/bin/bash
# usage: run_pp_node.sh <override.yaml> <logfile>
J=/var/lib/jenkins/fleet/jobs/mi300c-20261210-114246-val3-autoware-universe-gfx942-prompt
A=/tmp/awv3xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
source $A/env/env.sh >/dev/null 2>&1; source $J/w/ws_h/install/setup.bash
export ROS_DOMAIN_ID=82 HOME=$AW_HOME ROS_LOG_DIR=$J/w/s2nodes/b_cp_pp/logs/ros
SH=$J/w/ws_h/install/autoware_image_projection_based_fusion/share/autoware_image_projection_based_fusion
M=$J/w/s2nodes/b_cp_pp/models/pp
ulimit -c 0
exec timeout ${TMO:-1200} ros2 run autoware_image_projection_based_fusion pointpainting_fusion_node --ros-args \
  -r __node:=pointpainting -r "~/input/pointcloud:=/b82/pp_pointcloud" -r "~/output/objects:=/b82/pp_objects" \
  --params-file $SH/config/pointpainting.param.yaml --params-file $M/pointpainting_ml_package.param.yaml \
  --params-file $SH/config/fusion_common.param.yaml --params-file $SH/config/pointpainting_common.param.yaml \
  --params-file $M/detection_class_remapper.param.yaml \
  --params-file $1 > $2 2>&1
