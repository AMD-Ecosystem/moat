#!/bin/bash
# StreamPETR node at this head, build_only (engine setup is where it fails); own params + scratch model symlinks
ulimit -c 0; J=/var/lib/jenkins/fleet/jobs/mi300c-20261210-114246-val3-autoware-universe-gfx942-prompt; A=/tmp/awv3xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
source $A/env/env.sh >/dev/null 2>&1; source $J/w/ws_h/install/setup.bash; export HOME=$AW_HOME ROS_DOMAIN_ID=84
D=$J/w/s2nodes/d_calib_simpl_misc/sp
t0=$(date +%s)
timeout 1500 ros2 run autoware_camera_streampetr autoware_camera_streampetr_node --ros-args \
  --params-file $D/sp_params.yaml --params-file $J/w/ws_h/install/autoware_camera_streampetr/share/autoware_camera_streampetr/config/camera_streampetr.param.yaml \
  -p build_only:=true > $D/sp_node.log 2>&1; echo "rc=$? in $(( $(date +%s) - t0 )) s"
grep -nE 'Failed|terminate|what\(\)|error|Error|nvinfer|built|Shutting' $D/sp_node.log | head -30
