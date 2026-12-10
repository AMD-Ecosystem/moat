#!/bin/bash
# diffusion_planner node once (build_only), own param copy: plugins_path -> nonexistent file (autoware_tensorrt_plugins is not built for HIP), base_model_directory -> scratch symlinks
ulimit -c 0; J=/var/lib/jenkins/fleet/jobs/mi300c-20261210-114246-val3-autoware-universe-gfx942-prompt
source /tmp/awv3xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx/env/env.sh >/dev/null 2>&1; source $J/w/ws_h/install/setup.bash; export HOME=$AW_HOME ROS_DOMAIN_ID=84
D=$J/w/s2nodes/d_calib_simpl_misc/dp
t0=$(date +%s)
timeout 1200 ros2 run autoware_diffusion_planner autoware_diffusion_planner_node --ros-args --params-file $D/dp_params.yaml --params-file /tmp/awv3xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx/env/root/opt/ros/jazzy/share/autoware_vehicle_info_utils/config/vehicle_info.param.yaml -p build_only:=true > $D/dp_node.log 2>&1; echo "rc=$? in $(( $(date +%s) - t0 )) s"
grep -nE 'Failed|terminate|what\(\)|rror|built|Shutting|plugin' $D/dp_node.log | grep -v Skipped | head -30 | cut -c1-600
