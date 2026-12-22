#!/bin/bash
# Stage 2 tests: the 14 stage-2 port packages and 3 consumers, `-R test_`, fresh programs.
ulimit -c 0
J=/var/lib/jenkins/fleet/jobs/mi300b-20261221-175916-fix6-autoware-universe-prompt
W=${1:-$J/w/ws_h}
source $J/env/env.sh >/dev/null 2>&1; source $J/env/aw_ws/install/setup.bash; source $W/install/setup.bash
export HOME=$AW_HOME ROS_DOMAIN_ID=71
P="autoware_calibration_status_classifier autoware_camera_streampetr autoware_diffusion_planner autoware_image_projection_based_fusion autoware_lidar_apollo_instance_segmentation autoware_lidar_centerpoint autoware_lidar_frnet autoware_lidar_transfusion autoware_shape_estimation autoware_simpl_prediction autoware_tensorrt_classifier autoware_tensorrt_yolox autoware_traffic_light_classifier autoware_traffic_light_fine_detector autoware_traffic_light_pipeline autoware_euclidean_cluster autoware_bytetrack"
cd $W
timeout 5400 colcon --log-base $W/log test --merge-install --base-paths $W/src --build-base $W/build --install-base $W/install \
  --event-handlers console_cohesion- console_direct- --packages-select $P --ctest-args -R test_ --timeout 1200
colcon test-result --test-result-base $W/build $(for p in $P; do echo; done) --all 2>/dev/null | tail -1
for p in $P; do echo "$p $(colcon test-result --test-result-base $W/build/$p 2>/dev/null | tail -1)"; done
grep -rl 'failed to set the handler' $W/log/latest_test 2>/dev/null | wc -l
