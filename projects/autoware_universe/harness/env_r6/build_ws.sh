#!/bin/bash
# usage: build_ws.sh <source tree> <workspace> [packages-up-to list]
# Release -DAUTOWARE_HIP=ON gfx942 build of the fork's port packages and consumers over env/aw_ws.
set -eo pipefail
J=/var/lib/jenkins/fleet/jobs/mi300b-20261221-175916-fix6-autoware-universe-prompt
SRC=$1; W=$2
PKGS=${3:-"autoware_calibration_status_classifier autoware_camera_streampetr autoware_cuda_pointcloud_preprocessor autoware_diffusion_planner autoware_ground_segmentation_cuda autoware_image_projection_based_fusion autoware_lidar_apollo_instance_segmentation autoware_lidar_centerpoint autoware_lidar_frnet autoware_lidar_transfusion autoware_probabilistic_occupancy_grid_map autoware_shape_estimation autoware_simpl_prediction autoware_tensorrt_classifier autoware_tensorrt_yolox autoware_traffic_light_classifier autoware_traffic_light_fine_detector autoware_traffic_light_pipeline autoware_euclidean_cluster autoware_bytetrack"}
case "$W" in $J/w/*) ;; *) echo "workspace must be under $J/w"; exit 2;; esac
source $J/env/env.sh >/dev/null 2>&1
source $J/env/aw_ws/install/setup.bash
mkdir -p $W/src
ln -sfn $SRC $W/src/autoware_universe
cd $W
export MAKEFLAGS=-j9
colcon --log-base $W/log build --merge-install --base-paths $W/src --build-base $W/build --install-base $W/install \
  --parallel-workers 4 --event-handlers console_cohesion- console_direct- \
  --packages-up-to $PKGS \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DAUTOWARE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx942 \
  "-DCMAKE_PREFIX_PATH=$ROCM_SDK;$MGX" -DPython3_EXECUTABLE=/usr/bin/python3 -DBUILD_TESTING=ON \
  -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES=$J/env/deps/gtest-inc
