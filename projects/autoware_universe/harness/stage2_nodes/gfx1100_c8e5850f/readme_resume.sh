#!/bin/bash
# usage: readme_build.sh <ws>  -- empty workspace, each README's command in turn (prefix = ROCm SDK;MIGraphX, gfx1100)
set -eo pipefail
source "$(dirname "$0")/../env.sh"
source $J/env/aw_ws/install/setup.bash
WS=$1
cd $WS
export MAKEFLAGS=-j4
for p in autoware_probabilistic_occupancy_grid_map autoware_tensorrt_classifier autoware_tensorrt_yolox autoware_traffic_light_classifier autoware_traffic_light_fine_detector autoware_lidar_centerpoint autoware_image_projection_based_fusion autoware_lidar_transfusion autoware_lidar_frnet autoware_calibration_status_classifier autoware_camera_streampetr autoware_simpl_prediction autoware_shape_estimation autoware_lidar_apollo_instance_segmentation autoware_diffusion_planner autoware_traffic_light_pipeline autoware_euclidean_cluster autoware_bytetrack; do
  echo "=== README command: $p"; t0=$(date +%s)
  colcon build --packages-up-to $p --parallel-workers 2 --event-handlers console_cohesion+ \
    --cmake-args "-DCMAKE_PREFIX_PATH=$R;$MGX" -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
    -DPython3_EXECUTABLE=/usr/bin/python3 -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF
  echo "=== rc 0 $p $(( $(date +%s) - t0 )) s"
done
