#!/bin/bash
# AutowareFoundation Hugging Face models at the artifacts role's tags, linked as
# $HOME/autoware_data/ml_models/<name> (tests run with HOME=<job>/env).
set -euo pipefail
J=/var/lib/jenkins/fleet/jobs/mi300b-20261221-175916-fix6-autoware-universe-prompt
export PATH=$FLEET_VENV/bin:$PATH HF_HOME=$J/env/cache/hf
M=$J/env/models/hf
D=$J/env/autoware_data/ml_models
mkdir -p $M $D
while read repo tag; do
  hf download AutowareFoundation/$repo --revision $tag --local-dir $M/$repo > /dev/null
  ln -sfn $M/$repo $D/$repo
  echo "$repo $tag $(du -sh $M/$repo | cut -f1)"
done <<EOF
tensorrt_yolox v1.0
traffic_light_classifier v4.0
traffic_light_fine_detector v3.0
lidar_centerpoint v4.1
lidar_transfusion v2.1
lidar_frnet v2.0
calibration_status_classifier v2.0
camera_streampetr v1.0
simpl_prediction v0.1
lidar_apollo_instance_segmentation v1.0
diffusion_planner v5.0
image_projection_based_fusion v5.0
EOF
