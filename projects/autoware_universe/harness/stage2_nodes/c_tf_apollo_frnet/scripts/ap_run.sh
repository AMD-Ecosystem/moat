#!/bin/bash
# usage: ap_run.sh <tag> <precision> <frames> [amdlog]
source /var/lib/jenkins/fleet/jobs/mi300c-20261210-114246-val3-autoware-universe-gfx942-prompt/w/s2nodes/c_tf_apollo_frnet/scripts/env.sh
tag=$1; prec=$2; frames=$3; amd=${4:-0}
L=$D/logs/ap_$tag
if [ "$amd" != 0 ]; then export AMD_LOG_LEVEL=3; fi
timeout 2400 ros2 launch autoware_lidar_apollo_instance_segmentation lidar_apollo_instance_segmentation.launch.xml \
  model:=model_16 data_path:=$D/models precision:=$prec input/pointcloud:=/s83/ap_points output/objects:=/s83/ap_objects \
  2>&1 | awk -f $D/scripts/logfilter.awk > $L.node.txt &
timeout 2300 /usr/bin/python3 $D/scripts/ap_pubcap.py $D/tf_data $L.npz $frames > $L.cap.txt 2>&1
pkill -INT -f 'ros2 launch autoware_lidar_apollo_instance_segmentation.*s83'; sleep 5
pkill -KILL -f 'autoware_lidar_apollo_instance_segmentation_node.*s83'
sleep 1; cat $L.cap.txt
