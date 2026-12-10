#!/bin/bash
# usage: PREFIX=pad_frame tf_run_ring.sh <tag> <param.yaml> <frames>; AMD_LOG_LEVEL=3 log kept as a 4000-line ring
source /var/lib/jenkins/fleet/jobs/mi300c-20261210-114246-val3-autoware-universe-gfx942-prompt/w/s2nodes/c_tf_apollo_frnet/scripts/env.sh
export PYTHONUNBUFFERED=1 AMD_LOG_LEVEL=3
tag=$1; par=$2; frames=$3
L=$D/logs/tf_$tag
timeout 2400 ros2 launch autoware_lidar_transfusion lidar_transfusion.launch.xml log_level:=debug \
  data_path:=$D/models model_param_path:=$par ml_package_param_path:=${ML:-$D/models/lidar_transfusion/transfusion_ml_package.param.yaml} input/pointcloud:=/s83/points output/objects:=/s83/objects \
  2>&1 | tee >(awk -f $D/scripts/logfilter.awk | grep --line-buffered -v ShaderName | awk '{ print strftime("%H:%M:%S"), $0; fflush() }' > $L.node.txt) | /usr/bin/python3 $D/scripts/ring.py $L.ring.txt 4000 &
timeout ${CAPTIME:-2300} /usr/bin/python3 $D/scripts/tf_pubcap.py $D/tf_data $L.json $frames - ${PREFIX:-frame} > $L.cap.txt 2>&1
pkill -INT -f 'ros2 launch autoware_lidar_transfusion.*s83'; sleep 5
pkill -KILL -f 'autoware_lidar_transfusion_node.*s83'
sleep 2; cat $L.cap.txt
