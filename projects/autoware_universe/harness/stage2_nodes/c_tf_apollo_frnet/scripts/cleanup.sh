#!/bin/bash
# kill my leftover node/capture processes (domain 83 runs from this directory only)
for pat in tf_pubcap.py ap_pubcap.py "ros2 launch autoware_lidar_transfusion" "ros2 launch autoware_lidar_apollo" ; do
  for p in $(ps -eo pid,args | grep -F "$pat" | grep -v grep | grep -F c_tf_apollo_frnet | awk '{print $1}'); do kill -INT $p 2>/dev/null; done
done
sleep 6
for p in $(ps -eo pid,args | grep -E 'lib/autoware_lidar_(transfusion|apollo_instance_segmentation)/' | grep -F "/s83/" | grep -v grep | awk '{print $1}'); do kill -KILL $p 2>/dev/null; done
for p in $(ps -eo pid,args | grep -E 'tf_pubcap.py|ap_pubcap.py|tf_run|ap_run' | grep -F c_tf_apollo_frnet | grep -v grep | awk '{print $1}'); do kill -KILL $p 2>/dev/null; done
ps -eo pid,args | grep -E 'transfusion|apollo|pubcap' | grep -v grep | cut -c1-100
