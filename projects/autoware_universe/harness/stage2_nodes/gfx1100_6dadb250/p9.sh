#!/bin/bash
# usage: p9.sh <tag> <domain> [overlay ws]: container probe 9 (centerpoint first, then the preprocessor)
J=/var/lib/jenkins/fleet/jobs/rx7900-20261216-230514-val4-autoware-universe-gfx1100-prompt
source $J/env/env.sh >/dev/null 2>&1; source $J/w/ws_h/install/setup.bash
[ -n "$3" ] && source $3/install/setup.bash
export ROS_DOMAIN_ID=$2 HOME=$J/env AMD_LOG_LEVEL=1
ulimit -c 0
cd $J/env/probes/stage1
echo "preprocessor prefix: $(ros2 pkg prefix autoware_cuda_pointcloud_preprocessor)"
timeout 900 /usr/bin/python3 -u p9_container_gpu_first.py --variant $1 --domain $2 --cp-dir $J/au/b_cp_pp \
  --cp-share $J/w/ws_h/install/autoware_lidar_centerpoint/share/autoware_lidar_centerpoint ${REF:+--ref $REF}
echo "handler errors: $(cat logs/p9_$1*.log 2>/dev/null | grep -c 'failed to set the handler')"
