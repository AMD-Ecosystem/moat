#!/bin/bash
# Stage 1 preprocessor gtests, 20 repetitions.
ulimit -c 0
J=/var/lib/jenkins/fleet/jobs/mi300b-20261221-175916-fix6-autoware-universe-prompt
W=${1:-$J/w/ws_h}
source $J/env/env.sh >/dev/null 2>&1; source $J/env/aw_ws/install/setup.bash; source $W/install/setup.bash
export ROS_DOMAIN_ID=72
cd $W/build/autoware_cuda_pointcloud_preprocessor
timeout 3600 ctest -R 'test_cuda' --repeat until-fail:20 --output-on-failure -V 2>&1 | grep -E 'PASSED|FAILED|tests passed|Gfx' | sort | uniq -c
