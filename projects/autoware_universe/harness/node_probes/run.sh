#!/bin/bash
# usage: run.sh <fc|s1> <probe_script.py> <ros_domain_id> [extra args]
# Sources the job environment and ONE install (fc = baseline fc79489, s1 = rework 47cbc73a0),
# then runs the probe script, which starts and kills its own nodes.
set -eo pipefail
J=${AW_JOB:?set AW_JOB to the directory holding env/ and w/}
V=$1; S=$2; D=$3; shift 3
case $V in fc|s1) ;; *) echo "variant must be fc or s1"; exit 2;; esac
source $J/env/env.sh
source $J/w/ws_$V/install/setup.bash
export ROS_DOMAIN_ID=$D
[ -n "$HIP_VISIBLE_DEVICES" ] || { echo "pin a GPU with HIP_VISIBLE_DEVICES"; exit 2; }
ulimit -c 0
cd "$(dirname "$(realpath "$0")")"
echo "variant=$V domain=$D prefix=$(ros2 pkg prefix autoware_cuda_pointcloud_preprocessor)"
exec timeout 900 python3 -u $S --variant $V --domain $D "$@"
