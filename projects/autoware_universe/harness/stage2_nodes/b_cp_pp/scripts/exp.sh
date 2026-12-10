#!/bin/bash
# usage: exp.sh <tag> VAR=val ...  : start node with env, publish, report whether an output arrives
D=/var/lib/jenkins/fleet/jobs/mi300c-20261210-114246-val3-autoware-universe-gfx942-prompt/w/s2nodes/b_cp_pp
tag=$1; shift
(env "$@" TMO=150 $D/scripts/run_cp_node.sh ${OVR:-$D/scripts/cp_override.param.yaml} $D/logs/exp_$tag.log) >/dev/null 2>&1 &
for i in $(seq 1 120); do grep -q CudaBlackboardSubscriber $D/logs/exp_$tag.log 2>/dev/null && break; sleep 1; done
source $D/scripts/dbg.sh
timeout 40 /usr/bin/python3 $D/scripts/pub_cp.py ${CLOUD:-$D/data/cloud.npy} /b82/pointcloud /b82/objects $D/data/exp_$tag.json ${N:-2} base_link 1.0 2>&1 | grep -E '^sent' || echo "sent ? outputs 0 (timeout)"
ps -eo pid,args | grep -E 'lidar_centerpoint_node' | grep -v grep | awk '{print $1}' | xargs -r kill -9
sleep 1
