#!/bin/bash
# usage: exp_pp.sh <tag> VAR=val ... : start pointpainting node with env, drive inputs, capture outputs
D=/var/lib/jenkins/fleet/jobs/mi300c-20261210-114246-val3-autoware-universe-gfx942-prompt/w/s2nodes/b_cp_pp
tag=$1; shift
(env "$@" TMO=200 $D/scripts/run_pp_node.sh ${OVR:-$D/scripts/pp_override.param.yaml} $D/logs/pp_$tag.log) >/dev/null 2>&1 &
for i in $(seq 1 300); do [ "$(grep -c 'Engine setup completed' $D/logs/pp_$tag.log 2>/dev/null)" -ge 2 ] && break; sleep 1; done
source $D/scripts/dbg.sh
cd $D/data && timeout 120 /usr/bin/python3 $D/scripts/pub_pp.py ${CLOUD:-$D/data/cloud.npy} $D/data/boxes.json $D/data/pp_$tag ${N:-2} 1.0 > $D/logs/pp_pub_$tag.log 2>&1; grep -E "^sent|^rois|Error|error" $D/logs/pp_pub_$tag.log | cut -c1-300 || true
pid=$(pgrep -f 'lib/autoware_image_projection_based_fusion/pointpainting_fusion_node'); [ -n "$pid" ] && kill -9 $pid
sleep 1
