#!/bin/bash
# usage: run_dump.sh <tag> <params.yaml> <frames> [overlay ws] [fill]
# The StreamPETR node from ws_h (plus an optional overlay, e.g. a dump variant) driven by
# drive_cap.py; with an overlay, SP_DUMP=<dumps>/<tag>. fill=1 preloads the 0xFF allocation shim.
ulimit -c 0
J=/var/lib/jenkins/fleet/jobs/rx7900-20261221-204445-val5-autoware-universe-gfx1100-prompt
TAG=$1; PAR=$2; FRAMES=$3; OV=$4; FILL=$5
source $J/env/env.sh >/dev/null 2>&1
source $J/env/aw_ws/install/setup.bash
source $J/w/ws_h/install/setup.bash
[ -n "$OV" ] && source $OV/install/setup.bash
export HOME=$J/env ROS_DOMAIN_ID=74 AMD_LOG_LEVEL=1
L=$J/w/sp/logs; mkdir -p $L
if [ -n "$OV" ]; then export SP_DUMP=$J/w/sp/dumps/$TAG; rm -rf $SP_DUMP; mkdir -p $SP_DUMP; fi
PRE=""; [ "$FILL" = 1 ] && PRE=$J/w/fill/libfill_ff.so
N=$(ros2 pkg prefix autoware_camera_streampetr)/lib/autoware_camera_streampetr/autoware_camera_streampetr_node
echo "node $N preload=${PRE:-none}"
ARGS="--ros-args -r __node:=stream_petr --params-file $PAR --params-file $(ros2 pkg prefix autoware_camera_streampetr)/share/autoware_camera_streampetr/config/camera_streampetr.param.yaml"
for i in 0 1 2 3 4; do ARGS="$ARGS -r ~/input/camera$i/camera_info:=/sensing/camera/camera$i/camera_info -r ~/input/camera$i/image:=/sensing/camera/camera$i/image_rect_color"; done
t0=$(date +%s)
LD_PRELOAD=$PRE timeout 4000 $N $ARGS -p build_only:=false > $L/$TAG.log 2>&1 &
NP=$!
for _ in $(seq 1800); do [ $(grep -c 'Engine setup completed' $L/$TAG.log 2>/dev/null) -ge 3 ] && break; kill -0 $NP 2>/dev/null || break; sleep 2; done
sleep 3
timeout 300 /usr/bin/python3 $J/w/sp/drive_cap.py $FRAMES 0.5 $L/$TAG.pub.json > $L/$TAG.drive.log 2>&1; echo "drive rc=$?"
kill -INT $NP; wait $NP; echo "node rc=$? in $(( $(date +%s) - t0 )) s"
tail -1 $L/$TAG.drive.log
echo "handler failures: $(grep -c 'failed to set the handler' $L/$TAG.log)"
grep -E 'FILL_FF' $L/$TAG.log | head -20
grep -nE 'Failed|terminate|what\(\)|rror|Could not get' $L/$TAG.log | head -5
