#!/bin/bash
D=/var/lib/jenkins/fleet/jobs/mi300c-20261210-114246-val3-autoware-universe-gfx942-prompt/w/s2nodes/b_cp_pp
# first start compiles the fp16 programs; exp.sh waits up to 120 s for readiness, so pre-build with build_only
source $D/scripts/dbg.sh
SH=$(ros2 pkg prefix autoware_lidar_centerpoint)/share/autoware_lidar_centerpoint
ulimit -c 0
timeout 900 ros2 run autoware_lidar_centerpoint autoware_lidar_centerpoint_node --ros-args --params-file $D/models/cp_base/ml_package.param.yaml --params-file $SH/config/centerpoint_common.param.yaml --params-file $D/scripts/cp_override_fp16.param.yaml -p build_only:=true > $D/logs/cp_fp16_build.log 2>&1
OVR=$D/scripts/cp_override_fp16.param.yaml N=3 $D/scripts/exp.sh fp16_ser2 AMD_SERIALIZE_KERNEL=2
