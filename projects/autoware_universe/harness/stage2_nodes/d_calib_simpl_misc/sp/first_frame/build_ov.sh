#!/bin/bash
# usage: build_ov.sh <overlay ws with src/autoware_camera_streampetr>: Release HIP build over ws_h
set -eo pipefail
J=/var/lib/jenkins/fleet/jobs/mi300b-20261221-175916-fix6-autoware-universe-prompt
W=$1
source $J/env/env.sh >/dev/null 2>&1; source $J/env/aw_ws/install/setup.bash; source $J/w/ws_h/install/setup.bash
cd $W; export MAKEFLAGS=-j16
colcon --log-base $W/log build --merge-install --base-paths $W/src --build-base $W/build --install-base $W/install \
  --event-handlers console_cohesion- console_direct- --packages-select autoware_camera_streampetr \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DAUTOWARE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx942 \
  "-DCMAKE_PREFIX_PATH=$ROCM_SDK;$MGX" -DPython3_EXECUTABLE=/usr/bin/python3 -DBUILD_TESTING=OFF -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF
