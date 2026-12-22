#!/bin/bash
# usage: build_ov.sh <overlay ws with src/autoware_camera_streampetr>: Release HIP build over ws_h
set -eo pipefail
J=/var/lib/jenkins/fleet/jobs/rx7900-20261221-204445-val5-autoware-universe-gfx1100-prompt
W=$1
source $J/env/env.sh >/dev/null 2>&1; source $J/env/aw_ws/install/setup.bash; source $J/w/ws_h/install/setup.bash
cd $W; export MAKEFLAGS=-j8
colcon --log-base $W/log build --merge-install --base-paths $W/src --build-base $W/build --install-base $W/install \
  --event-handlers console_cohesion- console_direct- --packages-select autoware_camera_streampetr \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DAUTOWARE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  "-DCMAKE_PREFIX_PATH=$ROCM_SDK;$MGX" -DPython3_EXECUTABLE=/usr/bin/python3 -DBUILD_TESTING=OFF -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF
