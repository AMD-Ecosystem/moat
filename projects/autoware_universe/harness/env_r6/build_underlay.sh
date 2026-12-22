#!/bin/bash
# Underlay env/aw_ws: autoware_cuda (moat-fix-14 139e197), cuda_blackboard (2a121244) + negotiated,
# four autoware_core packages, managed_transform_buffer, tier4_autoware_msgs, autoware_cmake,
# tensorrt_cmake_module; Release, -DAUTOWARE_HIP=ON, gfx942, no tests.
set -eo pipefail
J=/var/lib/jenkins/fleet/jobs/mi300b-20261221-175916-fix6-autoware-universe-prompt
source $J/env/env.sh >/dev/null 2>&1
W=$J/env/aw_ws
cd $W
export MAKEFLAGS=-j9
colcon --log-base $W/log build --merge-install --base-paths $W/src --build-base $W/build --install-base $W/install \
  --parallel-workers 4 --event-handlers console_cohesion- console_direct- \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DAUTOWARE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx942 \
  "-DCMAKE_PREFIX_PATH=$ROCM_SDK;$MGX" -DPython3_EXECUTABLE=/usr/bin/python3 -DBUILD_TESTING=OFF \
  -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF
