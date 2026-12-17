#!/bin/bash
J=/var/lib/jenkins/fleet/jobs/mi300c-20261216-165237-fix4-autoware-universe-prompt
source $J/env/env.sh >/dev/null 2>&1
B=$J/w/fx/build; rm -rf $B
cmake -S $J/w/fx/probe -B $B -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$AW_ENV/aw_ws/install;$ROCM_SDK;$MGX_PREFIX" -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF > $J/w/fx/cfg.log 2>&1 && cmake --build $B -j16 > $J/w/fx/build.log 2>&1; echo "rc=$?"
ldd $B/probe | grep -E 'tensorrt_common|migraphx_c|amdhip'
