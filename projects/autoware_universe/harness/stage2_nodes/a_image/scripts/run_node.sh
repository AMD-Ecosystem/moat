#!/bin/bash
# usage: run_node.sh <tag> <seconds> <cmd...>  -- runs a node with AMD_LOG_LEVEL=3 in background,
# keeps non-AMD log lines in logs/<tag>.log and kernel-name counts in logs/<tag>.shaders
source /var/lib/jenkins/fleet/jobs/mi300c-20261210-114246-val3-autoware-universe-gfx942-prompt/w/s2nodes/a_image/scripts/env.sh
tag=$1; secs=$2; shift 2
ulimit -c 0
cd $D
AMD_LOG_LEVEL=${AMD_LOG_LEVEL:-3} timeout $secs "$@" 2>&1 | tee >(grep -oE 'ShaderName : [^ ]+' | sed -E 's/^(.{0,160}).*/\1/' | sort | uniq -c | sort -rn > logs/$tag.shaders) | grep -vE '^:[0-9]:' | head -c 2000000 > logs/$tag.log
