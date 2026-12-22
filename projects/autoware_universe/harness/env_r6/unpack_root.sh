#!/bin/bash
# Unpack the downloaded debs into env/root, skipping the Ubuntu ROCm runtime
# (it would shadow the TheRock SDK's libamdhip64/libhsa-runtime64).
set -euo pipefail
J=/var/lib/jenkins/fleet/jobs/mi300b-20261221-175916-fix6-autoware-universe-prompt
ROOT=$J/env/root
mkdir -p $ROOT
n=0; s=0
for d in $J/env/apt/cache/archives/*.deb; do
  case $(basename $d) in
    libhsa-runtime64*|libamdhip64*|libhsakmt*|rocm-*|hipcc*|libamd-comgr*|librocm*) s=$((s+1)); echo "skip $(basename $d)"; continue;;
  esac
  dpkg-deb -x $d $ROOT
  n=$((n+1))
done
echo "unpacked $n skipped $s"
