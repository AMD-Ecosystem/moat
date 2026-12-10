#!/bin/bash
# CUDA-side logic check: run each package's real HIP-detection block with CUDA_FOUND/TENSORRT_FOUND TRUE
# (as find_package(CUDA)/find_package(TENSORRT) leave them on a CUDA host), with and without a stray -DUSE_HIP=ON.
# $1 = fork checkout, $2 = git rev (base or fixed), $3 = scratch dir, $4 = cuda (default) or nocuda
# (nocuda: CUDA_FOUND/TENSORRT_FOUND FALSE and find_package(hip) disabled, so neither CUDA nor HIP is found)
SRC=$1; REV=$2; S=$3; MODE=${4:-cuda}
if [ $MODE = cuda ]; then V=TRUE; X=; else V=FALSE; X=-DCMAKE_DISABLE_FIND_PACKAGE_hip=ON; fi
for f in perception/autoware_tensorrt_classifier perception/autoware_ground_segmentation_cuda perception/autoware_probabilistic_occupancy_grid_map sensing/autoware_cuda_pointcloud_preprocessor; do
  p=$(basename $f); d=$S/$MODE/$REV/$p; mkdir -p $d
  git -C $SRC show $REV:$f/CMakeLists.txt > $d/orig.cmake
  { echo 'cmake_minimum_required(VERSION 3.14)'; echo 'project(sim NONE)'
    echo "set(CUDA_FOUND $V)"; echo "set(TENSORRT_FOUND $V)"
    awk '/^set\(USE_HIP FALSE\)$/ && !s {s=1} /^if\(NOT CUDA_FOUND\)$/ && !s {s=1} s {print} s && /^endif\(\)$/ {exit}' $d/orig.cmake
    echo 'if(USE_HIP)'; echo '  message(STATUS "if(USE_HIP) -> HIP branch")'; echo 'else()'; echo '  message(STATUS "if(USE_HIP) -> upstream (non-HIP) branch")'; echo 'endif()'
  } > $d/CMakeLists.txt
  for opt in "" "-DUSE_HIP=ON"; do
    rm -rf $d/b; out=$(cmake -S $d -B $d/b $X $opt 2>&1 | grep -E 'if\(USE_HIP\)|Error'); out=${out:-(block returned: package not built)}
    printf '%-7s %-10s %-42s %-14s %s\n' "$MODE" "$REV" "$p" "${opt:-(none)}" "$out"
  done
done
