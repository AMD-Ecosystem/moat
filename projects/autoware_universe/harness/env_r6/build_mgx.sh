#!/bin/bash
# MIGraphX 2.19.0 (develop f0239c965) + rocMLIR against the TheRock ROCm 10.2 pip SDK, for gfx942.
# Recipe: autoware_cuda notes-archive "MIGraphX from source against the TheRock pip SDK".
set -euo pipefail
J=/var/lib/jenkins/fleet/jobs/mi300b-20261221-175916-fix6-autoware-universe-prompt
export PATH=$FLEET_VENV/bin:$PATH
R=$(rocm-sdk path --root)
P=$J/env/deps/mgx-prefix
S=$J/env/srcs/mgx
JOBS=${MAX_JOBS:-38}
mkdir -p $P $S
cd $S
fetch() { # url dir ref
  if [ ! -d $2 ]; then git init -q $2; git -C $2 remote add origin $1; fi
  git -C $2 fetch -q --depth 1 origin $3 && git -C $2 -c advice.detachedHead=false checkout -q FETCH_HEAD
}
fetch https://github.com/abseil/abseil-cpp abseil 20250512.0
fetch https://github.com/nlohmann/json json v3.8.0
fetch https://github.com/msgpack/msgpack-c msgpack cpp-3.3.0
fetch https://github.com/protocolbuffers/protobuf protobuf v30.0
fetch https://github.com/ROCm/rocm-cmake rocm-cmake 6a7c5b73b8882c74f8f7060e2633f230dabb7b63
fetch https://github.com/ROCm/rocmlirTriton rocmlir e0fd0dabcdf377ff32b331e1b116d7b7602867b4
fetch https://github.com/ROCm/AMDMIGraphX migraphx f0239c9655a43a65249be10c050489a5b6957a17

cm() { local src=$1; shift; cmake -S $src -B $src/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$P "$@"; cmake --build $src/build -j $JOBS; cmake --install $src/build; }
cm abseil -DABSL_ENABLE_INSTALL=ON -DABSL_PROPAGATE_CXX_STD=ON -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_CXX_STANDARD=17
cm json -DJSON_BuildTests=OFF
cm msgpack -DMSGPACK_BUILD_TESTS=OFF -DMSGPACK_BUILD_EXAMPLES=OFF -DMSGPACK_CXX17=ON
cm protobuf -DCMAKE_C_COMPILER=$R/llvm/bin/clang -DCMAKE_CXX_COMPILER=$R/llvm/bin/clang++ -Dprotobuf_BUILD_TESTS=OFF -Dprotobuf_BUILD_SHARED_LIBS=OFF -Dprotobuf_ABSL_PROVIDER=package -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_CXX_STANDARD=17 -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_PREFIX_PATH=$P
cmake -S rocm-cmake -B rocm-cmake/build -DCMAKE_INSTALL_PREFIX=$P && cmake --install rocm-cmake/build
cm rocmlir -DCMAKE_C_COMPILER=$R/llvm/bin/clang -DCMAKE_CXX_COMPILER=$R/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=$R -DBUILD_FAT_LIBROCKCOMPILER=On -DLLVM_INCLUDE_TESTS=Off -DMLIR_ENABLE_ROCM_RUNNER=Off -DMLIR_INCLUDE_TESTS=Off "-DLLVM_TARGETS_TO_BUILD=X86;AMDGPU" -DCMAKE_POLICY_VERSION_MINIMUM=3.5
ROCM_PATH=$R cm migraphx -DCMAKE_CXX_COMPILER=$R/llvm/bin/clang++ -DCMAKE_C_COMPILER=$R/llvm/bin/clang "-DCMAKE_PREFIX_PATH=$P;$R" -DGPU_TARGETS=gfx942 -DMIGRAPHX_ENABLE_MLIR=ON -DMIGRAPHX_USE_COMPOSABLEKERNEL=OFF -DMIGRAPHX_ENABLE_PYTHON=OFF -DMIGRAPHX_ENABLE_TENSORFLOW=OFF -DMIGRAPHX_USE_AMDMLSS=OFF -DBUILD_TESTING=OFF
grep -E 'MIGRAPHX_VERSION' $P/include/migraphx/version.h
echo BUILD_MGX_DONE
