# cupy-14.2: cupy-release-tools changes for the ROCm wheels

Where these changes live is open question 2 in plan.md. The plan's default is taken: a patch against cupy/cupy-release-tools tag `v14.2.0` (`61a014b`, branch `v14`), kept here and applied to a fresh clone at build time. Nothing new is created on GitHub.

## Apply

```bash
git clone -b v14.2.0 https://github.com/cupy/cupy-release-tools.git crt
cd crt
# write the patch below to ../crt-rocm-sdk.patch, then:
git apply ../crt-rocm-sdk.patch
```

## What it changes

Revised 2026-12-05 for the release ruling (no ROCm version in the CuPy source or in this config): the ROCm version comes from the ROCm the wheel is built with. `native_build.py` reads it from `$ROCM_SDK_ROOT/.info/version`; the Docker flow (`dist.py`) takes `ROCM_SDK_VERSION` (e.g. `10.2.0`), installs exactly that into the builder image (`rocm_sdk_version` build arg, no default) and derives everything from it. From `X.Y` the build derives: the package name (`cupy-rocm-{major}-{minor}` -> `cupy-rocm-10-2`), the local version label written into the copied tree's `cupy/_version.py` (`14.2.0` -> `14.2.0+rocm10.2.amd0`, `dist_utils.set_local_version`, so `cupy.__version__` and the METADATA agree; the `amd<rev>` part is the integer `_amd_revision` in the source's `cupy/_version.py`, read by `dist_utils.get_amd_revision_from_source_tree` from the same tree the version is read from, revised 2026-12-05 round 3), the `_wheel.json` `cuda` field (`rocm-10.2`) and the long description. A ROCm 10.3 build of the same commit therefore produces `cupy-rocm-10-3` `14.2.0+rocm10.3.amd0` with no source or config change, and a fix release (`_amd_revision = 1` on `release/14.2.0.amd1`) produces `14.2.0+rocm10.2.amd1`.

- `dist_config.py`: a `rocm-sdk` entry in `WHEEL_LINUX_CONFIGS` (`--cuda rocm-sdk`), name template `cupy-rocm-{major}-{minor}`. Changing the name (jeff's open choice between `cupy-rocm-<X>-<Y>` and `amd-cupy`) is this one line plus the docs paragraph. CuPy's duplicate-installation check matches any `cupy-rocm-<X>-<Y>` and lists `amd-cupy`. Base image `quay.io/pypa/manylinux_2_28_x86_64`, builder `Dockerfile.rocm-sdk`, `platform_tag` `manylinux_2_28` (a new optional config key), no preloads, no system packages. A `WHEEL_LONG_DESCRIPTION_ROCM_SDK` text says the wheel depends on the ROCm Python packages and carries the rocThrust, rocPRIM and hipCUB headers, and gives the validated install line (wheel file plus `rocm[device-gfx942]==X.Y.*`; no devel and no `rocm-sdk init`, revised 2026-12-07 for jeff's ruling on open question 3).
- `dist_utils.wheel_linux_platform_tag`: takes the manylinux tag (default `manylinux2014`, unchanged for every other config).
- `dist.py`: picks the long description and the manylinux tag from the config; for `Dockerfile.rocm-sdk` derives name, label and metadata from `ROCM_SDK_VERSION`, tags the image per ROCm version and passes the build arg. Untested here (no Docker on fleet hosts).
- `builder/build-wrapper`: when there is no `/opt/rocm`, uses `ROCM_SDK_ROOT` or `/opt/rocm-sdk` (realpath, so the CuPy build recognizes the packages' `_rocm_sdk_devel` root and adds the `rocm[libraries]` dependency, the `_rocm_sdk.json` record and the copied rocThrust, rocPRIM and hipCUB headers with their licenses), adds `--offload-compress` through `HIPCC_COMPILE_FLAGS_APPEND`, and defaults `CUPY_NUM_BUILD_JOBS` to the number of physical cores instead of 4 (an explicit value wins).
- `builder/Dockerfile.rocm-sdk` (new): upstream's builder image steps (pyenv Pythons, pinned build requirements), plus `rocm[libraries,devel]==${rocm_sdk_version}` (the build still needs devel: the headers the wheel carries are copied from it) from `https://stable.repo.amd.com/rocm/whl-next/` in its own venv `/opt/rocm-sdk-venv`, expanded with `rocm-sdk init` and linked as `/opt/rocm-sdk`.
- `native_build.py` (new): the same steps as `dist.py --target wheel-linux` without Docker (including the version stamping), for a host that already is the build environment (the manylinux_2_28 container, or a fleet job): fresh copy of the source per wheel, project renamed, `description.rst` and `_wheel.json` written, `build-wrapper <python> -m build --no-isolation --wheel` with `CUPY_INSTALL_NO_RPATH=1`, `CUPY_INSTALL_WHEEL_METADATA` and `CUPY_INSTALL_LONG_DESCRIPTION`, and the wheel renamed to the config's tag. It needs `HCC_AMDGPU_TARGET` and `ROCM_SDK_ROOT`, and a Python with the pinned build requirements plus `build`, `tomli` and `tomli_w`.

Usage (one wheel; repeat per Python, each from the same clean source clone):

```bash
export ROCM_SDK_ROOT=$(rocm-sdk path --root)      # devel root of the ROCm to build for
export HCC_AMDGPU_TARGET=gfx1010,gfx1011,gfx1012,gfx1030,gfx1031,gfx1032,gfx1033,gfx1034,gfx1035,gfx1036,gfx1100,gfx1101,gfx1102,gfx1103,gfx1200,gfx1201,gfx1150,gfx1151,gfx1152,gfx1153,gfx908,gfx90a,gfx942,gfx950,gfx1250
cd crt && <python3.1X> native_build.py --cuda rocm-sdk --python 3.1X --python-exe <python3.1X> --source <recursive clone of release/14.2.0.amd0> --output <dir>
```

With Docker: `ROCM_SDK_VERSION=10.2.0 HCC_AMDGPU_TARGET=<list> ./dist.py --action build --target wheel-linux --cuda rocm-sdk --python 3.1X --source <clone> --output <dir>`.

## Windows (not implemented yet; needed for the Windows wheels)

The tag's Windows flow is CUDA-only. A `rocm-sdk` Windows config needs:

- `WHEEL_WINDOWS_CONFIGS['rocm-sdk']` with `kind: 'rocm'` (widen the `Literal['cuda']` in `_WheelWindowsConfig`), name template `cupy-rocm-{major}-{minor}` and the same version stamping as `native_build.py`, empty `libs`/`preloads`, and no `cudart_lib`; replace `check_version` with a HIP runtime check (`hipRuntimeGetVersion` from `amdhip64_7.dll`, expecting 7.17.x for ROCm 10.2).
- `dist.py build_windows`: for `kind == 'rocm'`, skip `_check_windows_environment`'s cudart lookup, skip `setup_cuda_opt_lib.py` and the `%CUDA_PATH%` install, pass `CUPY_INSTALL_USE_HIP=1`, `ROCM_HOME` (the 10.2 devel root of the build venv) and `HCC_AMDGPU_TARGET` (the 22 Windows targets: the Linux list minus gfx942, gfx950 and gfx1250), set `HIPCC_COMPILE_FLAGS_APPEND=--offload-compress`, and use `WHEEL_LONG_DESCRIPTION_ROCM_SDK`. The rest (fresh tree copy, rename, description, `_wheel.json`, `python -m build --no-isolation --wheel`) is upstream's.
- Build from an x64 Native Tools prompt (clang-cl from the ROCm tree, as the dev line documents), one Python at a time.
- Check each wheel: no `amdhip64*.dll` or other ROCm DLL inside, METADATA as on Linux, tag `win_amd64`.

## The patch (against cupy-release-tools v14.2.0)

```diff
diff --git a/builder/Dockerfile.rocm-sdk b/builder/Dockerfile.rocm-sdk
new file mode 100644
index 0000000..80377bc
--- /dev/null
+++ b/builder/Dockerfile.rocm-sdk
@@ -0,0 +1,32 @@
+ARG base_image
+FROM ${base_image}
+
+RUN yum -y install gcc gcc-c++ make patch git curl && \
+    yum -y install bzip2-devel openssl-devel readline-devel libffi-devel && \
+    yum clean all
+
+# Install Python.
+ARG python_versions
+RUN git clone https://github.com/pyenv/pyenv.git /opt/pyenv
+ENV PYENV_ROOT=/opt/pyenv
+ENV PATH=${PYENV_ROOT}/shims:${PYENV_ROOT}/bin:${PATH}
+COPY requirements.cupy-build.txt /
+COPY setup_python.sh /
+RUN /setup_python.sh "${python_versions}"
+
+# Install ROCm from the ROCm Python packages (TheRock) into their own
+# environment; build-wrapper points ROCM_HOME at /opt/rocm-sdk.
+ARG rocm_sdk_version
+ARG rocm_sdk_index=https://stable.repo.amd.com/rocm/whl-next/
+RUN /opt/python/cp312-cp312/bin/python -m venv /opt/rocm-sdk-venv && \
+    /opt/rocm-sdk-venv/bin/python -m pip install --no-cache-dir \
+        --index-url "${rocm_sdk_index}" \
+        "rocm[libraries,devel]==${rocm_sdk_version}" && \
+    /opt/rocm-sdk-venv/bin/rocm-sdk init && \
+    ln -s "$(/opt/rocm-sdk-venv/bin/rocm-sdk path --root)" /opt/rocm-sdk
+
+# Add build agent.
+COPY build-wrapper /
+COPY agent.py /
+
+ENTRYPOINT ["/agent.py"]
diff --git a/builder/build-wrapper b/builder/build-wrapper
index 8affb0c..118c327 100755
--- a/builder/build-wrapper
+++ b/builder/build-wrapper
@@ -4,9 +4,15 @@
 if [ -d /opt/rocm ]; then
   export ROCM_HOME="/opt/rocm"
   export CUPY_INSTALL_USE_HIP=1
+elif [ -n "${ROCM_SDK_ROOT}" ] || [ -e /opt/rocm-sdk ]; then
+  # ROCm Python packages (TheRock), see Dockerfile.rocm-sdk and native_build.py
+  export ROCM_HOME="$(realpath "${ROCM_SDK_ROOT:-/opt/rocm-sdk}")"
+  export CUPY_INSTALL_USE_HIP=1
+  export HIPCC_COMPILE_FLAGS_APPEND="--offload-compress ${HIPCC_COMPILE_FLAGS_APPEND}"
 fi
 
-export CUPY_NUM_BUILD_JOBS=4
+# One job per physical core.
+export CUPY_NUM_BUILD_JOBS="${CUPY_NUM_BUILD_JOBS:-$(lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l)}"
 export CUPY_NUM_NVCC_THREADS=4
 
 export LDFLAGS="-Wl,--as-needed ${LDFLAGS}"
diff --git a/dist.py b/dist.py
index 855f600..add5933 100755
--- a/dist.py
+++ b/dist.py
@@ -27,13 +27,16 @@ from dist_config import (
     WHEEL_LINUX_CONFIGS,
     WHEEL_LONG_DESCRIPTION_CUDA,
     WHEEL_LONG_DESCRIPTION_ROCM,
+    WHEEL_LONG_DESCRIPTION_ROCM_SDK,
     WHEEL_PYTHON_VERSIONS,
     WHEEL_WINDOWS_CONFIGS,
 )
 from dist_utils import (
+    get_amd_revision_from_source_tree,
     get_system_cuda_version,
     get_version_from_source_tree,
     sdist_name,
+    set_local_version,
     wheel_linux_platform_tag,
     wheel_name,
 )
@@ -240,6 +243,7 @@ class Controller:
         system_packages: str,
         docker_ctx: str,
         push: bool,
+        build_args: list[str],
     ) -> None:
         """Create a docker image to build distributions."""
 
@@ -255,6 +259,7 @@ class Controller:
             '--build-arg', f'base_image={base_image}',
             '--build-arg', f'python_versions={python_versions}',
             '--build-arg', f'system_packages={system_packages}',
+            *[x for arg in build_args for x in ('--build-arg', arg)],
             docker_ctx,
             extra_env={'DOCKER_BUILDKIT': '1'},
         )
@@ -406,11 +411,30 @@ class Controller:
             package_name = WHEEL_LINUX_CONFIGS[cuda_version]['name']
             system_packages = \
                 WHEEL_LINUX_CONFIGS[cuda_version]['system_packages']
+            build_args: list[str] = []
+            local_version: str | None = None
+            if builder_dockerfile == 'Dockerfile.rocm-sdk':
+                # The ROCm Python packages installed into the builder image.
+                rocm_sdk_version = os.environ['ROCM_SDK_VERSION']
+                major, minor = rocm_sdk_version.split('.')[:2]
+                platform_version = f'{major}.{minor}'
+                package_name = package_name.format(major=major, minor=minor)
+                revision = get_amd_revision_from_source_tree(source)
+                local_version = f'rocm{platform_version}.amd{revision}'
+                version = f'{version}+{local_version}'
+                preloads_cuda_version = f'rocm-{platform_version}'
+                image_tag += f'-rocm{rocm_sdk_version}'
+                build_args = [f'rocm_sdk_version={rocm_sdk_version}']
 
             if kind == 'cuda':
                 long_description = WHEEL_LONG_DESCRIPTION_CUDA.format(
                     version=platform_version,
                     wheel_suffix=''.join(platform_version.split('.')))
+            elif (kind == 'rocm' and
+                    builder_dockerfile == 'Dockerfile.rocm-sdk'):
+                long_description = WHEEL_LONG_DESCRIPTION_ROCM_SDK.format(
+                    version=platform_version,
+                    wheel_suffix='_'.join(platform_version.split('.')))
             elif kind == 'rocm':
                 long_description = WHEEL_LONG_DESCRIPTION_ROCM.format(
                     version=platform_version)
@@ -418,12 +442,14 @@ class Controller:
                 raise AssertionError('Unreachable')
 
             # Rename wheels to manylinux.
+            manylinux_tag = WHEEL_LINUX_CONFIGS[cuda_version].get(
+                'platform_tag', 'manylinux2014')
             asset_name = wheel_name(
                 package_name, version, python_version,
                 wheel_linux_platform_tag(arch, False))
             asset_dest_name = wheel_name(
                 package_name, version, python_version,
-                wheel_linux_platform_tag(arch, True))
+                wheel_linux_platform_tag(arch, True, manylinux_tag))
         elif target == 'sdist':
             assert cuda_version is None
             log(f'Starting sdist build from {source} (version {version})')
@@ -434,6 +460,8 @@ class Controller:
             arch = None
             preloads = []
             preloads_cuda_version = None
+            build_args = []
+            local_version = None
             base_image = SDIST_CONFIG['image']
             builder_dockerfile = 'Dockerfile'
             package_name = 'cupy'
@@ -482,6 +510,9 @@ class Controller:
 
             # Rename project name
             rename_project(f'{workdir}/cupy/pyproject.toml', package_name)
+            if local_version is not None:
+                assert version == set_local_version(
+                    f'{workdir}/cupy', local_version)
 
             # Add long description file.
             with open(
@@ -530,7 +561,7 @@ class Controller:
             # Creates a Docker image to build distribution.
             self._create_builder_linux(
                 image_tag, base_image, builder_dockerfile, system_packages,
-                docker_ctx, push)
+                docker_ctx, push, build_args)
 
             if dry_run:
                 log('Dry run requested, exiting without actual build.')
diff --git a/dist_config.py b/dist_config.py
index 4ce57e8..e1f281d 100644
--- a/dist_config.py
+++ b/dist_config.py
@@ -40,6 +40,7 @@ class _WheelLinuxConfig(TypedDict):
     preloads: list[str]
     preloads_cuda_version: NotRequired[str]
     builder_dockerfile: NotRequired[str]
+    platform_tag: NotRequired[str]
     verify_image: str
     verify_systems: list[str]
     system_packages: str
@@ -169,6 +170,27 @@ WHEEL_LINUX_CONFIGS: dict[str, _WheelLinuxConfig] = {
         'verify_systems': ['default'],
         'system_packages': 'rocm-hip-sdk hip-runtime-amd roctracer-dev'
     },
+    # ROCm from the ROCm Python packages (TheRock): the wheel depends on
+    # `rocm[...]` instead of a system ROCm installation. The ROCm version is
+    # that of the packages the wheel is built with (ROCM_SDK_ROOT, or
+    # ROCM_SDK_VERSION for the builder image): it fills `{major}` and
+    # `{minor}` in the name and the local version label
+    # `+rocm<major>.<minor>.amd<revision>` (`_amd_revision` in the source's
+    # `cupy/_version.py`).
+    'rocm-sdk': {
+        'name': 'cupy-rocm-{major}-{minor}',
+        'kind': 'rocm',
+        'platform_version': '',
+        'image': 'quay.io/pypa/manylinux_2_28_x86_64',
+        'libs': [],
+        'includes': [],
+        'preloads': [],
+        'builder_dockerfile': 'Dockerfile.rocm-sdk',
+        'platform_tag': 'manylinux_2_28',
+        'verify_image': 'rocm/dev-ubuntu-24.04:7.0.2',
+        'verify_systems': ['default'],
+        'system_packages': '',
+    },
 }
 
 
@@ -248,6 +270,19 @@ If you have another version of CUDA, or want to build from source, refer to the
 '''  # NOQA
 
 
+# Long description of the wheel package for the ROCm Python packages.
+# `{version}` will be replaced by the ROCm version (e.g., `10.2`).
+WHEEL_LONG_DESCRIPTION_ROCM_SDK = _long_description_header + '''\
+This is a CuPy wheel (precompiled binary) package for AMD ROCm {version}.
+It depends on the ROCm {version} Python packages from AMD's package index instead of a system ROCm installation, and carries the rocThrust, rocPRIM and hipCUB headers that kernels are compiled with at run time.
+Install it together with the device libraries for your GPU (replace ``gfx942`` with the ISA name of your GPU)::
+
+   $ pip install cupy_rocm_{wheel_suffix}-*.whl "rocm[device-gfx942]=={version}.*" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
+
+If you have another version of ROCm, or want to build from source, refer to the `Installation Guide <https://docs.cupy.dev/en/latest/install.html>`_ for instructions.
+'''  # NOQA
+
+
 # Long description of the ROCm wheel package in reST syntax.
 # `{version}` will be replaced by the ROCm version (e.g., `4.0`).
 WHEEL_LONG_DESCRIPTION_ROCM = _long_description_header + '''\
diff --git a/dist_utils.py b/dist_utils.py
index 7457249..8c251fd 100644
--- a/dist_utils.py
+++ b/dist_utils.py
@@ -7,9 +7,11 @@ import os
 from dist_config import WHEEL_PYTHON_VERSIONS
 
 
-def wheel_linux_platform_tag(cpu: str, manylinux: bool) -> str:
+def wheel_linux_platform_tag(
+    cpu: str, manylinux: bool, manylinux_tag: str = 'manylinux2014'
+) -> str:
     assert cpu in {'aarch64', 'x86_64'}
-    tag = 'manylinux2014' if manylinux else 'linux'
+    tag = manylinux_tag if manylinux else 'linux'
     return f'{tag}_{cpu}'
 
 
@@ -40,6 +42,37 @@ def get_version_from_source_tree(source_tree: str) -> str:
     return exec_locals['__version__']
 
 
+def get_amd_revision_from_source_tree(source_tree: str) -> int:
+    """Returns the revision of the AMD release of the source tree."""
+    version_file_path = f'{source_tree}/cupy/_version.py'
+    exec_locals: dict[str, object] = {}
+    with open(version_file_path, encoding='UTF-8') as f:
+        exec(f.read(), None, exec_locals)  # noqa: S102
+    revision = exec_locals['_amd_revision']
+    assert isinstance(revision, int) and revision >= 0, revision
+    return revision
+
+
+def get_rocm_sdk_version(rocm_root: str) -> str:
+    """Returns the version of a ROCm root of the ROCm Python packages."""
+    with open(f'{rocm_root}/.info/version', encoding='UTF-8') as f:
+        return f.read().strip()
+
+
+def set_local_version(source_tree: str, label: str) -> str:
+    """Appends a local version label to the version in the source tree."""
+    version = get_version_from_source_tree(source_tree)
+    assert '+' not in version, version
+    version_file_path = f'{source_tree}/cupy/_version.py'
+    with open(version_file_path, encoding='UTF-8') as f:
+        text = f.read()
+    old = f"__version__ = '{version}'"
+    assert text.count(old) == 1, text
+    with open(version_file_path, 'w', encoding='UTF-8') as f:
+        f.write(text.replace(old, f"__version__ = '{version}+{label}'"))
+    return f'{version}+{label}'
+
+
 def get_system_cuda_version(cudart_name: str = 'cudart') -> int | None:
     filename = ctypes.util.find_library(cudart_name)
     if filename is None:
diff --git a/native_build.py b/native_build.py
new file mode 100644
index 0000000..a8b7ef6
--- /dev/null
+++ b/native_build.py
@@ -0,0 +1,132 @@
+#!/usr/bin/env python3
+
+"""Builds one Linux wheel like `dist.py --target wheel-linux`, without Docker.
+
+For a build host that already is the build environment (e.g., a
+manylinux_2_28 container): the given Python stands in for the builder image's
+pyenv Python, and ROCM_SDK_ROOT for its /opt/rocm-sdk. The steps are those of
+`dist.py`: a fresh copy of the source tree per wheel, the project renamed to
+the config's package name, the long description and wheel metadata files,
+`build-wrapper python -m build --no-isolation --wheel` with the same
+environment, and the wheel renamed to the config's manylinux tag. For the
+ROCm Python packages, the ROCm version of ROCM_SDK_ROOT goes into the package
+name and the local version label (`+rocm<major>.<minor>.amd<revision>`,
+with the revision from `_amd_revision` in the source's `cupy/_version.py`).
+
+The Python must already have the pinned build requirements
+(builder/requirements.cupy-build.txt) and `build` installed.
+"""
+
+from __future__ import annotations
+
+import argparse
+import json
+import os
+import shutil
+import tempfile
+
+from dist import (
+    generate_wheel_metadata,
+    log,
+    rename_project,
+    run_command,
+)
+from dist_config import (
+    WHEEL_LINUX_CONFIGS,
+    WHEEL_LONG_DESCRIPTION_ROCM,
+    WHEEL_LONG_DESCRIPTION_ROCM_SDK,
+)
+from dist_utils import (
+    get_amd_revision_from_source_tree,
+    get_rocm_sdk_version,
+    get_version_from_source_tree,
+    set_local_version,
+    wheel_linux_platform_tag,
+    wheel_name,
+)
+
+
+def main() -> None:
+    parser = argparse.ArgumentParser()
+    parser.add_argument('--cuda', required=True,
+                        choices=[k for k, v in WHEEL_LINUX_CONFIGS.items()
+                                 if v['kind'] == 'rocm'])
+    parser.add_argument('--python', required=True,
+                        help='Python version (e.g., 3.12)')
+    parser.add_argument('--python-exe', required=True,
+                        help='Python interpreter to build with')
+    parser.add_argument('--source', required=True)
+    parser.add_argument('--output', default='.')
+    args = parser.parse_args()
+
+    config = WHEEL_LINUX_CONFIGS[args.cuda]
+    if 'HCC_AMDGPU_TARGET' not in os.environ:
+        raise RuntimeError('HCC_AMDGPU_TARGET is not set')
+    if (config.get('builder_dockerfile') == 'Dockerfile.rocm-sdk' and
+            'ROCM_SDK_ROOT' not in os.environ):
+        raise RuntimeError('ROCM_SDK_ROOT is not set')
+    version = get_version_from_source_tree(args.source)
+    package_name = config['name']
+    platform_version = config['platform_version']
+    wheel_cuda = args.cuda
+    local_version = None
+    if config.get('builder_dockerfile') == 'Dockerfile.rocm-sdk':
+        major, minor = get_rocm_sdk_version(
+            os.environ['ROCM_SDK_ROOT']).split('.')[:2]
+        platform_version = f'{major}.{minor}'
+        package_name = package_name.format(major=major, minor=minor)
+        revision = get_amd_revision_from_source_tree(args.source)
+        local_version = f'rocm{platform_version}.amd{revision}'
+        version = f'{version}+{local_version}'
+        wheel_cuda = f'rocm-{platform_version}'
+        long_description = WHEEL_LONG_DESCRIPTION_ROCM_SDK.format(
+            version=platform_version,
+            wheel_suffix=f'{major}_{minor}')
+    else:
+        long_description = WHEEL_LONG_DESCRIPTION_ROCM.format(
+            version=platform_version)
+    asset_name = wheel_name(
+        package_name, version, args.python,
+        wheel_linux_platform_tag('x86_64', False))
+    asset_dest_name = wheel_name(
+        package_name, version, args.python,
+        wheel_linux_platform_tag(
+            'x86_64', True, config.get('platform_tag', 'manylinux2014')))
+
+    workdir = tempfile.mkdtemp(prefix='cupy-dist-')
+    try:
+        log(f'Using working directory: {workdir}')
+        shutil.copytree(args.source, f'{workdir}/cupy', symlinks=True)
+        rename_project(f'{workdir}/cupy/pyproject.toml', package_name)
+        if local_version is not None:
+            assert version == set_local_version(
+                f'{workdir}/cupy', local_version)
+        with open(f'{workdir}/description.rst', 'w', encoding='UTF-8') as f:
+            f.write(long_description)
+        wheel_metadata = generate_wheel_metadata([], wheel_cuda, workdir)
+        with open(f'{workdir}/_wheel.json', 'w', encoding='UTF-8') as f:
+            json.dump(wheel_metadata, f)
+
+        build_wrapper = os.path.join(
+            os.path.dirname(os.path.abspath(__file__)),
+            'builder', 'build-wrapper')
+        run_command(
+            build_wrapper, args.python_exe, '-m', 'build',
+            '--no-isolation', '--wheel',
+            extra_env={
+                'CUPY_INSTALL_LONG_DESCRIPTION': '../description.rst',
+                'CUPY_INSTALL_NO_RPATH': '1',
+                'CUPY_INSTALL_WHEEL_METADATA': '../_wheel.json',
+            },
+            cwd=f'{workdir}/cupy')
+
+        os.makedirs(args.output, exist_ok=True)
+        output_path = f'{args.output}/{asset_dest_name}'
+        log(f'Copying asset to {output_path}')
+        shutil.copy2(f'{workdir}/cupy/dist/{asset_name}', output_path)
+    finally:
+        shutil.rmtree(workdir)
+
+
+if __name__ == '__main__':
+    main()
```
