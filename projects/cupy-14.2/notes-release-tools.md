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

## Windows (implemented 2026-12-14, windows-gfx1151 porter)

The tag's Windows flow is CUDA-only. The patch adds a `rocm-sdk` Windows config (`--target wheel-win --cuda rocm-sdk`), with the same version stamping as Linux; the Linux part of the patch is unchanged.

- `dist_config.py`: `_WheelWindowsConfig.kind` widened to `Literal['cuda', 'rocm']` and `cudart_lib` made `NotRequired` (CUDA only). `WHEEL_WINDOWS_CONFIGS['rocm-sdk']`: name `cupy-rocm-{major}-{minor}`, `kind: 'rocm'`, empty `libs` and `preloads`, no `cudart_lib`, and `check_version` accepting a HIP 7.x runtime (`70000000 <= x < 80000000`, the `amdhip64_7.dll` ABI, as the CUDA entries accept one cudart major). No ROCm version in the config.
- `dist_utils.py`: `get_rocm_hip_version(root)` reads `HIP_VERSION` from `<root>/include/hip/hip_version.h`; `get_system_hip_version(root)` loads `<root>/bin/amdhip64_7.dll` and calls `hipRuntimeGetVersion`.
- `dist.py`: `get_windows_rocm_sdk_root()` is `ROCM_SDK_ROOT` if set, else `<python> -m rocm_sdk path --root` of the building Python (realpath). `_check_windows_environment` for `kind == 'rocm'` skips the cudart lookup and instead requires the root's HIP runtime to pass `check_version` and to match the root's `HIP_VERSION` in major and minor (10.2: runtime and headers both 71726434, 7.17.26434). `build_windows` for `kind == 'rocm'`: the ROCm version from `<root>/.info/version` fills the name and the label (`cupy-rocm-10-2`, `14.2.0+rocm10.2.amd<_amd_revision>`, written into the copied tree's `cupy/_version.py` with `set_local_version`), `_wheel.json` is generated for `rocm-X.Y`, the long description is `WHEEL_LONG_DESCRIPTION_ROCM_SDK`, the CUDA optional-library extraction and the `setup_cuda_opt_lib.py` install into `%CUDA_PATH%` are skipped, and the builder agent gets `CUPY_INSTALL_USE_HIP=1`, `ROCM_HOME=<root>`, `HCC_AMDGPU_TARGET` (the environment's value, else `dist_amdgpu_targets` of `<root>/share/therock/dist_info.json`: the 22 Windows targets for 10.2, the Linux list minus gfx942, gfx950 and gfx1250) and `HIPCC_COMPILE_FLAGS_APPEND=--offload-compress <existing>`. The rest (fresh tree copy, rename, description, `python -m build --no-isolation --wheel` through `builder/agent.py`, copy of the `win_amd64` wheel) is upstream's.
- Checked: `ruff@0.14.9 check dist.py dist_config.py dist_utils.py native_build.py` clean; `mypy` (strict, the repository config) on the same files reports only the 4 `os.getuid`/`os.getgid` errors that the unpatched tag also reports on Windows.

Build environment (one Python at a time): a build venv per Python from the python.org CPython 3.10-3.14 installers, with `rocm[libraries,devel]==10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/` and `rocm-sdk init`, then `pip install -r builder/requirements.cupy-build.txt setuptools==84.2.1 build wheel tomli tomli_w` (Python 3.10's venv ships setuptools 65.5, which rejects CuPy's `project.license`; CuPy needs setuptools>=77). Then, from an x64 Native Tools prompt for VS 2022 with the venv activated and `CUDA_PATH`, `ROCM_HOME`, `ROCM_PATH` and `HIP_PATH` unset:

```bat
set CUPY_NUM_BUILD_JOBS=16
cd crt
python dist.py --action build --target wheel-win --cuda rocm-sdk --python 3.1X --source <recursive clone of release/14.2.0.amd0> --output <dir>
```

The clean-up of the temporary working directory fails on the read-only `.git` pack files the source copy carries (upstream's own TODO in `build_windows`, logged, not an error); delete `%TMP%\cupy-dist-*` after each wheel.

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
index 855f600..e6f6054 100755
--- a/dist.py
+++ b/dist.py
@@ -27,13 +27,19 @@ from dist_config import (
     WHEEL_LINUX_CONFIGS,
     WHEEL_LONG_DESCRIPTION_CUDA,
     WHEEL_LONG_DESCRIPTION_ROCM,
+    WHEEL_LONG_DESCRIPTION_ROCM_SDK,
     WHEEL_PYTHON_VERSIONS,
     WHEEL_WINDOWS_CONFIGS,
 )
 from dist_utils import (
+    get_amd_revision_from_source_tree,
+    get_rocm_hip_version,
+    get_rocm_sdk_version,
     get_system_cuda_version,
+    get_system_hip_version,
     get_version_from_source_tree,
     sdist_name,
+    set_local_version,
     wheel_linux_platform_tag,
     wheel_name,
 )
@@ -121,6 +127,19 @@ def install_cuda_opt_library(
     run_command(*command, '--action', 'install', cwd=workdir)
 
 
+def get_windows_rocm_sdk_root() -> str:
+    """Returns the ROCm root of the ROCm Python packages to build with.
+
+    ROCM_SDK_ROOT if set, otherwise the devel root of the ROCm Python packages
+    installed for the running Python (`rocm-sdk path --root`).
+    """
+    root = os.environ.get('ROCM_SDK_ROOT')
+    if root is None:
+        root = run_command_output(
+            sys.executable, '-m', 'rocm_sdk', 'path', '--root').strip()
+    return os.path.realpath(root)
+
+
 def rename_project(src: str, name: str) -> None:
     """Rename project.name in pyproject.toml."""
     assert src.endswith('pyproject.toml')
@@ -240,6 +259,7 @@ class Controller:
         system_packages: str,
         docker_ctx: str,
         push: bool,
+        build_args: list[str],
     ) -> None:
         """Create a docker image to build distributions."""
 
@@ -255,6 +275,7 @@ class Controller:
             '--build-arg', f'base_image={base_image}',
             '--build-arg', f'python_versions={python_versions}',
             '--build-arg', f'system_packages={system_packages}',
+            *[x for arg in build_args for x in ('--build-arg', arg)],
             docker_ctx,
             extra_env={'DOCKER_BUILDKIT': '1'},
         )
@@ -406,11 +427,30 @@ class Controller:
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
@@ -418,12 +458,14 @@ class Controller:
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
@@ -434,6 +476,8 @@ class Controller:
             arch = None
             preloads = []
             preloads_cuda_version = None
+            build_args = []
+            local_version = None
             base_image = SDIST_CONFIG['image']
             builder_dockerfile = 'Dockerfile'
             package_name = 'cupy'
@@ -482,6 +526,9 @@ class Controller:
 
             # Rename project name
             rename_project(f'{workdir}/cupy/pyproject.toml', package_name)
+            if local_version is not None:
+                assert version == set_local_version(
+                    f'{workdir}/cupy', local_version)
 
             # Add long description file.
             with open(
@@ -530,7 +577,7 @@ class Controller:
             # Creates a Docker image to build distribution.
             self._create_builder_linux(
                 image_tag, base_image, builder_dockerfile, system_packages,
-                docker_ctx, push)
+                docker_ctx, push, build_args)
 
             if dry_run:
                 log('Dry run requested, exiting without actual build.')
@@ -574,8 +621,23 @@ class Controller:
                 f'Cannot build a wheel for Python {python_version} '
                 f'using Python {current_python_version}')
 
-        # Check CUDA runtime version.
         config = WHEEL_WINDOWS_CONFIGS[cuda_version]
+        if config['kind'] == 'rocm':
+            # Check HIP runtime version.
+            rocm_root = get_windows_rocm_sdk_root()
+            hip_version = get_system_hip_version(rocm_root)
+            if hip_version is None:
+                raise RuntimeError(
+                    f'Cannot build wheel without HIP Runtime in {rocm_root}')
+            sdk_hip_version = get_rocm_hip_version(rocm_root)
+            if (not config['check_version'](hip_version) or
+                    hip_version // 100000 != sdk_hip_version // 100000):
+                raise RuntimeError(
+                    f'Cannot build wheel for HIP {sdk_hip_version} '
+                    f'using HIP Runtime {hip_version}')
+            return
+
+        # Check CUDA runtime version.
         cuda_check_version = config['check_version']
         current_cuda_version = get_system_cuda_version(config['cudart_lib'])
         if current_cuda_version is None:
@@ -614,13 +676,48 @@ class Controller:
             f'+ Python {python_version})')
 
         action = 'wheel'
+        kind = WHEEL_WINDOWS_CONFIGS[cuda_version]['kind']
         preloads = WHEEL_WINDOWS_CONFIGS[cuda_version]['preloads']
-        platform_version = WHEEL_LINUX_CONFIGS[cuda_version].get(
-            'platform_version', cuda_version)
         package_name = WHEEL_WINDOWS_CONFIGS[cuda_version]['name']
-        long_description = WHEEL_LONG_DESCRIPTION_CUDA.format(
-            version=platform_version,
-            wheel_suffix=''.join(platform_version.split('.')))
+        wheel_cuda = cuda_version
+        local_version: str | None = None
+        rocm_env: dict[str, str] = {}
+        if kind == 'rocm':
+            # The ROCm Python packages installed for the building Python.
+            rocm_root = get_windows_rocm_sdk_root()
+            major, minor = get_rocm_sdk_version(rocm_root).split('.')[:2]
+            platform_version = f'{major}.{minor}'
+            package_name = package_name.format(major=major, minor=minor)
+            revision = get_amd_revision_from_source_tree(source)
+            local_version = f'rocm{platform_version}.amd{revision}'
+            version = f'{version}+{local_version}'
+            wheel_cuda = f'rocm-{platform_version}'
+            long_description = WHEEL_LONG_DESCRIPTION_ROCM_SDK.format(
+                version=platform_version,
+                wheel_suffix=f'{major}_{minor}')
+            targets = os.environ.get('HCC_AMDGPU_TARGET')
+            if targets is None:
+                # All targets of the ROCm Python packages.
+                with open(f'{rocm_root}/share/therock/dist_info.json',
+                          encoding='UTF-8') as f:
+                    targets = json.load(f)['dist_amdgpu_targets'].replace(
+                        ';', ',')
+            log(f'ROCm root: {rocm_root}, targets: {targets}')
+            rocm_env = {
+                'CUPY_INSTALL_USE_HIP': '1',
+                'ROCM_HOME': rocm_root,
+                'HCC_AMDGPU_TARGET': targets,
+                'HIPCC_COMPILE_FLAGS_APPEND': ' '.join(
+                    ['--offload-compress',
+                     os.environ.get('HIPCC_COMPILE_FLAGS_APPEND', '')]
+                ).rstrip(),
+            }
+        else:
+            platform_version = WHEEL_LINUX_CONFIGS[cuda_version].get(
+                'platform_version', cuda_version)
+            long_description = WHEEL_LONG_DESCRIPTION_CUDA.format(
+                version=platform_version,
+                wheel_suffix=''.join(platform_version.split('.')))
         asset_name = wheel_name(
             package_name, version, python_version, 'win_amd64')
         asset_dest_name = asset_name
@@ -637,6 +734,8 @@ class Controller:
             '--env',
             'CUPY_INSTALL_WHEEL_METADATA=../_wheel.json',
         ]
+        for key, value in rocm_env.items():
+            agent_args += ['--env', f'{key}={value}']
         if python_version.endswith('t'):
             # Windows free-threaded extension builds need this macro passed
             # explicitly to the compiler.
@@ -658,6 +757,9 @@ class Controller:
 
             # Rename project name
             rename_project(f'{workdir}/cupy/pyproject.toml', package_name)
+            if local_version is not None:
+                assert version == set_local_version(
+                    f'{workdir}/cupy', local_version)
 
             # Add long description file.
             with open(
@@ -667,30 +769,32 @@ class Controller:
 
             # Extract optional CUDA libraries.
             optlib_workdir = f'{workdir}/cuda_lib'
-            log('Creating CUDA optional lib directory under '
-                f'working directory: {optlib_workdir}')
-            os.mkdir(optlib_workdir)
-            for p in preloads:
-                install_cuda_opt_library(
-                    p, cuda_version, 'x86_64', optlib_workdir,
-                    workdir=workdir)
+            if kind == 'cuda':
+                log('Creating CUDA optional lib directory under '
+                    f'working directory: {optlib_workdir}')
+                os.mkdir(optlib_workdir)
+                for p in preloads:
+                    install_cuda_opt_library(
+                        p, cuda_version, 'x86_64', optlib_workdir,
+                        workdir=workdir)
 
             # Create a wheel metadata file for preload.
             log('Creating wheel metadata')
             wheel_metadata = generate_wheel_metadata(
-                preloads, cuda_version, workdir)
+                preloads, wheel_cuda, workdir)
             log('Writing wheel metadata')
             with open(f'{workdir}/_wheel.json', 'w', encoding='UTF-8') as f:
                 json.dump(wheel_metadata, f)
 
             # Install optional CUDA libraries.
-            log('Installing CUDA optional libraries')
-            run_command(
-                sys.executable,
-                f'{os.getcwd()}/builder/setup_cuda_opt_lib.py',
-                '--src', optlib_workdir,
-                '--dst', os.environ['CUDA_PATH'],
-                cwd=workdir)
+            if kind == 'cuda':
+                log('Installing CUDA optional libraries')
+                run_command(
+                    sys.executable,
+                    f'{os.getcwd()}/builder/setup_cuda_opt_lib.py',
+                    '--src', optlib_workdir,
+                    '--dst', os.environ['CUDA_PATH'],
+                    cwd=workdir)
 
             # Build.
             log('Starting build')
diff --git a/dist_config.py b/dist_config.py
index 4ce57e8..4f8b3dc 100644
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
@@ -169,24 +170,47 @@ WHEEL_LINUX_CONFIGS: dict[str, _WheelLinuxConfig] = {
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
 
 
 class _WheelWindowsConfig(TypedDict):
     name: str
-    kind: Literal['cuda']
+    kind: Literal['cuda', 'rocm']
     libs: list[str]
     preloads: list[str]
-    cudart_lib: str
+    cudart_lib: NotRequired[str]
     check_version: Callable[[int], bool]
 
 
 # Key-value of CUDA version and its corresponding build settings for Windows.
 # Keys of the build settings are as follows:
 # - `name`: a package name
+# - `kind`: type of the package (`cuda` or `rocm`)
 # - `libs`: a list of DLLs to be bundled in wheel
-# - `cudart_lib`: name of CUDA Runtime DLL
-# - `check_version`: a function to check if the CUDA version is correct.
+# - `cudart_lib`: name of CUDA Runtime DLL (`cuda` only)
+# - `check_version`: a function to check if the CUDA version (or, for `rocm`,
+#                    the HIP runtime version) is correct.
 WHEEL_WINDOWS_CONFIGS: dict[str, _WheelWindowsConfig] = {
     '12.x': {
         # CUDA Enhanced Compatibility wheel (for CUDA 12.x)
@@ -205,7 +229,20 @@ WHEEL_WINDOWS_CONFIGS: dict[str, _WheelWindowsConfig] = {
         'preloads': ['cutensor'],
         'cudart_lib': 'cudart64_13',  # binary compatible between CUDA 13.x
         'check_version': lambda x: 13020 <= x < 13030,  # CUDA 13.2
-    }
+    },
+    # ROCm from the ROCm Python packages (TheRock), as `rocm-sdk` for Linux:
+    # name and local version label from the ROCm version of the packages the
+    # wheel is built with (ROCM_SDK_ROOT, or `rocm-sdk path --root` of the
+    # building Python).
+    'rocm-sdk': {
+        'name': 'cupy-rocm-{major}-{minor}',
+        'kind': 'rocm',
+        'libs': [],
+        'preloads': [],
+        # HIP 7.x runtime (amdhip64_7.dll); the build also checks that the
+        # runtime matches the HIP version of the ROCm it builds with.
+        'check_version': lambda x: 70000000 <= x < 80000000,
+    },
 }
 
 
@@ -248,6 +285,19 @@ If you have another version of CUDA, or want to build from source, refer to the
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
index 7457249..ef748f2 100644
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
 
 
@@ -40,6 +42,63 @@ def get_version_from_source_tree(source_tree: str) -> str:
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
+def get_rocm_hip_version(rocm_root: str) -> int:
+    """Returns the HIP version (`HIP_VERSION`) of the headers of a ROCm root."""
+    parts: dict[str, int] = {}
+    with open(f'{rocm_root}/include/hip/hip_version.h', encoding='UTF-8') as f:
+        for line in f:
+            fields = line.split()
+            if (len(fields) == 3 and fields[0] == '#define' and
+                    fields[1] in ('HIP_VERSION_MAJOR', 'HIP_VERSION_MINOR',
+                                  'HIP_VERSION_PATCH')):
+                parts[fields[1]] = int(fields[2])
+    return (parts['HIP_VERSION_MAJOR'] * 10000000 +
+            parts['HIP_VERSION_MINOR'] * 100000 +
+            parts['HIP_VERSION_PATCH'])
+
+
+def get_system_hip_version(rocm_root: str) -> int | None:
+    """Returns the version of the HIP runtime DLL of a ROCm root (Windows)."""
+    filename = f'{rocm_root}/bin/amdhip64_7.dll'
+    if not os.path.isfile(filename):
+        return None
+    libhip = ctypes.CDLL(filename)
+    version = ctypes.c_int()
+    assert libhip.hipRuntimeGetVersion(ctypes.byref(version)) == 0
+    return version.value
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
