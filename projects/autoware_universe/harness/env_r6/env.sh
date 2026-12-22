# Job environment: ROS 2 Jazzy from relocated debs, TheRock ROCm 10.2 SDK, MIGraphX 2.19.0.
# Source in bash; colcon and rclpy run on the debs' /usr/bin/python3 (VIRTUAL_ENV unset).
J=/var/lib/jenkins/fleet/jobs/mi300b-20261221-175916-fix6-autoware-universe-prompt
export AW_J=$J
export AW_ROOT=$J/env/root
export ROCM_SDK=$J/venv/lib/python3.11/site-packages/_rocm_sdk_devel
export ROCM_PATH=$ROCM_SDK
export MGX=$J/env/deps/mgx-prefix
unset VIRTUAL_ENV PYTHONHOME
export PYTHONPATH=$AW_ROOT/usr/lib/python3/dist-packages
export AMENT_PYTHON_EXECUTABLE=/usr/bin/python3
set +u
source $AW_ROOT/opt/ros/jazzy/setup.bash
PATH=$(echo "$PATH" | tr : "\n" | grep -v -e "^/opt/python-3.11-venv" -e "^$J/venv" | paste -sd:)
export PATH=$J/env/bin:$AW_ROOT/usr/bin:$PATH:$ROCM_SDK/bin:$MGX/bin
export LD_LIBRARY_PATH=$ROCM_SDK/lib:$MGX/lib:$LD_LIBRARY_PATH:$AW_ROOT/usr/lib/x86_64-linux-gnu:$AW_ROOT/lib/x86_64-linux-gnu:$AW_ROOT/usr/lib
export LIBRARY_PATH=$AW_ROOT/usr/lib/x86_64-linux-gnu:$AW_ROOT/usr/lib
export PKG_CONFIG_PATH=$AW_ROOT/usr/lib/x86_64-linux-gnu/pkgconfig:$AW_ROOT/usr/share/pkgconfig
export CMAKE_PREFIX_PATH=$CMAKE_PREFIX_PATH:$AW_ROOT/usr
export FASTRTPS_DEFAULT_PROFILES_FILE=$J/env/etc/fastdds_shm64.xml
export FASTDDS_DEFAULT_PROFILES_FILE=$FASTRTPS_DEFAULT_PROFILES_FILE
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-66}
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROS_LOG_DIR=$J/env/ros_home/log
export ROS_HOME=$J/env/ros_home
export MIOPEN_USER_DB_PATH=$J/env/cache/miopen
export MIOPEN_CUSTOM_CACHE_DIR=$J/env/cache/miopen
export AW_HOME=$J/env
