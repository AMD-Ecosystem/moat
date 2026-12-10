J=/var/lib/jenkins/fleet/jobs/mi300c-20261210-114246-val3-autoware-universe-gfx942-prompt
A=/tmp/awv3xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
D=$J/w/s2nodes/c_tf_apollo_frnet
source $A/env/env.sh >/dev/null 2>&1
source $J/w/ws_h/install/setup.bash
export ROS_DOMAIN_ID=83
export HOME=$AW_HOME
export ROS_LOG_DIR=$D/ros_log
ulimit -c 0
