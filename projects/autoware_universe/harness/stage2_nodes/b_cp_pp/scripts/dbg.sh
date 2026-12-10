J=/var/lib/jenkins/fleet/jobs/mi300c-20261210-114246-val3-autoware-universe-gfx942-prompt
A=/tmp/awv3xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
D=$J/w/s2nodes/b_cp_pp
source $A/env/env.sh >/dev/null 2>&1; source $J/w/ws_h/install/setup.bash
export ROS_DOMAIN_ID=82 ROS_LOG_DIR=$D/logs/ros
