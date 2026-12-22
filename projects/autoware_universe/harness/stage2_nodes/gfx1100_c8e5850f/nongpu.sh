#!/bin/bash
source /var/lib/jenkins/fleet/jobs/rx7900-20261221-204445-val5-autoware-universe-gfx1100-prompt/env/env.sh >/dev/null 2>&1; source /var/lib/jenkins/fleet/jobs/rx7900-20261221-204445-val5-autoware-universe-gfx1100-prompt/w/ws_r/install/setup.bash
export HOME=/var/lib/jenkins/fleet/jobs/rx7900-20261221-204445-val5-autoware-universe-gfx1100-prompt/env; ulimit -c 0; cd /var/lib/jenkins/fleet/jobs/rx7900-20261221-204445-val5-autoware-universe-gfx1100-prompt/w/ws_r
timeout 7000 colcon test --parallel-workers 2 --event-handlers console_cohesion- --ctest-args -E '^test_' > /var/lib/jenkins/fleet/jobs/rx7900-20261221-204445-val5-autoware-universe-gfx1100-prompt/logs/nongpu_test.log 2>&1
echo "colcon rc=$?" >> /var/lib/jenkins/fleet/jobs/rx7900-20261221-204445-val5-autoware-universe-gfx1100-prompt/logs/nongpu_test.log
colcon test-result --all > /var/lib/jenkins/fleet/jobs/rx7900-20261221-204445-val5-autoware-universe-gfx1100-prompt/logs/nongpu_result.txt 2>&1
tail -2 /var/lib/jenkins/fleet/jobs/rx7900-20261221-204445-val5-autoware-universe-gfx1100-prompt/logs/nongpu_result.txt
