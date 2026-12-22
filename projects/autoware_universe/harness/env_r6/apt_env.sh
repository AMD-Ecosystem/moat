#!/bin/bash
# Private apt (no root): lists, cache and config in the job; the host's dpkg status
# decides what is already installed, so only missing packages download.
set -euo pipefail
J=/var/lib/jenkins/fleet/jobs/mi300b-20261221-175916-fix6-autoware-universe-prompt
A=$J/env/apt
mkdir -p $A/lists/partial $A/cache/archives/partial $A/etc/sources.list.d $A/etc/preferences.d $A/etc/trusted.gpg.d
[ -f $A/etc/ros.key ] || curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o $A/etc/ros.key
gpg --batch --yes --dearmor -o $A/etc/ros-archive-keyring.gpg $A/etc/ros.key 2>/dev/null || cp $A/etc/ros.key $A/etc/ros-archive-keyring.gpg
cat > $A/etc/sources.list.d/job.sources <<EOF
Types: deb
URIs: http://archive.ubuntu.com/ubuntu/
Suites: noble noble-updates noble-backports
Components: main universe restricted multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg

Types: deb
URIs: http://security.ubuntu.com/ubuntu/
Suites: noble-security
Components: main universe restricted multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg

Types: deb
URIs: http://packages.ros.org/ros2/ubuntu
Suites: noble
Components: main
Architectures: amd64
Signed-By: $A/etc/ros-archive-keyring.gpg
EOF
cat > $A/etc/apt.conf <<EOF
Dir::State "$A";
Dir::State::Lists "$A/lists";
Dir::State::status "/var/lib/dpkg/status";
Dir::Cache "$A/cache";
Dir::Etc "$A/etc";
Dir::Etc::SourceList "/dev/null";
Dir::Etc::SourceParts "$A/etc/sources.list.d";
Dir::Etc::Parts "$A/etc/apt.conf.d";
Dir::Etc::Preferences "$A/etc/preferences";
Dir::Etc::PreferencesParts "$A/etc/preferences.d";
Dir::Etc::TrustedParts "$A/etc/trusted.gpg.d";
Dir::Log "$A/log";
Debug::NoLocking "true";
APT::Install-Recommends "false";
APT::Sandbox::User "$(id -un)";
EOF
mkdir -p $A/etc/apt.conf.d $A/log
echo "export APT_CONFIG=$A/etc/apt.conf"
