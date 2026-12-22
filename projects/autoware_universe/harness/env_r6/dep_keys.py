"""List the source packages and external rosdep keys the target packages need.

Usage: dep_keys.py <out_dir> <target>...
Source roots: the fork tree and the underlay sources under env/srcs (only the
autoware_core packages the released debs lack are taken from source).
"""
import os
import sys

from catkin_pkg.package import parse_package

J = "/var/lib/jenkins/fleet/jobs/mi300b-20261221-175916-fix6-autoware-universe-prompt"
ROOTS = [J + "/moat/projects/autoware_universe/src", J + "/env/srcs"]
CORE_FROM_SOURCE = {"autoware_point_types", "autoware_agnocast_wrapper",
                    "autoware_object_recognition_utils", "autoware_test_utils"}
SKIP_DIRS = {"mgx", ".git", "build", "install", "log"}


def find_packages():
    pkgs = {}
    for root in ROOTS:
        for d, dirs, files in os.walk(root):
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
            if "COLCON_IGNORE" in files:
                dirs[:] = []
                continue
            if "package.xml" in files:
                p = parse_package(os.path.join(d, "package.xml"))
                if "/env/srcs/autoware_core/" in d + "/" and p.name not in CORE_FROM_SOURCE:
                    dirs[:] = []
                    continue
                pkgs.setdefault(p.name, (d, p))
                dirs[:] = []
    return pkgs


def deps(p):
    out = []
    for attr in ("build_depends", "buildtool_depends", "build_export_depends",
                 "buildtool_export_depends", "exec_depends", "test_depends"):
        for dep in getattr(p, attr):
            p.evaluate_conditions({"ROS_VERSION": "2", "ROS_DISTRO": "jazzy",
                                   "ROS_PYTHON_VERSION": "3"})
            if dep.evaluated_condition is not False:
                out.append(dep.name)
    return out


def main():
    out_dir, targets = sys.argv[1], sys.argv[2:]
    pkgs = find_packages()
    seen, ext, todo = set(), set(), list(targets)
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        seen.add(n)
        for d in deps(pkgs[n][1]):
            if d in pkgs:
                todo.append(d)
            else:
                ext.add(d)
    with open(os.path.join(out_dir, "source_pkgs.txt"), "w") as f:
        for n in sorted(seen):
            f.write(f"{n} {pkgs[n][0]}\n")
    with open(os.path.join(out_dir, "ext_keys.txt"), "w") as f:
        f.write("\n".join(sorted(ext)) + "\n")
    print(len(seen), "source packages,", len(ext), "external keys")


main()
