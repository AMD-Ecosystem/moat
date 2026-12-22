"""Relocate the unpacked debs in env/root so builds and runs can use them without root.

1. Text files: /opt/ros/jazzy -> <root>/opt/ros/jazzy.
2. Text files: absolute /usr/... paths that exist only in the job tree -> <root>/usr/...;
   CMakePackageConfigHelpers' `set(PACKAGE_PREFIX_DIR "/usr")`, Qt5's
   "/usr/lib/x86_64-linux-gnu/../../" and pkg-config `prefix=/usr` -> the job tree.
3. Dangling symlinks (dev .so links to runtime libraries the host already has) -> host.
4. Host entries missing from <root>/usr/{lib/x86_64-linux-gnu,share,include} are linked
   in, except the host's top-level include/*.h, c++/sys/linux/asm-generic and the host's
   Ubuntu ROCm runtime.
Idempotent; every rewritten file is written as a new file (new inode).
"""
import os
import re
import sys

ROOT = sys.argv[1].rstrip("/")
ROS = "/opt/ros/jazzy"
stats = {"ros": 0, "usr": 0, "ppd": 0, "pc": 0, "dangling_fixed": 0, "dangling_left": 0, "mirrored": 0}

ros_re = re.compile(r"(?<![A-Za-z0-9_./-])" + re.escape(ROS))
usr_re = re.compile(r"(?<![A-Za-z0-9_./-])(/usr/(?:lib|include|share|bin|lib64|libexec|sbin)(?:/[A-Za-z0-9_.+@-]+)*)")
ppd_re = re.compile(r'set\(PACKAGE_PREFIX_DIR "/usr"\)')
qt_s = '"/usr/lib/x86_64-linux-gnu/../../"'
SKIP_HOST_INCLUDE = {"c++", "sys", "linux", "asm-generic", "asm", "bits", "gnu"}
SKIP_HOST_LIB = re.compile(r"^(libhsa-runtime64|libamdhip64|libhsakmt|libamd_comgr|librocm)")


def is_text(path):
    try:
        with open(path, "rb") as f:
            head = f.read(8192)
    except OSError:
        return False
    return b"\0" not in head


def usr_sub(m):
    p = m.group(1)
    # longest existing prefix decides: a path that exists on the host stays
    if os.path.lexists(p):
        return p
    if os.path.lexists(ROOT + p) or os.path.lexists(ROOT + os.path.dirname(p)):
        stats["usr"] += 1
        return ROOT + p
    return p


def rewrite_text(path):
    try:
        with open(path, "r", encoding="utf-8", errors="surrogateescape") as f:
            s = f.read()
    except OSError:
        return
    t = s
    n = len(ros_re.findall(t))
    if n:
        t = ros_re.sub(ROOT + ROS, t)
        stats["ros"] += 1
    if "/usr/" in t:
        t = usr_re.sub(usr_sub, t)
        if ppd_re.search(t):
            t = ppd_re.sub('set(PACKAGE_PREFIX_DIR "%s/usr")' % ROOT, t)
            stats["ppd"] += 1
        if qt_s in t:
            t = t.replace(qt_s, '"%s/usr/lib/x86_64-linux-gnu/../../"' % ROOT)
        if path.endswith(".pc") and re.search(r"^prefix=/usr\s*$", t, re.M):
            t = re.sub(r"^prefix=/usr\s*$", "prefix=%s/usr" % ROOT, t, flags=re.M)
            stats["pc"] += 1
    if t != s:
        st = os.stat(path)
        tmp = path + ".fixroot.tmp"
        with open(tmp, "w", encoding="utf-8", errors="surrogateescape") as f:
            f.write(t)
        os.chmod(tmp, st.st_mode & 0o7777)
        os.replace(tmp, path)


def main():
    for d, dirs, files in os.walk(ROOT):
        for name in files:
            p = os.path.join(d, name)
            if os.path.islink(p):
                continue
            if is_text(p):
                rewrite_text(p)
    # dangling symlinks
    for d, dirs, files in os.walk(ROOT):
        for name in files + dirs:
            p = os.path.join(d, name)
            if not os.path.islink(p) or os.path.exists(p):
                continue
            tgt = os.readlink(p)
            host_dir = d[len(ROOT):] or "/"
            cand = []
            if os.path.isabs(tgt):
                cand = [ROOT + tgt, tgt]
            else:
                cand = [os.path.normpath(os.path.join(host_dir, tgt))]
            fixed = False
            for c in cand:
                if os.path.exists(c):
                    os.unlink(p)
                    os.symlink(c, p)
                    stats["dangling_fixed"] += 1
                    fixed = True
                    break
            if not fixed:
                stats["dangling_left"] += 1
    # mirror host entries
    for sub in ("usr/lib/x86_64-linux-gnu", "usr/share", "usr/include"):
        host = "/" + sub
        mine = os.path.join(ROOT, sub)
        os.makedirs(mine, exist_ok=True)
        for name in os.listdir(host):
            if sub == "usr/include" and (name.endswith(".h") or name in SKIP_HOST_INCLUDE
                                         or not os.path.isdir(os.path.join(host, name))):
                continue
            if sub == "usr/lib/x86_64-linux-gnu" and SKIP_HOST_LIB.match(name):
                continue
            q = os.path.join(mine, name)
            if not os.path.lexists(q):
                os.symlink(os.path.join(host, name), q)
                stats["mirrored"] += 1
    print(stats)


main()
