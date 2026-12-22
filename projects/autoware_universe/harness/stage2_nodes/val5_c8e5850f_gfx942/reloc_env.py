# Point this job's copied env at itself: text files and ELF RUNPATHs get new inodes, symlinks relinked.
import os, subprocess, sys
J = sys.argv[1]
OLD = [p for p in sys.argv[2:]]
base = os.path.dirname(J)
olds = [os.path.join(base, o) for o in OLD]
patchelf = os.path.join(J, "venv/bin/patchelf")
stats = dict(link=0, text=0, elf=0, pyc=0, skipped=0)
def rew(s):
    for o in olds:
        s = s.replace(o, J)
    return s
for root, dirs, files in os.walk(os.path.join(J, "env")):
    for n in dirs + files:
        p = os.path.join(root, n)
        if os.path.islink(p):
            t = os.readlink(p)
            if any(o in t for o in olds):
                os.unlink(p); os.symlink(rew(t), p); stats["link"] += 1
    for n in files:
        p = os.path.join(root, n)
        if os.path.islink(p):
            continue
        with open(p, "rb") as f:
            data = f.read()
        if not any(o.encode() in data for o in olds):
            continue
        if n.endswith(".pyc"):
            os.unlink(p); stats["pyc"] += 1; continue
        if data[:4] == b"\x7fELF":
            r = subprocess.run([patchelf, "--print-rpath", p], capture_output=True, text=True)
            rp = r.stdout.strip()
            if r.returncode == 0 and any(o in rp for o in olds):
                tmp = p + ".reloc"
                with open(tmp, "wb") as f:
                    f.write(data)
                os.chmod(tmp, os.stat(p).st_mode)
                subprocess.run([patchelf, "--set-rpath", rew(rp), tmp], check=True)
                os.replace(tmp, p); stats["elf"] += 1
            else:
                stats["skipped"] += 1
            continue
        if b"\0" in data:
            stats["skipped"] += 1; continue
        tmp = p + ".reloc"
        with open(tmp, "wb") as f:
            f.write(rew(data.decode("latin-1")).encode("latin-1"))
        os.chmod(tmp, os.stat(p).st_mode)
        os.replace(tmp, p); stats["text"] += 1
print(stats)
