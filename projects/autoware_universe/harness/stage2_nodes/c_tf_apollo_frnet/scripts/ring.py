"""Keep the last N lines of stdin; rewrite <out> every 5 s and at EOF. Also count ShaderName names."""
import collections, re, sys, time
out, n = sys.argv[1], int(sys.argv[2])
ring = collections.deque(maxlen=n)
kern = collections.Counter()
pat = re.compile(r"ShaderName : ([A-Za-z0-9_.$:~<>, ]+)")
last = time.time()
def dump():
    with open(out, "w") as f:
        f.writelines(l[:400] + ("\n" if not l.endswith("\n") else "") for l in ring)
    with open(out + ".kernels", "w") as f:
        for k, v in kern.most_common():
            f.write(f"{v:8d} {k[:200]}\n")
for line in sys.stdin:
    ring.append(line)
    m = pat.search(line)
    if m:
        kern[m.group(1)] += 1
    if time.time() - last > 5:
        dump(); last = time.time()
dump()
