# compare every published CenterPoint message of the given run files with a reference run (first message)
import json, sys
ref = json.load(open(sys.argv[1]))['results'][0]['objects']
K = ['label', 'score', 'x', 'y', 'z', 'l', 'w', 'h', 'yaw']
worst = 0.0; n = 0; bad = 0
for f in sys.argv[2:]:
    for r in json.load(open(f))['results']:
        o = r['objects']; n += 1
        if len(o) != len(ref) or any(a['label'] != b['label'] for a, b in zip(o, ref)):
            bad += 1; continue
        worst = max(worst, max(abs(a[k] - b[k]) for a, b in zip(o, ref) for k in K))
print(f'messages {n}, mismatched count/labels {bad}, max field diff {worst:.2e}, ref boxes {len(ref)}')
for b in ref: print('  ', b['label'], round(b['score'], 3), round(b['x'], 2), round(b['y'], 2))
