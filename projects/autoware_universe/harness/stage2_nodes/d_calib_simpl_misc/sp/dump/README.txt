StreamPETR node-level check (porter round fix 4, notes.md). patch.py adds sp_dump() to a scratch copy of
lib/network/network.cpp (never the fork); build that copy as an overlay (env/scripts/build_ws.sh --pkgs
autoware_camera_streampetr <copy> <ws>), run run_dump.sh <tag> <params> <frames> <overlay ws>, then
cmp_ort.py <dumps/tag> <model dir> <logs/tag.pub.json> 0.03,... 0.3,0.3,0.3,0.3,0.0 and match.py.
../fp16_ops: TrtCommon probe with FX_EXCLUDE=<ops> for fp16_excluded_ops (var.sh <tag> fp16 <ops>).
Scripts name the fix-4 job directory and the /tmp/awf4 alias; adjust J and the alias when reusing them.
