import re, sys
p = sys.argv[1]
s = open(p).read()
helper = r'''
#include <cstdlib>
#include <fstream>
namespace autoware::camera_streampetr
{
static int g_sp_dump_frame = 0;
static void sp_dump(SubNetwork & net, const char * net_name, const char * phase, cudaStream_t s)
{
  const char * dir = std::getenv("SP_DUMP");
  if (!dir) return;
  cudaStreamSynchronize(s);
  for (auto & kv : net.bindings) {
    auto & t = *kv.second;
    std::vector<char> h(t.nbytes());
    cudaMemcpy(h.data(), t.ptr, t.nbytes(), cudaMemcpyDeviceToHost);
    std::string base = std::string(dir) + "/" + std::to_string(g_sp_dump_frame) + "_" + net_name +
                       "_" + phase + "_" + t.name;
    std::ofstream(base + ".bin", std::ios::binary).write(h.data(), h.size());
    std::ofstream m(base + ".txt");
    m << static_cast<int>(t.dtype) << " " << static_cast<int>(t.iomode);
    for (int i = 0; i < t.dim.nbDims; i++) m << " " << t.dim.d[i];
  }
}
}  // namespace autoware::camera_streampetr
'''
# insert helper after the last #include line
idx = [m.end() for m in re.finditer(r'^#include .*$', s, re.M)][-1]
s = s[:idx] + '\n' + helper + s[idx:]
def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)
rep('  pos_embed_->enqueueV3(stream_);\n', '  pos_embed_->enqueueV3(stream_);\n  sp_dump(*pos_embed_, "pos_embed", "post", stream_);\n')
rep('  backbone_->enqueueV3(stream_);\n', '  backbone_->enqueueV3(stream_);\n  sp_dump(*backbone_, "backbone", "post", stream_);\n')
rep('  mem_.step_pre(inputs.stamp);\n  pts_head_->enqueueV3(stream_);\n',
    '  mem_.step_pre(inputs.stamp);\n  sp_dump(*pts_head_, "pts_head", "pre", stream_);\n  pts_head_->enqueueV3(stream_);\n  sp_dump(*pts_head_, "pts_head", "post", stream_);\n  ++g_sp_dump_frame;\n')
open(p, 'w').write(s)
