// Run the node's own inference path (TrtSimpl -> MIGraphX backend of autoware_tensorrt_common)
// on the harness-dumped tensors; dump raw scores/trajectories. usage: simpl_infer <onnx> <engine> <prec> <tensordir> <nframes>
#include <autoware/simpl_prediction/trt_simpl.hpp>
#include <fstream>
#include <iostream>
using namespace autoware::simpl_prediction;
std::vector<float> rd(const std::string & p, size_t n) {
  std::vector<float> v(n); std::ifstream f(p, std::ios::binary); f.read(reinterpret_cast<char *>(v.data()), n * 4); return v;
}
int main(int argc, char ** argv) {
  autoware::tensorrt_common::TrtCommonConfig cfg(argv[1], argv[3], argv[2], 1UL << 60U);
  TrtSimpl det(cfg);
  std::string td = argv[4]; int nf = std::stoi(argv[5]);
  for (int k = 0; k < nf; ++k) {
    auto pfx = td + "/frame_" + std::to_string(k);
    archetype::AgentTensor a(rd(pfx + "_actor.bin", 50 * 12 * 8), 50, 8, 12);
    archetype::MapTensor m(rd(pfx + "_lane.bin", 300 * 10 * 4), 300, 10, 4);
    auto rpe = rd(pfx + "_rpe.bin", 350 * 350 * 5);
    auto [sc, tr] = det.do_inference(a, m, rpe).unwrap();
    std::ofstream(pfx + "_gpu_" + argv[3] + "_scores.bin", std::ios::binary).write(reinterpret_cast<char *>(sc.data()), sc.size() * 4);
    std::ofstream(pfx + "_gpu_" + argv[3] + "_trajs.bin", std::ios::binary).write(reinterpret_cast<char *>(tr.data()), tr.size() * 4);
    std::cout << "frame " << k << " scores " << sc.size() << " trajs " << tr.size() << "\n";
  }
}
