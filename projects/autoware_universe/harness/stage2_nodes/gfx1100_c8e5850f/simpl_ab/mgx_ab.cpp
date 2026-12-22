// A/B of MIGraphX fp16 quantization on SIMPL: "all" = quantize_fp16(program) (no exclusion),
// "keepstats" = every operation except reduce_mean/rsqrt/sqdiff (the 139e197 rule).
// usage: mgx_ab <onnx> <all|keepstats> <tensordir> <nframes> <outdir>
#include <migraphx/migraphx.hpp>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <vector>
static std::set<std::string> opnames(const migraphx::program & p) {
  std::ostringstream t; auto * prev = std::cout.rdbuf(t.rdbuf()); p.print(); std::cout.rdbuf(prev);
  std::set<std::string> n; std::istringstream ls(t.str());
  for (std::string l; std::getline(ls, l);) {
    auto s = l.find(" = "); if (s == std::string::npos) continue;
    auto nm = l.substr(s + 3); nm.resize(std::min(nm.size(), nm.find_first_of("[({ ")));
    if (!nm.empty() && nm.front() != '@') n.insert(nm);
  }
  return n;
}
static std::vector<float> rd(const std::string & p, size_t n) {
  std::vector<float> v(n); std::ifstream f(p, std::ios::binary); f.read(reinterpret_cast<char *>(v.data()), n * 4);
  if (!f) throw std::runtime_error("read " + p); return v;
}
int main(int argc, char ** argv) {
  std::string onnx = argv[1], mode = argv[2], td = argv[3], out = argv[5]; int nf = std::stoi(argv[4]);
  migraphx::onnx_options o;
  o.set_input_parameter_shape("actor", {50, 12, 8}); o.set_input_parameter_shape("lane", {300, 10, 4});
  o.set_input_parameter_shape("rpe", {350, 350, 5});
  auto p = migraphx::parse_onnx(onnx.c_str(), o);
  if (mode == "all") {
    migraphx::quantize_fp16(p);
  } else {
    auto q = migraphx::parse_onnx(onnx.c_str(), o);
    migraphx::quantize_op_names none; none.add("autoware_tensorrt_common_no_operation");
    migraphx::quantize_fp16(q, none);
    auto ops = opnames(q);
    migraphx::quantize_op_names names; names.add("autoware_tensorrt_common_no_operation");
    for (auto & op : ops) if (op != "reduce_mean" && op != "rsqrt" && op != "sqdiff") names.add(op.c_str()); else std::cerr << "excluded " << op << "\n";
  migraphx::quantize_fp16(p, names);
  }
  migraphx::compile_options co; co.set_offload_copy(true);
  co.set_advance_backend_option("standardize_outputs", true);
  p.compile(migraphx::target("gpu"), co);
  std::cerr << "compiled " << mode << "\n";
  auto ps = p.get_parameter_shapes();
  for (int k = 0; k < nf; ++k) {
    auto pfx = td + "/frame_" + std::to_string(k);
    auto a = rd(pfx + "_actor.bin", 50 * 12 * 8), l = rd(pfx + "_lane.bin", 300 * 10 * 4), r = rd(pfx + "_rpe.bin", 350 * 350 * 5);
    migraphx::program_parameters pp;
    pp.add("actor", migraphx::argument(ps["actor"], a.data()));
    pp.add("lane", migraphx::argument(ps["lane"], l.data()));
    pp.add("rpe", migraphx::argument(ps["rpe"], r.data()));
    auto res = p.eval(pp);
    for (size_t i = 0; i < res.size(); ++i) {
      auto s = res[i].get_shape();
      if (k == 0) { std::cerr << "out " << i << " bytes " << s.bytes() << " type " << s.type() << "\n"; }
      std::ofstream(out + "/frame_" + std::to_string(k) + "_" + mode + "_out" + std::to_string(i) + ".bin", std::ios::binary).write(res[i].data(), s.bytes());
    }
  }
  return 0;
}
