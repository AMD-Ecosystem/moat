// Run one model through TrtCommon: seeded inputs from <in_dir>/<name>.bin (float32), profiles pinned
// to the model's shapes, outputs dumped to <out_dir>/<name>.<f32|raw8>, and the mean wall time of
// enqueueV3 + stream synchronize over <iterations> runs after one warm-up.
// usage: probe <precision> <engine_dir> <model> <in_dir> <out_dir> <iterations>
#include <autoware/tensorrt_common/tensorrt_common.hpp>
#include <hip/hip_runtime_api.h>

#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>
#include <cstdlib>
#include <sstream>

using autoware::tensorrt_common::NetworkIO;
using autoware::tensorrt_common::ProfileDims;
using autoware::tensorrt_common::TrtCommon;
using autoware::tensorrt_common::TrtCommonConfig;

int main(int argc, char ** argv)
{
  if (argc != 7) return 2;
  const std::string precision = argv[1], engine_dir = argv[2], model = argv[3], in_dir = argv[4],
                    out_dir = argv[5];
  const int iterations = std::stoi(argv[6]);
  const std::string name = model.substr(model.rfind('/') + 1);
  TrtCommonConfig cfg(model, precision, engine_dir + "/" + name + ".engine");
  if (const char * ex = std::getenv("FX_EXCLUDE")) {
    std::stringstream ss(ex);
    std::string op;
    while (std::getline(ss, op, ',')) if (!op.empty()) cfg.fp16_excluded_ops.push_back(op);
  }
  std::cout << "EXCLUDED";
  for (auto & o : cfg.fp16_excluded_ops) std::cout << " " << o;
  std::cout << std::endl;
  TrtCommon trt(cfg);
  auto profiles = std::make_unique<std::vector<ProfileDims>>();
  const int n = trt.getNbIOTensors();
  for (int i = 0; i < n; ++i) {
    const char * t = trt.getIOTensorName(i);
    if (trt.getTensorIOMode(t) == nvinfer1::TensorIOMode::kINPUT) {
      const auto d = trt.getTensorShape(i);
      profiles->emplace_back(t, d, d, d);
    }
  }
  if (!trt.setup(std::move(profiles), nullptr)) {
    std::cout << "SETUP_FAILED " << name << std::endl;
    return 1;
  }
  std::cout << "SETUP_OK " << name << std::endl;
  hipStream_t stream;
  hipStreamCreate(&stream);
  std::vector<void *> buffers(n, nullptr);
  std::vector<size_t> bytes(n, 0);
  std::vector<std::string> suffix(n);
  for (int i = 0; i < n; ++i) {
    const char * t = trt.getIOTensorName(i);
    const auto d = trt.getTensorShape(t);
    size_t count = 1;
    for (int k = 0; k < d.nbDims; ++k) count *= d.d[k];
    const auto type = trt.getTensorDataType(t);
    size_t size = 8;
    suffix[i] = "raw8";
    if (type == nvinfer1::DataType::kFLOAT) {
      size = 4;
      suffix[i] = "f32";
    } else if (type) {
      std::cout << "UNEXPECTED_TYPE " << t << std::endl;
      return 1;
    }
    std::cout << (trt.getTensorIOMode(t) == nvinfer1::TensorIOMode::kINPUT ? "IN " : "OUT ") << t
              << " type " << (type ? "kFLOAT" : "nullopt") << " count " << count << std::endl;
    bytes[i] = count * size;
    hipMalloc(&buffers[i], bytes[i]);
    if (trt.getTensorIOMode(t) == nvinfer1::TensorIOMode::kINPUT) {
      std::ifstream f(in_dir + "/" + t + ".bin", std::ios::binary);
      std::vector<char> host((std::istreambuf_iterator<char>(f)), {});
      if (host.size() != bytes[i]) {
        std::cout << "BAD_INPUT " << t << " " << host.size() << " vs " << bytes[i] << std::endl;
        return 1;
      }
      hipMemcpy(buffers[i], host.data(), bytes[i], hipMemcpyHostToDevice);
    } else {
      hipMemset(buffers[i], 0xff, bytes[i]);
    }
    trt.setTensorAddress(t, buffers[i]);
  }
  if (!trt.enqueueV3(stream) || hipStreamSynchronize(stream) != hipSuccess) {
    std::cout << "RUN_FAILED " << name << std::endl;
    return 1;
  }
  for (int i = 0; i < n; ++i) {
    const char * t = trt.getIOTensorName(i);
    if (trt.getTensorIOMode(t) != nvinfer1::TensorIOMode::kOUTPUT) continue;
    std::vector<char> host(bytes[i]);
    hipMemcpy(host.data(), buffers[i], bytes[i], hipMemcpyDeviceToHost);
    std::ofstream(out_dir + "/" + t + "." + suffix[i], std::ios::binary).write(host.data(), host.size());
  }
  double total = 0;
  for (int r = 0; r < iterations; ++r) {
    const auto start = std::chrono::steady_clock::now();
    if (!trt.enqueueV3(stream) || hipStreamSynchronize(stream) != hipSuccess) {
      std::cout << "RUN_FAILED " << name << std::endl;
      return 1;
    }
    total += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
  }
  if (iterations > 0) std::cout << "MEAN_US " << name << " " << total / iterations << std::endl;
  std::cout << "RUN_OK " << name << std::endl;
  return 0;
}
