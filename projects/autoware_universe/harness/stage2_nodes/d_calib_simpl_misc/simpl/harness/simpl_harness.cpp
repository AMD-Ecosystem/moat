// Offline replica of SimplNode::callback up to the model inputs, using the installed
// libautoware_simpl_prediction (LaneletConverter, PreProcessor, conversions, AgentHistory).
// make_map <osm> <out.ser>            : autoware::test_utils::make_map_bin_msg -> serialized LaneletMapBin, print lanes
// tensors <map.ser> <odom.ser> <objdir> <nframes> <outdir> : per frame dump actor/lane/rpe + agent ids
#include <autoware/simpl_prediction/archetype/agent.hpp>
#include <autoware/simpl_prediction/archetype/polyline.hpp>
#include <autoware/simpl_prediction/conversion/lanelet.hpp>
#include <autoware/simpl_prediction/conversion/tracked_object.hpp>
#include <autoware/simpl_prediction/processing/preprocessor.hpp>
#include <autoware/lanelet2_utils/conversion.hpp>
#include <autoware_test_utils/autoware_test_utils.hpp>
#include <autoware_utils/ros/uuid_helper.hpp>
#include <rclcpp/serialization.hpp>
#include <rclcpp/serialized_message.hpp>
#include <autoware_map_msgs/msg/lanelet_map_bin.hpp>
#include <autoware_perception_msgs/msg/tracked_objects.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <lanelet2_core/LaneletMap.h>
#include <fstream>
#include <iostream>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>

using namespace autoware::simpl_prediction;

template <class T> void save_msg(const T & m, const std::string & p) {
  rclcpp::Serialization<T> s; rclcpp::SerializedMessage sm; s.serialize_message(&m, &sm);
  auto & r = sm.get_rcl_serialized_message();
  std::ofstream f(p, std::ios::binary); f.write(reinterpret_cast<const char *>(r.buffer), r.buffer_length);
}
template <class T> T load_msg(const std::string & p) {
  std::ifstream f(p, std::ios::binary); std::vector<char> b((std::istreambuf_iterator<char>(f)), {});
  rclcpp::SerializedMessage sm(b.size()); auto & r = sm.get_rcl_serialized_message();
  std::memcpy(r.buffer, b.data(), b.size()); r.buffer_length = b.size();
  T m; rclcpp::Serialization<T> s; s.deserialize_message(&sm, &m); return m;
}
void save_f(const float * d, size_t n, const std::string & p) {
  std::ofstream f(p, std::ios::binary); f.write(reinterpret_cast<const char *>(d), n * sizeof(float));
}

int main(int argc, char ** argv) {
  std::string mode = argv[1];
  if (mode == "make_map") {
    auto bin = autoware::test_utils::make_map_bin_msg(argv[2], 5.0);
    bin.header.frame_id = "map";
    save_msg(bin, argv[3]);
    auto map = autoware::experimental::lanelet2_utils::from_autoware_map_msgs(bin);
    int k = 0;
    for (const auto & ll : map->laneletLayer) {
      const auto cl = ll.centerline();
      if (cl.size() < 3) continue;
      std::cout << "LL " << ll.id() << " n=" << cl.size();
      for (size_t i = 0; i < cl.size(); i += std::max<size_t>(1, cl.size() / 4))
        std::cout << " (" << cl[i].x() << "," << cl[i].y() << "," << cl[i].z() << ")";
      std::cout << "\n";
      if (++k > 15) break;
    }
    return 0;
  }
  // tensors
  auto bin = load_msg<autoware_map_msgs::msg::LaneletMapBin>(argv[2]);
  auto odom = load_msg<nav_msgs::msg::Odometry>(argv[3]);
  std::string objdir = argv[4]; int nframes = std::stoi(argv[5]); std::string outdir = argv[6];
  conversion::LaneletConverter conv;
  conv.convert(autoware::experimental::lanelet2_utils::from_autoware_map_msgs(bin));
  const auto polylines = conv.polylines().value();
  const std::vector<std::string> labels{"VEHICLE", "PEDESTRIAN", "MOTORCYCLIST", "CYCLIST", "LARGE_VEHICLE"};
  const size_t num_past = 8;
  processing::PreProcessor pre(archetype::to_label_ids(labels), 50, num_past, 300, 10, 150.0, 5.0);
  const auto ego = conversion::to_agent_state(odom);
  std::unordered_map<std::string, archetype::AgentHistory> history_map;
  for (int k = 0; k < nframes; ++k) {
    auto objs = load_msg<autoware_perception_msgs::msg::TrackedObjects>(objdir + "/objects_" + std::to_string(k) + ".ser");
    std::vector<archetype::AgentHistory> histories;
    std::unordered_set<std::string> observed;
    for (const auto & object : objs.objects) {
      const auto agent_id = autoware_utils::to_hex_string(object.object_id);
      observed.insert(agent_id);
      const auto label = conversion::to_agent_label(object);
      const auto state = conversion::to_agent_state(object);
      auto [it, init] = history_map.try_emplace(agent_id, agent_id, label, num_past, state);
      if (!init) it->second.update(state);
      histories.emplace_back(it->second);
    }
    for (auto itr = history_map.begin(); itr != history_map.end();) {
      if (observed.count(itr->first) == 0) itr = history_map.erase(itr); else ++itr;
    }
    const auto [am, mm, rpe] = pre.process(histories, polylines, ego);
    const auto pfx = outdir + "/frame_" + std::to_string(k);
    save_f(am.tensor.data(), am.tensor.size(), pfx + "_actor.bin");
    save_f(mm.tensor.data(), mm.tensor.size(), pfx + "_lane.bin");
    save_f(rpe.data(), rpe.size(), pfx + "_rpe.bin");
    std::ofstream ids(pfx + "_ids.txt");
    for (const auto & id : am.agent_ids) ids << id << "\n";
    std::cout << "frame " << k << " agents=" << am.agent_ids.size() << " actor=" << am.tensor.size()
              << " lane=" << mm.tensor.size() << " rpe=" << rpe.size() << " polylines=" << polylines.size() << "\n";
  }
  return 0;
}
