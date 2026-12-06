#include "network/network.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace {

void require(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(std::string("network.json: ") + what);
}

// Checks one matrix entry of "matrices": the shape (rows = outputs, columns = inputs) and that it is
// row-major (output, input), the layout network.glsl indexes as [o * columns + i].
uint32_t matrixOffset(const nlohmann::json& mlp, size_t layer, uint32_t rows, uint32_t cols) {
  const auto& m = mlp.at("matrices").at(layer);
  require(m.at("shape")[0] == rows && m.at("shape")[1] == cols, "unexpected matrix shape");
  require(m.at("layout") == "row_major_output_input", "unexpected matrix layout");
  require(m.at("count") == rows * cols, "matrix count differs from its shape");
  return m.at("offset_floats").get<uint32_t>();
}

}  // namespace

void Network::load(const Context& ctx, const std::string& jsonPath) {
  // network.glsl keeps the MLP weights (40 KB) in shared memory and runs 256 threads per group; the
  // Vulkan minimums are lower (16 KB, 128 invocations), so ask the device instead of assuming.
  const auto& lim = ctx.gpu.properties.limits;
  if (lim.maxComputeSharedMemorySize < 40960 || lim.maxComputeWorkGroupInvocations < 256)
    throw std::runtime_error("this GPU has too little compute shared memory (" +
                             std::to_string(lim.maxComputeSharedMemorySize) + " B, need 40960) or "
                             "too small workgroups (" + std::to_string(lim.maxComputeWorkGroupInvocations) + ", need 256)");
  const std::filesystem::path path(jsonPath);
  std::ifstream jf(path);
  if (!jf) throw std::runtime_error("cannot open " + jsonPath);
  const nlohmann::json j = nlohmann::json::parse(jf);

  require(j.at("format") == "radiance-network-v1" && j.at("dtype") == "<f4", "unsupported format");
  // The architecture network.glsl implements. Anything else would silently compute garbage.
  const auto& dm = j.at("density_mlp");
  const auto& cm = j.at("color_mlp");
  require(dm.at("input_width") == 32 && dm.at("matrices").size() == 2, "density MLP is not 32-64-16");
  require(cm.at("input_width") == 32 && cm.at("matrices").size() == 3, "colour MLP is not 32-64-64-16");
  require(dm.at("hidden_activation") == "relu" && cm.at("hidden_activation") == "relu" &&
              dm.at("bias") == false && cm.at("bias") == false,
          "MLPs must be bias-free with ReLU hidden layers");
  require(j.at("output").at("rgb_activation") == "sigmoid", "output activation must be sigmoid");
  const auto& grid = j.at("hash_grid");
  require(grid.at("n_levels") == 8 && grid.at("features_per_level") == 4 &&
              grid.at("hash") == "CoherentPrime" && grid.at("interpolation") == "linear" &&
              grid.at("position_offset") == 0.5 && grid.at("levels").size() == 8,
          "hash grid is not 8 levels x 4 features, CoherentPrime, linear");
  const auto& primes = grid.at("hash_primes");
  require(primes[0] == 1 && primes[1] == 2654435761u && primes[2] == 805459861u,
          "hash primes differ from the ones network.glsl hard-codes");
  const auto& tr = j.at("transform");
  require(tr.at("axis_permutation") == nlohmann::json::array({1, 2, 0}),
          "axis permutation must be (y, z, x)");

  NetworkMeta m{};
  const auto& off = tr.at("offset");
  m.offsetScale = glm::vec4(off[0].get<float>(), off[1].get<float>(), off[2].get<float>(),
                            tr.at("scale").get<float>());
  const auto& lo = tr.at("aabb_min");
  const auto& hi = tr.at("aabb_max");
  m.aabbMin = glm::vec4(lo[0].get<float>(), lo[1].get<float>(), lo[2].get<float>(), 0.f);
  m.aabbMax = glm::vec4(hi[0].get<float>(), hi[1].get<float>(), hi[2].get<float>(), 0.f);

  const uint64_t nParams = j.at("n_params").get<uint64_t>();
  // network.glsl reads the weights as vec4: every matrix and grid level must start on 4 floats.
  auto aligned4 = [](uint64_t floats) { return floats % 4 == 0; };
  for (uint32_t l = 0; l < 8; ++l) {
    const auto& lv = grid.at("levels")[l];
    const uint64_t res = lv.at("resolution").get<uint64_t>();
    const uint64_t verts = lv.at("vertices").get<uint64_t>();
    const uint64_t off0 = lv.at("offset_floats").get<uint64_t>();
    require(lv.at("level") == l && lv.at("count") == verts * 4, "level entry inconsistent");
    require(off0 + verts * 4 <= nParams, "level lies outside the parameter block");
    require(aligned4(off0), "hash grid level offset is not a multiple of 4 floats");
    m.level[l] = {static_cast<uint32_t>(res), static_cast<uint32_t>(verts),
                  static_cast<uint32_t>(off0), res * res * res <= verts ? 1u : 0u};
    m.levelScale[l >> 2][static_cast<int>(l & 3)] = lv.at("scale").get<float>();
  }
  m.densityOff = glm::uvec4(matrixOffset(dm, 0, 64, 32), matrixOffset(dm, 1, 16, 64), 0, 0);
  m.colorOff = glm::uvec4(matrixOffset(cm, 0, 64, 32), matrixOffset(cm, 1, 64, 64),
                          matrixOffset(cm, 2, 16, 64), 0);
  // network.glsl copies the first 10240 floats (all MLP matrices) into shared memory.
  for (const auto* mlp : {&dm, &cm})
    for (const auto& mat : mlp->at("matrices"))
      require(mat.at("offset_floats").get<uint64_t>() + mat.at("count").get<uint64_t>() <= 10240,
              "MLP weights must lie in the first 10240 floats");
  for (uint32_t o : {m.densityOff.x, m.densityOff.y, m.colorOff.x, m.colorOff.y, m.colorOff.z})
    require(aligned4(o), "matrix offset is not a multiple of 4 floats");
  const std::string space = j.at("output").at("network_rgb_space").get<std::string>();
  require(space == "srgb" || space == "linear", "unknown network_rgb_space");
  m.flags = glm::uvec4(space == "srgb" ? 1u : 0u, 0, 0, 0);
  host = m;

  // The binary is little-endian float32, which is what the GPU reads on every target platform.
  const auto binPath = path.parent_path() / j.at("binary").get<std::string>();
  std::ifstream bf(binPath, std::ios::binary | std::ios::ate);
  if (!bf) throw std::runtime_error("cannot open " + binPath.string());
  const auto bytes = static_cast<uint64_t>(bf.tellg());
  require(bytes == nParams * 4, "binary has the wrong length");
  std::vector<char> blob(static_cast<size_t>(bytes));
  bf.seekg(0);
  bf.read(blob.data(), static_cast<std::streamsize>(blob.size()));
  // The SHA-256 in network.json is checked by tools/reference.py, which tools/check_network.py
  // runs against the same file; the GPU result is compared with that, so a corrupt file fails there.
  weights = createDeviceBuffer(ctx, blob.data(), bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
  meta = createDeviceBuffer(ctx, &m, sizeof(m), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);

  const VkDevice dev = ctx.device.device;
  VkDescriptorSetLayoutBinding b[2] = {
      {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
  VkDescriptorSetLayoutCreateInfo lci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  lci.bindingCount = 2;
  lci.pBindings = b;
  VK_CHECK(vkCreateDescriptorSetLayout(dev, &lci, nullptr, &setLayout));
  VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
                                {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}};
  VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpci.maxSets = 1;
  dpci.poolSizeCount = 2;
  dpci.pPoolSizes = ps;
  VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &pool));
  VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  dsai.descriptorPool = pool;
  dsai.descriptorSetCount = 1;
  dsai.pSetLayouts = &setLayout;
  VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &set));
  VkDescriptorBufferInfo bi[2] = {{weights.buffer, 0, VK_WHOLE_SIZE}, {meta.buffer, 0, VK_WHOLE_SIZE}};
  VkWriteDescriptorSet w[2]{};
  for (uint32_t i = 0; i < 2; ++i) {
    w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w[i].dstSet = set;
    w[i].dstBinding = i;
    w[i].descriptorCount = 1;
    w[i].descriptorType = i == 0 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    w[i].pBufferInfo = &bi[i];
  }
  vkUpdateDescriptorSets(dev, 2, w, 0, nullptr);
}

void Network::destroy(const Context& ctx) {
  const VkDevice dev = ctx.device.device;
  if (pool) vkDestroyDescriptorPool(dev, pool, nullptr);
  if (setLayout) vkDestroyDescriptorSetLayout(dev, setLayout, nullptr);
  pool = VK_NULL_HANDLE;
  setLayout = VK_NULL_HANDLE;
  if (weights.buffer) destroyBuffer(ctx, weights);
  if (meta.buffer) destroyBuffer(ctx, meta);
}
