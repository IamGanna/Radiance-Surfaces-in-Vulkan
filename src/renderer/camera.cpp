#include "renderer/camera.h"

#include <glm/gtc/matrix_transform.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>

void Camera::setFromCameraToWorld(const glm::mat4& c2w) {
  pos = glm::vec3(c2w[3]);
  // Re-orthonormalise the 3x3 first: the JSON stores 6-8 digits, so it is only almost a rotation.
  glm::vec3 x = glm::normalize(glm::vec3(c2w[0]));
  glm::vec3 z = glm::normalize(glm::vec3(c2w[2]));
  glm::vec3 y = glm::normalize(glm::cross(z, x));
  x = glm::cross(y, z);
  rot = glm::normalize(glm::quat_cast(glm::mat3(x, y, z)));
}

void Camera::look(float dYaw, float dPitch) {
  // Yaw about the world up axis (premultiply), pitch about the camera's own right axis
  // (postmultiply). With zero roll to start with, this order never introduces roll.
  rot = glm::angleAxis(dYaw, glm::vec3(0.f, 0.f, 1.f)) * rot;
  const float limit = glm::radians(89.f);
  const float elevation = std::asin(std::clamp(forward().z, -1.f, 1.f));
  const float applied = std::clamp(elevation + dPitch, -limit, limit) - elevation;
  rot = rot * glm::angleAxis(applied, glm::vec3(1.f, 0.f, 0.f));
  rot = glm::normalize(rot);  // keep unit length against float drift
}

void Camera::move(const glm::vec3& d) { pos += rot * d; }

glm::mat4 Camera::view() const {
  return glm::mat4_cast(glm::conjugate(rot)) * glm::translate(glm::mat4(1.f), -pos);
}

glm::mat4 Camera::proj(float aspect) const {
  const float fovY = 2.f * std::atan(std::tan(fovX * 0.5f) / aspect);
  glm::mat4 p = glm::perspectiveRH_ZO(fovY, aspect, nearZ, farZ);
  p[1][1] *= -1.f;  // Vulkan's framebuffer y points down
  return p;
}

bool loadTestPoses(const std::string& path, TestPoses& out, std::string& err) {
  std::ifstream f(path);
  if (!f) {
    err = "cannot open " + path;
    return false;
  }
  try {
    const nlohmann::json j = nlohmann::json::parse(f);
    out.fovX = j.at("camera_angle_x").get<float>();
    out.cameraToWorld.clear();
    for (const auto& frame : j.at("frames")) {
      const auto& m = frame.at("transform_matrix");  // 4 rows of 4, row-major
      glm::mat4 c2w(1.f);
      for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) c2w[c][r] = m.at(r).at(c).get<float>();  // glm is column-major
      out.cameraToWorld.push_back(c2w);
    }
  } catch (const std::exception& e) {
    err = std::string("bad transforms file: ") + e.what();
    return false;
  }
  if (out.cameraToWorld.empty()) {
    err = "no frames in " + path;
    return false;
  }
  return true;
}
