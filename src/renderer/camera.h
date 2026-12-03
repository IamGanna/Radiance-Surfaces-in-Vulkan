#pragma once
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <string>
#include <vector>

// Camera in NeRF world (Blender frame, +Z up). Convention of transforms_*.json: the pose is
// camera-to-world, the camera looks down its -Z and +Y is up. Orientation is a quaternion so
// "snap to test pose" is exact and free-fly cannot drift into roll.
struct Camera {
  glm::vec3 pos{0.f, -4.f, 0.f};
  glm::quat rot{1.f, 0.f, 0.f, 0.f};  // camera-to-world rotation
  float fovX = 0.6911112f;            // horizontal field of view, radians (camera_angle_x)
  float nearZ = 0.05f;
  float farZ = 20.f;  // test cameras sit about 4 units from the origin

  void setFromCameraToWorld(const glm::mat4& c2w);
  // dYaw turns about the world Z axis, dPitch about the camera's right axis; radians. Positive
  // dYaw turns left, positive dPitch looks up. Pitch is clamped to +-89 degrees of elevation.
  void look(float dYaw, float dPitch);
  // Camera space: +x right, +y up, -z forward.
  void move(const glm::vec3& cameraSpaceDelta);

  glm::vec3 forward() const { return rot * glm::vec3(0.f, 0.f, -1.f); }
  glm::mat4 view() const;
  // Vulkan clip space: y down, depth 0..1. `aspect` = width / height; fovX stays horizontal.
  glm::mat4 proj(float aspect) const;
};

struct TestPoses {
  float fovX = 0.f;
  std::vector<glm::mat4> cameraToWorld;
};

// Reads transforms_test.json (camera_angle_x and one 4x4 transform_matrix per frame).
bool loadTestPoses(const std::string& path, TestPoses& out, std::string& err);
