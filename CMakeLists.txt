cmake_minimum_required(VERSION 3.24)
project(radiance_vk LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Debug)  # validation layers are on in Debug
endif()

find_package(Vulkan REQUIRED COMPONENTS glslc)

include(FetchContent)
set(FETCHCONTENT_QUIET OFF)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(VK_BOOTSTRAP_TEST OFF CACHE BOOL "" FORCE)

FetchContent_Declare(vk_bootstrap GIT_REPOSITORY https://github.com/charles-lunarg/vk-bootstrap.git GIT_TAG v1.4.357 GIT_SHALLOW ON)
FetchContent_Declare(volk GIT_REPOSITORY https://github.com/zeux/volk.git GIT_TAG vulkan-sdk-1.4.357.0 GIT_SHALLOW ON)
FetchContent_Declare(vma GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git GIT_TAG v3.3.0 GIT_SHALLOW ON)
FetchContent_Declare(glfw GIT_REPOSITORY https://github.com/glfw/glfw.git GIT_TAG 3.4 GIT_SHALLOW ON)
FetchContent_Declare(glm GIT_REPOSITORY https://github.com/g-truc/glm.git GIT_TAG 1.0.1 GIT_SHALLOW ON)
FetchContent_Declare(imgui GIT_REPOSITORY https://github.com/ocornut/imgui.git GIT_TAG v1.92.1 GIT_SHALLOW ON)
FetchContent_Declare(json GIT_REPOSITORY https://github.com/nlohmann/json.git GIT_TAG v3.11.3 GIT_SHALLOW ON)
# stb has no releases: pinned to a commit (header-only, MIT / public domain; only stb_image_write is used)
FetchContent_Declare(stb GIT_REPOSITORY https://github.com/nothings/stb.git GIT_TAG 6b5799bae8a1fe3792691ef4b72ae26434c3e799)
# xatlas has no releases: pinned to a commit (MIT). SOURCE_SUBDIR points at the source folder, which
# has no CMakeLists, so it is only downloaded and we build its one .cpp ourselves (no samples).
FetchContent_Declare(xatlas GIT_REPOSITORY https://github.com/jpcy/xatlas.git
                     GIT_TAG f700c7790aaa030e794b52ba7791a05c085faf0c SOURCE_SUBDIR source/xatlas)
FetchContent_MakeAvailable(vk_bootstrap volk vma glfw glm imgui json stb xatlas)
add_library(xatlas STATIC ${xatlas_SOURCE_DIR}/source/xatlas/xatlas.cpp)
target_include_directories(xatlas PUBLIC ${xatlas_SOURCE_DIR}/source/xatlas)

# Dear ImGui ships no CMake; build the core + GLFW/Vulkan backends, loading Vulkan through volk.
add_library(imgui STATIC
  ${imgui_SOURCE_DIR}/imgui.cpp ${imgui_SOURCE_DIR}/imgui_draw.cpp
  ${imgui_SOURCE_DIR}/imgui_tables.cpp ${imgui_SOURCE_DIR}/imgui_widgets.cpp
  ${imgui_SOURCE_DIR}/imgui_demo.cpp
  ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp)
target_include_directories(imgui PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
target_compile_definitions(imgui PUBLIC IMGUI_IMPL_VULKAN_USE_VOLK VK_NO_PROTOTYPES)
target_link_libraries(imgui PUBLIC glfw volk::volk_headers)

# --- shaders: GLSL -> SPIR-V, rebuilt when the source or any #include changes
file(GLOB SHADER_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/shaders/*.vert
     ${CMAKE_SOURCE_DIR}/shaders/*.frag ${CMAKE_SOURCE_DIR}/shaders/*.comp)
set(SHADER_OUT ${CMAKE_BINARY_DIR}/shaders)
set(SPIRV_FILES)
foreach(src ${SHADER_SOURCES})
  get_filename_component(name ${src} NAME)
  set(spv ${SHADER_OUT}/${name}.spv)
  add_custom_command(
    OUTPUT ${spv}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${SHADER_OUT}
    COMMAND Vulkan::glslc --target-env=vulkan1.3 -g -I ${CMAKE_SOURCE_DIR}/shaders/common
            -MD -MF ${spv}.d -o ${spv} ${src}
    DEPENDS ${src}
    DEPFILE ${spv}.d
    COMMENT "glslc ${name}")
  list(APPEND SPIRV_FILES ${spv})
endforeach()
add_custom_target(shaders ALL DEPENDS ${SPIRV_FILES})

# --- app
add_executable(app src/main.cpp src/core/context.cpp src/core/timestamps.cpp src/core/mesh.cpp
               src/core/impl.cpp src/renderer/gbuffer.cpp src/renderer/shading.cpp
               src/renderer/camera.cpp src/renderer/tonemap.cpp src/core/results.cpp
               src/network/network.cpp src/network/network_test.cpp src/baker/uv_atlas.cpp
               src/baker/baker.cpp)
target_include_directories(app PRIVATE src ${stb_SOURCE_DIR})
target_compile_definitions(app PRIVATE SHADER_DIR="${SHADER_OUT}/" GLFW_INCLUDE_NONE)
target_link_libraries(app PRIVATE vk-bootstrap::vk-bootstrap volk::volk_headers
                      GPUOpen::VulkanMemoryAllocator glfw glm::glm imgui nlohmann_json::nlohmann_json
                      xatlas)
add_dependencies(app shaders)
if(MSVC)
  target_compile_options(app PRIVATE /W4)
  set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT app)
endif()
