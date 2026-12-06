#pragma once
#include "core/context.h"

#include <string>

// app --test-network <network.json> <dir>: runs shaders/common/network.glsl (via
// shaders/network_test.comp) on <dir>/inputs.bin and writes <dir>/gpu_out.bin. Both files are raw
// float32; tools/check_network.py writes the first from the NumPy fixture and compares the second
// with the NumPy reference. Returns 0 on success, 1 on a load/IO error.
int runNetworkTest(Context& ctx, const std::string& networkJson, const std::string& dir);
