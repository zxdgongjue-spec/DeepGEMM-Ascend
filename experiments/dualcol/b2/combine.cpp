#include <pybind11/pybind11.h>
#include <functional>
#include "jit/jit.hpp"

namespace {
using namespace deep_gemm;
std::function<void(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uint32_t)> launch;
void prepare(const std::string& root, const std::string& code) {
    if (launch) throw std::runtime_error("already initialized");
    init_jit("g6b2", root);
    const auto kernel = jit->compile("g6_combine", code);
    launch = [kernel](uintptr_t stream, uintptr_t y, uintptr_t idx,
                      uintptr_t out, uint32_t rows) {
        jit->launch(kernel, {.stream = reinterpret_cast<aclrtStream>(stream), .num_blocks = 64},
                    reinterpret_cast<void*>(y), reinterpret_cast<void*>(idx),
                    reinterpret_cast<void*>(out), rows);
    };
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("prepare", &prepare);
    m.def("_run", [](uintptr_t s, uintptr_t y, uintptr_t i, uintptr_t o, uint32_t n) {
        if (!launch || !y || !i || !o || !n || n > 65536)
            throw std::runtime_error("invalid G6 arguments");
        launch(s,y,i,o,n);
    });
}
