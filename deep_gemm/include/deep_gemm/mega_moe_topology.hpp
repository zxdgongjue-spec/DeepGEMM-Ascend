#pragma once

#include <stdint.h>

// PR28: private MegaMoE topology.
// Other DeepGEMM operators retain common.hpp.

namespace deep_gemm::mega_moe::topo {

inline constexpr uint32_t aic = 32u;

inline constexpr uint32_t aiv = 2u * aic;

inline constexpr uint32_t domains = 2u;

inline constexpr uint32_t per_domain =
    aic / domains;

static_assert(aic == 28u || aic == 32u);

static_assert(aic % domains == 0u);

static_assert(per_domain * domains == aic);

static_assert(aiv == 2u * aic);

} // namespace deep_gemm::mega_moe::topo
