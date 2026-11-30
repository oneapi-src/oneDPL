// -*- C++ -*-
//===------------------------------------------------------===//
//
// Copyright (C) UXL Foundation Contributors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===------------------------------------------------------===//

// Checks of oneapi::dpl::__par_backend_hetero::__pfor_params, the vector size and the iterations per work-item of
// __parallel_for, for value types of any size. The smallest value type size was kept in 8 bits: a multiple of
// 256 bytes wrapped to 0 and did not compile, the other sizes above 255 bytes got too many iterations per work-item
// (#2936).

#include "support/test_config.h"

#include <oneapi/dpl/execution>
#include <oneapi/dpl/algorithm>

#include <cstddef> // for std::size_t
#include <cstdint> // for std::uint8_t, std::uint16_t

#include "support/utils.h"

#if TEST_DPCPP_BACKEND_PRESENT

namespace hetero = oneapi::dpl::__par_backend_hetero;

// A range with the given value type: __pfor_params needs only its value_type
template <typename T>
struct range_of
{
    using value_type = T;
};

// A trivially copyable value type of the given size
template <std::size_t Bytes>
struct sized_value
{
    std::uint8_t v[Bytes];
};

template <typename... Ts>
using params = hetero::__pfor_params<range_of<Ts>...>;

// Small fundamental types are vectorized; a work-item processes 16 bytes
static_assert(params<std::uint8_t>::__vector_size == 4 && params<std::uint8_t>::__iters_per_item == 4);
static_assert(params<std::uint16_t>::__vector_size == 2 && params<std::uint16_t>::__iters_per_item == 4);
static_assert(params<float>::__vector_size == 1 && params<float>::__iters_per_item == 4);
static_assert(params<double>::__vector_size == 1 && params<double>::__iters_per_item == 2);
static_assert(params<sized_value<8>>::__vector_size == 1 && params<sized_value<8>>::__iters_per_item == 2);

// The smallest value type of the ranges decides
static_assert(params<sized_value<300>, std::uint8_t>::__iters_per_item == 16);

// A value type of 16 bytes or more takes one iteration per work-item, whatever its size
template <std::size_t Bytes>
constexpr bool one_iteration_per_item =
    params<sized_value<Bytes>>::__vector_size == 1 && params<sized_value<Bytes>>::__iters_per_item == 1;

static_assert(one_iteration_per_item<16>);
static_assert(one_iteration_per_item<255>);
static_assert(one_iteration_per_item<256>);
static_assert(one_iteration_per_item<257>);
static_assert(one_iteration_per_item<258>);
static_assert(one_iteration_per_item<264>);
static_assert(one_iteration_per_item<272>);
static_assert(one_iteration_per_item<512>);
static_assert(one_iteration_per_item<65536>);

#endif // TEST_DPCPP_BACKEND_PRESENT

int
main()
{
    return TestUtils::done(TEST_DPCPP_BACKEND_PRESENT);
}
