// -*- C++ -*-
//===-- reduce_by_segment_offsets.pass.cpp --------------------------------===//
//
// Copyright (C) Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// reduce_by_segment with variable-length segments defined by offsets,
// see rfcs/proposed/segmented_reduce/README.md

// On SPIR-V targets (Intel GPUs), the GPU kernels require a fixed sub-group size, so the code that reads the size at
// run time, which other GPUs run, is not exercised. Building with -D_ONEDPL_DETECT_SPIRV_COMPILATION=0 drops the
// requirement, the compiler picks the size, and the kernels read it: all the checks below must pass in that mode as
// well. To exercise the other size of the SPIR-V path, which is smaller for a device build without optimizations (a
// workaround of reduce-then-scan), build the device code with -O0. The flat path lays out its pieces for the largest
// supported sub-group size, whatever size the sub-groups take, so the checks place boundaries for that size and for the
// range of a work-group, which are the same in all the modes.

#include "support/test_config.h"

#include "oneapi/dpl/execution"
#include "oneapi/dpl/functional"
#include "oneapi/dpl/iterator"
#include "oneapi/dpl/numeric"

#include "support/reduce_serial_impl.h"
#include "support/utils.h"
#include "support/utils_device_copyable.h"

#if TEST_DPCPP_BACKEND_PRESENT
#    include "support/sycl_alloc_utils.h"
#    include "support/utils_sycl.h"
#endif

#include <algorithm>   // std::copy_n, std::fill, std::min, std::max
#include <cstddef>     // std::size_t, std::nullptr_t
#include <cstdint>     // std::int16_t, std::int64_t, std::uint8_t, std::uint16_t, std::uint32_t, std::uint64_t
#include <functional>  // std::plus, std::multiplies, std::bit_xor, std::logical_and
#include <iterator>    // std::back_inserter, std::distance, std::iterator_traits, std::random_access_iterator_tag
#include <limits>      // std::numeric_limits
#include <numeric>     // std::iota
#include <random>      // std::mt19937, std::uniform_int_distribution
#include <type_traits> // std::enable_if_t, std::is_signed_v
#include <utility>     // std::make_pair, std::pair
#include <vector>      // std::vector

static_assert(ONEDPL_HAS_SEGMENTED_ALGORITHMS >= 202611L);

using namespace TestUtils;

// The ways to split the input [0, n) into segments
enum class segments
{
    one,           // a single segment over the whole input
    unit,          // every element is a segment
    equal,         // segments of the same length, the last one crosses the end of the input
    mixed,         // segments of random lengths, an empty one, one of one element and a long one
    all_empty,     // only empty segments
    inner,         // the segments cover only the middle of the input
    out_of_bounds, // the segments cross the ends of the input or lie beyond them
};

// Returns the num_segments + 1 non-decreasing offsets of the segments
template <typename Offset>
std::vector<Offset>
make_offsets(segments kind, std::size_t size, std::mt19937& gen)
{
    const Offset n = size;
    std::vector<Offset> bounds{0};
    auto add = [&bounds](Offset length) { bounds.push_back(bounds.back() + length); };
    switch (kind)
    {
    case segments::one:
        add(n);
        break;
    case segments::unit:
        for (Offset i = 0; i < n; ++i)
            add(Offset{1});
        break;
    case segments::equal:
        while (bounds.back() < n)
            add(1 + n / 10);
        break;
    case segments::mixed:
    {
        // The long segment has three quarters of the input: every operation reduces a long segment
        std::uniform_int_distribution<std::int64_t> length(0, 2 + n / 32);
        auto add_random = [&](Offset end) {
            while (bounds.back() < end)
                add(std::min<Offset>(length(gen), end - bounds.back()));
        };
        add(Offset{0});
        add(std::min<Offset>(1, n));
        add_random(n / 8);
        add(std::min<Offset>(n * 3 / 4, n - bounds.back()));
        add_random(n);
        add(Offset{0});
        break;
    }
    case segments::all_empty:
        bounds.assign(5, n / 2);
        break;
    case segments::inner:
        bounds.assign(1, n / 4);
        while (bounds.back() < n - n / 4)
            add(std::min<Offset>(1 + n / 8, n - n / 4 - bounds.back()));
        break;
    case segments::out_of_bounds:
        // A negative first offset, if representable; the last offset is the largest representable one
        bounds = {std::is_signed_v<Offset> ? Offset(-3) : Offset(n / 4), Offset(n / 3), Offset(n / 2), Offset(n + 2),
                  Offset(n + 5), std::numeric_limits<Offset>::max()};
        break;
    }
    return bounds;
}

// The algorithm requires random access iterators, as the RFC does: the forward and bidirectional iterators that the
// test framework makes for the host policies are skipped
struct test_reduce_by_segment_offsets
{
    template <typename Policy, typename InputIt, typename... Args>
    std::enable_if_t<!is_base_of_iterator_category_v<std::random_access_iterator_tag, InputIt>>
    operator()(Policy&&, InputIt, Args&&...)
    {
    }

    template <typename Policy, typename InputIt, typename OutputIt, typename OffsetIt, typename SegmentNum,
              typename Init, typename BinaryOp, typename Out>
    std::enable_if_t<is_base_of_iterator_category_v<std::random_access_iterator_tag, InputIt>>
    operator()(Policy&& exec, InputIt first, InputIt last, OutputIt out_first, OutputIt out_last, OffsetIt offsets,
               SegmentNum num_segments, Init init, BinaryOp op, Out unwritten)
    {
        // The reference runs on copies of the input and the offsets
        const std::vector<typename std::iterator_traits<InputIt>::value_type> input(first, last);
        std::vector<typename std::iterator_traits<OffsetIt>::value_type> offsets_copy;
        if (num_segments > 0)
            std::copy_n(offsets, num_segments + 1, std::back_inserter(offsets_copy));
        std::vector<Out> expected(std::distance(out_first, out_last), unwritten);
        reduce_by_segment_offsets_serial(input.begin(), input.end(), offsets_copy.begin(), num_segments, init, op,
                                         expected.begin());

        auto res = oneapi::dpl::experimental::reduce_by_segment(std::forward<Policy>(exec), first, last, out_first, num_segments,
                                                                offsets, init, op);
        EXPECT_EQ_N(expected.begin(), out_first, expected.size(), "wrong result from reduce_by_segment with offsets");
        // The end of the results, which a non-positive number of segments leaves at the start
        EXPECT_EQ(num_segments > 0 ? out_first + num_segments : out_first, res,
                  "wrong iterator returned by reduce_by_segment with offsets");

        std::fill(out_first, out_last, unwritten);
    }
};

// Offsets which are not sorted give negatively sized segments: the results are unspecified, but the input
// must not be accessed out of its bounds
struct test_unordered_offsets
{
    template <typename Policy, typename InputIt, typename... Args>
    std::enable_if_t<!is_base_of_iterator_category_v<std::random_access_iterator_tag, InputIt>>
    operator()(Policy&&, InputIt, Args&&...)
    {
    }

    template <typename Policy, typename InputIt, typename OutputIt, typename OffsetIt, typename SegmentNum,
              typename Init, typename BinaryOp>
    std::enable_if_t<is_base_of_iterator_category_v<std::random_access_iterator_tag, InputIt>>
    operator()(Policy&& exec, InputIt first, InputIt last, OutputIt out_first, OutputIt /*out_last*/,
               OffsetIt offsets, SegmentNum num_segments, Init init, BinaryOp op)
    {
        auto res = oneapi::dpl::experimental::reduce_by_segment(std::forward<Policy>(exec), first, last, out_first, num_segments,
                                                                offsets, init, op);
        EXPECT_EQ(num_segments > 0 ? out_first + num_segments : out_first, res,
                  "wrong iterator returned by reduce_by_segment with unordered offsets");
    }
};

// The offsets of fixed-length segments computed on the fly, which emulates fixed-length segments as the RFC suggests
struct segment_begin
{
    std::int64_t length;

    std::int64_t
    operator()(std::int64_t segment) const
    {
        return segment * length;
    }
};

// An accumulator which only the operation makes from the input elements: the RFC requires the operation for every
// combination of the accumulator, the initial value and the input, but no conversion of an element
struct sum_acc
{
    std::int64_t value;

    sum_acc() = default;
    sum_acc(std::int64_t v, std::nullptr_t) : value(v) {}
    operator std::int64_t() const { return value; }
};

struct sum_acc_plus
{
    sum_acc
    operator()(sum_acc a, int b) const
    {
        return sum_acc(a.value + b, nullptr);
    }
    sum_acc
    operator()(int a, sum_acc b) const
    {
        return sum_acc(a + b.value, nullptr);
    }
    sum_acc
    operator()(int a, int b) const
    {
        return sum_acc(std::int64_t(a) + b, nullptr);
    }
    sum_acc
    operator()(sum_acc a, sum_acc b) const
    {
        return sum_acc(a.value + b.value, nullptr);
    }
};

// An accumulator which can be made from an input element, but with another meaning: bit_set(b) holds the bit pattern
// b, while the operation adds an element i as the bit i. As in std::reduce, a partial result must not start from an
// element converted to the accumulator type
struct bit_set
{
    std::uint64_t bits;

    bit_set() = default;
    bit_set(std::uint64_t b) : bits(b) {}
    operator std::uint64_t() const { return bits; }
};

struct bit_set_union
{
    static std::uint64_t
    bit(int i)
    {
        return std::uint64_t{1} << i;
    }
    bit_set
    operator()(bit_set a, int b) const
    {
        return bit_set(a.bits | bit(b));
    }
    bit_set
    operator()(int a, bit_set b) const
    {
        return bit_set(bit(a) | b.bits);
    }
    bit_set
    operator()(int a, int b) const
    {
        return bit_set(bit(a) | bit(b));
    }
    bit_set
    operator()(bit_set a, bit_set b) const
    {
        return bit_set(a.bits | b.bits);
    }
};

// An integer accumulator made from a floating-point initial value: an empty segment gets the initial value converted
// to the accumulator, so without its fraction
struct int_sum
{
    std::int64_t value;

    int_sum() = default;
    explicit int_sum(std::int64_t v) : value(v) {}
    int_sum(float f) : value(std::int64_t(f)) {}
    operator float() const { return float(value); }
};

struct int_sum_plus
{
    static std::int64_t
    get(int_sum a)
    {
        return a.value;
    }
    static std::int64_t
    get(float a)
    {
        return std::int64_t(a);
    }
    static std::int64_t
    get(int a)
    {
        return a;
    }
    template <typename A, typename B>
    int_sum
    operator()(A a, B b) const
    {
        return int_sum(get(a) + get(b));
    }
};

template <std::size_t CallNumber, typename T, typename Out, typename Offset, typename SegmentNum, typename Init,
          typename BinaryOp, typename Generator>
void
test_segments(Init init, BinaryOp op, Generator generator, Out unwritten)
{
    std::mt19937 gen(42);
    for (std::size_t n = 0; n <= max_n; n = n <= 16 ? n + 1 : std::size_t(3.1415 * n))
    {
        Sequence<T> in(n, generator);
        const std::vector<Offset> offsets = make_offsets<Offset>(segments::mixed, n, gen);
        const SegmentNum num_segments = offsets.size() - 1;
        Sequence<Out> out(num_segments, [unwritten](std::size_t) { return unwritten; });
        invoke_on_all_policies<CallNumber * 2>()(test_reduce_by_segment_offsets(), in.begin(), in.end(), out.begin(),
                                                 out.end(), offsets.begin(), num_segments, init, op, unwritten);

        // A non-positive number of segments: the output is not written
        invoke_on_all_policies<CallNumber * 2>()(test_reduce_by_segment_offsets(), in.begin(), in.end(), out.begin(),
                                                 out.end(), offsets.begin(), SegmentNum(0), init, op, unwritten);
        if constexpr (std::is_signed_v<SegmentNum>)
        {
            invoke_on_all_policies<CallNumber * 2>()(test_reduce_by_segment_offsets(), in.begin(), in.end(),
                                                     out.begin(), out.end(), offsets.begin(), SegmentNum(-1), init,
                                                     op, unwritten);
        }
    }

    // Read-only input
    const std::size_t n = 1000;
    Sequence<T> in(n, generator);
    const std::vector<Offset> offsets = make_offsets<Offset>(segments::mixed, n, gen);
    const SegmentNum num_segments = offsets.size() - 1;
    Sequence<Out> out(num_segments, [unwritten](std::size_t) { return unwritten; });
    invoke_on_all_policies<CallNumber * 2 + 1>()(test_reduce_by_segment_offsets(), in.cbegin(), in.cend(),
                                                 out.begin(), out.end(), offsets.begin(), num_segments, init, op,
                                                 unwritten);
}

// The segment distributions at the edges, with one operation and one type
template <std::size_t CallNumber>
void
test_edge_segment_distributions()
{
    std::mt19937 gen(42);
    for (std::size_t n = 0; n <= max_n; n = n <= 16 ? n + 1 : std::size_t(3.1415 * n))
    {
        Sequence<int> in(n, [](std::size_t i) { return int(i % 101) - 50; });
        for (segments kind : {segments::one, segments::unit, segments::equal, segments::all_empty})
        {
            const std::vector<int> offsets = make_offsets<int>(kind, n, gen);
            const int num_segments = offsets.size() - 1;
            Sequence<int> out(std::max(num_segments, 1), [](std::size_t) { return -1; });
            invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), in.begin(), in.end(), out.begin(),
                                                 out.end(), offsets.begin(), num_segments, 5, std::plus<int>{}, -1);
        }
    }
}

// Fixed-length segments, by offsets computed on the fly, which users can write themselves; the last two segments
// cross or lie beyond the end of the input
template <std::size_t CallNumber>
void
test_fixed_length_segments()
{
    for (std::size_t n = 0; n <= max_n; n = n <= 16 ? n + 1 : std::size_t(3.1415 * n))
    {
        Sequence<int> in(n, [](std::size_t i) { return int(i % 101) - 50; });
        for (std::int64_t length : {1, 7, 1000})
        {
            auto offsets = oneapi::dpl::make_transform_iterator(oneapi::dpl::counting_iterator<std::int64_t>(0),
                                                                segment_begin{length});
            const std::int64_t num_segments = n / length + 2;
            Sequence<int> out(num_segments, [](std::size_t) { return -1; });
            invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), in.begin(), in.end(), out.begin(),
                                                 out.end(), offsets, num_segments, 5, std::plus<int>{}, -1);
        }
    }
}

template <std::size_t CallNumber>
void
test_unordered()
{
    const std::size_t n = 100;
    Sequence<int> in(n, [](std::size_t i) { return int(i % 7); });
    const std::vector<int> offsets{50, 0, 200, -5, 30, 110, 1, 1, 99};
    Sequence<int> out(offsets.size() - 1);
    invoke_on_all_policies<CallNumber>()(test_unordered_offsets(), in.begin(), in.end(), out.begin(), out.end(),
                                         offsets.begin(), int(offsets.size() - 1), 0, std::plus<int>{});
}

// The segment length boundaries are based on the thresholds when the implementation selects different paths
template <std::size_t CallNumber>
void
test_boundaries()
{
    const std::int64_t lengths[] = {511, 512, 513, 4096, 4097, 16384, 16385, 32767, 32768, 32769, 49152, 49153};
    for (std::int64_t short_ones : {0, 42})
    {
        std::vector<std::int64_t> offsets{0};
        for (std::int64_t length : lengths)
        {
            offsets.push_back(offsets.back() + length);
            for (std::int64_t i = 0; i < short_ones; ++i)
                offsets.push_back(offsets.back() + 1);
        }
        const std::int64_t num_segments = offsets.size() - 1;
        Sequence<int> in(offsets.back(), [](std::size_t i) { return int(i % 101) - 50; });
        Sequence<std::int64_t> out(num_segments, [](std::size_t) { return -1; });
        invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), in.begin(), in.end(), out.begin(),
                                             out.end(), offsets.begin(), num_segments, std::int64_t{5},
                                             std::plus<std::int64_t>{}, std::int64_t{-1});
    }
}

#if TEST_DPCPP_BACKEND_PRESENT
// The geometry of the flat path for an input of n elements on the device of the test policy, and the largest sub-group
// size the device supports (32 if it lists none: the GPU paths are not taken then, nor on a device other than a GPU)
std::pair<oneapi::dpl::__par_backend_hetero::__segmented_reduce_flat_geometry, std::int64_t>
flat_geometry(std::size_t n)
{
    using oneapi::dpl::__par_backend_hetero::__segmented_reduce_flat_tuning;

    const sycl::queue q = TestUtils::get_dpcpp_test_policy().queue();
    oneapi::dpl::__par_backend_hetero::__segmented_reduce_sub_group_sizes sub_group_sizes = oneapi::dpl::__internal::__min_max_sub_group_size(q);
    if (sub_group_sizes.second == 0)
        sub_group_sizes = std::make_pair(std::uint32_t(32), std::uint32_t(32));
    return std::make_pair(__segmented_reduce_flat_tuning::__geometry(q, n, sub_group_sizes, __segmented_reduce_flat_tuning::__compute_max_work_group_size(q, sub_group_sizes)),
                          std::int64_t(sub_group_sizes.second));
}
#endif

// Segments at the boundaries of the pieces of the input that a sub-group takes on GPUs, and of the ranges of their
// work-groups, each of which gives the second kernel one head and one tail: many tiny and empty ones per work-item,
// ones ending exactly at the end of a work-item and of a piece, one of hundreds of thousands of elements, which crosses
// many work-groups and ends exactly at the end of one, empty segments between, one crossing several pieces up to the
// end of a piece, the first offset above zero and the last one below the end of the input. The size of the input and
// the number of segments are fixed first, so that the elements of a work-item and of a piece are those the device
// implementation picks for them on the device of the test policy
template <std::size_t CallNumber>
void
test_pieces()
{
    const std::int64_t n = 1016000;      // above the last offset for any work-group of up to 16384 elements, below 2^20
    const std::int64_t num_segments = 16108; // 16000 + 7 + 1 + 100 below: an average length below 64

    // The elements of a work-item, of a piece of a sub-group of 32 work-items and of a work-group of 256 work-items
    std::int64_t lane = 16, piece = 512, group = 4096;
#if TEST_DPCPP_BACKEND_PRESENT
    const auto [geometry, max_sub_group_size] = flat_geometry(std::size_t(n));
    lane = geometry.__inputs_per_item;
    piece = lane * max_sub_group_size;
    group = lane * geometry.__work_group_size;
    EXPECT_TRUE(!oneapi::dpl::__par_backend_hetero::__segmented_reduce_sub_group_tuning::__applies(std::size_t(n), std::size_t(num_segments)),
                "test_pieces takes the path of a sub-group per segment instead of the flat one");
    EXPECT_TRUE(!oneapi::dpl::__par_backend_hetero::__segmented_reduce_work_group_tuning::__applies(
                    TestUtils::get_dpcpp_test_policy().queue(), n, num_segments),
                "test_pieces takes the path of a work-group per segment instead of the flat one");
#endif

    std::vector<std::int64_t> offsets{37};
    auto add = [&offsets](std::int64_t length) { offsets.push_back(offsets.back() + length); };
    // The length up to the next multiple of unit, never zero: a whole unit when the last offset is one already, so the
    // segment is not empty and still ends exactly at a boundary
    auto to_boundary = [&offsets](std::int64_t unit) { return unit - offsets.back() % unit; };
    auto add_tiny = [&add](std::int64_t count) {
        for (std::int64_t i = 0; i < count; ++i)
            add(i % 4);
    };
    add_tiny(16000);
    add(to_boundary(lane));
    add(to_boundary(piece));
    // Crossing many work-groups and ending exactly at the end of one, as the first one begins at its start
    add(to_boundary(group) + 950000 / group * group);
    add(0);
    add(0);
    add(0);
    add(7);
    add(3 * piece + to_boundary(piece));
    add_tiny(100);
    EXPECT_EQ(num_segments, std::int64_t(offsets.size() - 1), "wrong number of segments in test_pieces");
    EXPECT_TRUE(offsets.back() < n, "the last offset of test_pieces is not below the end of the input");

    Sequence<int> in(n, [](std::size_t i) { return int(i % 101) - 50; });
    Sequence<std::int64_t> out(num_segments, [](std::size_t) { return -1; });
    invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), in.begin(), in.end(), out.begin(),
                                         out.end(), offsets.begin(), num_segments, std::int64_t{5},
                                         std::plus<std::int64_t>{}, std::int64_t{-1});
}

// Long runs of empty segments, which the flat path on GPUs skips by a search once a sub-group of them begins at one
// element: runs about the sub-group size and far longer, at the start of the input, at the start of a piece and of a
// work-group, inside a piece and at the end of the input, after a long segment or after tiny ones, and before a short
// segment
template <std::size_t CallNumber>
void
test_empty_runs()
{
#if PSTL_USE_DEBUG
    // A smaller input and the run lengths at the sub-group size only, for the time of the test in debug builds
    const std::int64_t n = 300000; // above the path of a work-group per segment
    const std::vector<std::int64_t> runs{32, 65};
#else
    const std::int64_t n = 1016000;
    const std::vector<std::int64_t> runs{31, 32, 33, 64, 65, 1000, 100000};
#endif
    // The elements of a piece of a sub-group of 32 work-items and of a work-group of 256 work-items
    std::int64_t piece = 512, group = 4096;
#if TEST_DPCPP_BACKEND_PRESENT
    const auto [geometry, max_sub_group_size] = flat_geometry(std::size_t(n));
    piece = geometry.__inputs_per_item * max_sub_group_size;
    group = geometry.__inputs_per_item * geometry.__work_group_size;
    EXPECT_TRUE(!oneapi::dpl::__par_backend_hetero::__segmented_reduce_work_group_tuning::__applies(
                    TestUtils::get_dpcpp_test_policy().queue(), n, n),
                "test_empty_runs takes the path of a work-group per segment instead of the flat one");
#endif

    Sequence<int> in(n, [](std::size_t i) { return int(i % 101) - 50; });
    for (std::int64_t run : runs)
    {
        for (std::int64_t at : {std::int64_t{0}, piece * 7, piece * 7 + 5, group, group + 1, n})
        {
            for (bool tiny_before : {false, true})
            {
                if (tiny_before && at < 3)
                    continue;

                std::vector<std::int64_t> offsets{0};
                auto add = [&offsets](std::int64_t length) { offsets.push_back(offsets.back() + length); };
                add(at - (tiny_before ? 3 : 0));
                if (tiny_before)
                {
                    add(1);
                    add(2);
                }
                for (std::int64_t i = 0; i < run; ++i)
                    add(0);
                if (at < n)
                {
                    add(3);
                    add(n - offsets.back());
                }
                EXPECT_EQ(n, offsets.back(), "the last offset of test_empty_runs is not the end of the input");

                const std::int64_t num_segments = std::int64_t(offsets.size() - 1);
                Sequence<std::int64_t> out(num_segments, [](std::size_t) { return -1; });
                invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), in.begin(), in.end(), out.begin(),
                                                     out.end(), offsets.begin(), num_segments, std::int64_t{5},
                                                     std::plus<std::int64_t>{}, std::int64_t{-1});
            }
        }
    }
}

// Many segments of a small input, which the GPU path of a sub-group per segment takes: lengths around and below the
// sub-group size, not multiples of it, empty segments among them, one segment longer than the average, the first
// offset above zero and the last one below the end of the input
template <std::size_t CallNumber>
void
test_sub_group_per_segment()
{
    const std::vector<std::int64_t> lengths{0, 1, 2, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 255, 300, 0, 17};
    std::vector<std::int64_t> offsets{11};
    for (std::size_t i = 0; i < 600; ++i)
        offsets.push_back(offsets.back() + lengths[i % lengths.size()]);
    offsets.push_back(offsets.back() + 5000);
    const std::int64_t num_segments = std::int64_t(offsets.size() - 1);
    const std::int64_t n = offsets.back() + 23;
#if TEST_DPCPP_BACKEND_PRESENT
    EXPECT_TRUE(oneapi::dpl::__par_backend_hetero::__segmented_reduce_sub_group_tuning::__applies(std::size_t(n), std::size_t(num_segments)),
                "test_sub_group_per_segment does not take the path of a sub-group per segment");
#endif

    Sequence<int> in(std::size_t(n), [](std::size_t i) { return int(i % 101) - 50; });
    Sequence<std::int64_t> out(std::size_t(num_segments), [](std::size_t) { return -1; });
    invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), in.begin(), in.end(), out.begin(),
                                         out.end(), offsets.begin(), num_segments, std::int64_t{5},
                                         std::plus<std::int64_t>{}, std::int64_t{-1});
}

// Few long segments, which the GPU path of a work-group per segment takes in its large work-groups: one segment up to
// the bound of that path, a few uneven ones with an empty one among them, and lengths not multiples of the
// work-group size
template <std::size_t CallNumber>
void
test_few_long_segments()
{
    const std::vector<std::vector<std::int64_t>> cases{{65536}, {20000, 0, 7, 13001}, {5000, 6000, 7000, 8000, 9001}};
    for (const std::vector<std::int64_t>& lengths : cases)
    {
        std::vector<std::int64_t> offsets{0};
        for (std::int64_t length : lengths)
            offsets.push_back(offsets.back() + length);
        const std::int64_t num_segments = std::int64_t(offsets.size() - 1);
        const std::int64_t n = offsets.back();
#if TEST_DPCPP_BACKEND_PRESENT
        EXPECT_TRUE(oneapi::dpl::__par_backend_hetero::__segmented_reduce_work_group_tuning::__applies(
                        TestUtils::get_dpcpp_test_policy().queue(), std::size_t(n), std::size_t(num_segments)),
                    "test_few_long_segments does not take the path of a work-group per segment");
#endif

        Sequence<int> in(std::size_t(n), [](std::size_t i) { return int(i % 101) - 50; });
        Sequence<std::int64_t> out(std::size_t(num_segments), [](std::size_t) { return -1; });
        invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), in.begin(), in.end(), out.begin(),
                                             out.end(), offsets.begin(), num_segments, std::int64_t{5},
                                             std::plus<std::int64_t>{}, std::int64_t{-1});
    }
}

// The GPU path that the dispatch takes for the segments of a test
enum class per_segment_path
{
    sub_group,  // a sub-group per segment
    work_group, // a work-group per segment
    flat        // pieces of the input independent of the segments
};

#if TEST_DPCPP_BACKEND_PRESENT
class KernelNameForcedWorkGroup;

// A work-group per segment for every input and no sub-group per segment, whatever the device: the guarded work-group
// kernels then run on every GPU, not only where the dispatch takes them
struct forced_work_group_tuning : oneapi::dpl::__par_backend_hetero::__segmented_reduce_work_group_tuning
{
    static bool
    __applies(const sycl::queue&, std::size_t, std::size_t)
    {
        return true;
    }
};
struct no_sub_group_tuning : oneapi::dpl::__par_backend_hetero::__segmented_reduce_sub_group_tuning
{
    static bool
    __applies(std::size_t, std::size_t)
    {
        return false;
    }
};

// The segments of in by a forced work-group per segment on the device of the test policy
template <std::size_t CallNumber>
std::vector<std::int64_t>
reduce_by_forced_work_group(std::vector<int> in, std::vector<std::int64_t> offsets, std::int64_t init)
{
    namespace h = oneapi::dpl::__par_backend_hetero;
    using ForcedKernelName = TestUtils::unique_kernel_name<KernelNameForcedWorkGroup, CallNumber>;

    auto policy = CLONE_TEST_POLICY_NAME(TestUtils::get_dpcpp_test_policy(), ForcedKernelName);
    sycl::queue q = policy.queue();
    const std::size_t num_segments = offsets.size() - 1;
    TestUtils::usm_data_transfer<sycl::usm::alloc::device, int> in_usm(q, in.begin(), in.end());
    TestUtils::usm_data_transfer<sycl::usm::alloc::device, std::int64_t> offsets_usm(q, offsets.begin(), offsets.end());
    TestUtils::usm_data_transfer<sycl::usm::alloc::device, std::int64_t> out_usm(q, num_segments);
    {
        auto in_keep = oneapi::dpl::__ranges::__get_sycl_range<h::access_mode::read>();
        auto in_rng = in_keep(in_usm.get_data(), in_usm.get_data() + in.size());
        auto offsets_keep = oneapi::dpl::__ranges::__get_sycl_range<h::access_mode::read>();
        auto offsets_rng = offsets_keep(offsets_usm.get_data(), offsets_usm.get_data() + offsets.size());
        auto out_keep = oneapi::dpl::__ranges::__get_sycl_range<h::access_mode::write>();
        auto out_rng = out_keep(out_usm.get_data(), out_usm.get_data() + num_segments);
        h::__parallel_reduce_by_segment_offsets<std::int64_t, h::__segmented_reduce_chunk_tuning,
                                                h::__segmented_reduce_flat_tuning, forced_work_group_tuning,
                                                no_sub_group_tuning>{}(
            oneapi::dpl::__internal::__device_backend_tag{}, policy, in_rng.all_view(), offsets_rng.all_view(),
            out_rng.all_view(), std::int64_t(in.size()), std::int64_t(num_segments), init, std::plus<std::int64_t>{});
    }
    std::vector<std::int64_t> out(num_segments);
    out_usm.retrieve_data(out.begin());
    return out;
}
#endif // TEST_DPCPP_BACKEND_PRESENT

// Segments of the given lengths, the first offset at first_offset, tail elements after the last segment: checks the
// path of the GPU dispatch, if any, then compares with the serial result
template <std::size_t CallNumber>
void
test_segment_lengths(const std::vector<std::int64_t>& lengths, std::int64_t first_offset, std::int64_t tail,
                     [[maybe_unused]] per_segment_path expected_path)
{
    std::vector<std::int64_t> offsets{first_offset};
    for (std::int64_t length : lengths)
        offsets.push_back(offsets.back() + length);
    const std::int64_t num_segments = std::int64_t(offsets.size() - 1);
    const std::int64_t n = offsets.back() + tail;
#if TEST_DPCPP_BACKEND_PRESENT
    // Only a GPU takes these paths. Whether a work-group per segment takes a guarded input depends on the cores and
    // hardware threads of the device, so that choice is checked only for the other inputs
    using work_group_tuning = oneapi::dpl::__par_backend_hetero::__segmented_reduce_work_group_tuning;

    const sycl::queue q = TestUtils::get_dpcpp_test_policy().queue();
    const bool gpu_paths = q.get_device().is_gpu() && oneapi::dpl::__internal::__min_max_sub_group_size(q).second != 0;
    if (gpu_paths)
    {
        const bool sub_group = oneapi::dpl::__par_backend_hetero::__segmented_reduce_sub_group_tuning::__applies(
            std::size_t(n), std::size_t(num_segments));
        const bool work_group = work_group_tuning::__applies(q, std::size_t(n), std::size_t(num_segments));
        const bool device_independent =
            std::size_t(n) <= work_group_tuning::__max_input_size || std::size_t(n) > work_group_tuning::__max_guarded_input_size;
        EXPECT_TRUE(sub_group == (expected_path == per_segment_path::sub_group) &&
                        (sub_group || !device_independent || work_group == (expected_path == per_segment_path::work_group)),
                    "test_segment_lengths does not take the expected GPU path");
    }
#endif

    Sequence<int> in(std::size_t(n), [](std::size_t i) { return int(i % 101) - 50; });
    Sequence<std::int64_t> out(std::size_t(num_segments), [](std::size_t) { return -1; });
    invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), in.begin(), in.end(), out.begin(),
                                         out.end(), offsets.begin(), num_segments, std::int64_t{5},
                                         std::plus<std::int64_t>{}, std::int64_t{-1});

#if TEST_DPCPP_BACKEND_PRESENT
    if (gpu_paths && expected_path == per_segment_path::work_group)
    {
        const std::vector<int> in_host(in.begin(), in.end());
        std::vector<std::int64_t> expected(num_segments);
        reduce_by_segment_offsets_serial(in_host.begin(), in_host.end(), offsets.begin(), num_segments, std::int64_t{5},
                                         std::plus<std::int64_t>{}, expected.begin());
        const std::vector<std::int64_t> result = reduce_by_forced_work_group<CallNumber>(in_host, offsets, std::int64_t{5});
        EXPECT_EQ_N(expected.begin(), result.begin(), std::size_t(num_segments),
                    "wrong result from a forced work-group per segment");
    }
#endif
}

// Segments of one length (a unit) up to a total of n elements, the last one shorter; long_length of the first one, if not
// zero, takes the elements of the units after it
std::vector<std::int64_t>
make_unit_lengths(std::int64_t n, std::int64_t unit, std::int64_t long_length)
{
    std::vector<std::int64_t> lengths;
    std::int64_t rest = n;
    if (long_length > 0)
    {
        lengths.push_back(long_length);
        rest -= long_length;
    }
    for (; rest >= unit; rest -= unit)
        lengths.push_back(unit);
    if (rest > 0)
        lengths.push_back(rest);
    return lengths;
}

// Inputs above the small ones, which the GPU paths of a sub-group and of a work-group per segment take only with a
// guard: a segment longer than the cap of the path is left to the flat path, which then reduces all. The segments of
// the other lengths are around the sub-group size, empty ones among them. A long segment at the cap of its path, just
// above it and far above it, at the start and at the end of the input
template <std::size_t CallNumber>
void
test_guarded_per_segment()
{
    // Many segments of tens to hundreds of elements, 2000 of them in some 440000 elements
    const std::vector<std::int64_t> short_lengths{0, 1, 63, 64, 100, 200, 500, 1000, 33};
    std::vector<std::int64_t> sub_group_lengths;
    for (std::size_t i = 0; i < 2000; ++i)
        sub_group_lengths.push_back(short_lengths[i % short_lengths.size()]);

    // Some hundred segments of about a thousand elements: 300 of them in some 280000 elements, so that a work-group per
    // segment takes them also with one long segment among them (an average of at most a few thousand elements, few
    // segments per GPU core, at most some 600000 elements)
    const std::vector<std::int64_t> long_lengths{1000, 1500, 0, 800, 1200, 999, 1001};
    std::vector<std::int64_t> work_group_lengths;
    for (std::size_t i = 0; i < 300; ++i)
        work_group_lengths.push_back(long_lengths[i % long_lengths.size()]);

    // All segments below the caps
    test_segment_lengths<CallNumber>(sub_group_lengths, 11, 23, per_segment_path::sub_group);
    test_segment_lengths<CallNumber>(work_group_lengths, 11, 23, per_segment_path::work_group);

    // One long segment: the sub-group cap is 2^15 elements, the work-group cap 2^17
    for (bool at_start : {true, false})
    {
        for (std::int64_t length : {std::int64_t(1) << 15, (std::int64_t(1) << 15) + 1, std::int64_t(100000)})
        {
            std::vector<std::int64_t> lengths = sub_group_lengths;
            lengths.insert(at_start ? lengths.begin() : lengths.end(), length);
            test_segment_lengths<CallNumber>(lengths, 11, 23, per_segment_path::sub_group);
        }
        for (std::int64_t length : {std::int64_t(1) << 17, (std::int64_t(1) << 17) + 1, std::int64_t(300000)})
        {
            std::vector<std::int64_t> lengths = work_group_lengths;
            lengths.insert(at_start ? lengths.begin() : lengths.end(), length);
            test_segment_lengths<CallNumber>(lengths, 11, 23, per_segment_path::work_group);
        }
    }
}

// The upper bound of the guarded inputs, 2^23 elements, and one element above it, which the flat path takes: segments of
// 256 elements for the sub-group path, also with a segment above its cap (the work-group path takes no input that large)
template <std::size_t CallNumber>
void
test_guarded_input_bound()
{
    const std::int64_t bound = std::int64_t(1) << 23;
    for (std::int64_t n : {bound, bound + 1})
    {
        const bool guarded = n == bound;
        for (std::int64_t long_length : {std::int64_t(0), std::int64_t(40000)})
        {
            test_segment_lengths<CallNumber>(make_unit_lengths(n, 256, long_length), 0, 0,
                                             guarded ? per_segment_path::sub_group : per_segment_path::flat);
        }
    }
}

// The input is the middle of a larger sequence, whose other elements are poison: a read out of the bounds of the input
// changes a result
constexpr std::size_t guard_length = 1000;
constexpr int poison = 1000000;

template <std::size_t CallNumber>
void
test_input_bounds()
{
    std::mt19937 gen(42);
    for (std::size_t n : {1, 1000, 50000})
    {
        Sequence<int> guarded(n + 2 * guard_length, [n](std::size_t i) {
            return i < guard_length || i >= guard_length + n ? poison : int(i % 101) - 50;
        });
        for (segments kind : {segments::mixed, segments::inner, segments::out_of_bounds})
        {
            const std::vector<std::int64_t> offsets = make_offsets<std::int64_t>(kind, n, gen);
            const std::int64_t num_segments = offsets.size() - 1;
            Sequence<std::int64_t> out(std::max<std::size_t>(num_segments, 1), [](std::size_t) { return -1; });
            invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), guarded.begin() + guard_length,
                                                 guarded.begin() + guard_length + n, out.begin(), out.end(),
                                                 offsets.begin(), num_segments, std::int64_t{5},
                                                 std::plus<std::int64_t>{}, std::int64_t{-1});
        }
    }
}

#if TEST_DPCPP_BACKEND_PRESENT
// USM pointers and sycl::buffer iterators: the tests with host iterators above do not reach them
template <sycl::usm::alloc alloc_type, typename KernelName>
void
test_usm()
{
    using NewKernelName = TestUtils::unique_kernel_name<KernelName, TestUtils::uniq_kernel_index<alloc_type>()>;

    auto policy = TestUtils::get_dpcpp_test_policy();
    sycl::queue q = policy.queue();
    const std::size_t n = 20000; // some segments are long, beyond the chunk length of the device implementation
    std::mt19937 gen(42);
    // The input is guarded by poison on both sides, as in test_input_bounds
    std::vector<int> in(n + 2 * guard_length, poison);
    std::iota(in.begin() + guard_length, in.begin() + guard_length + n, -500);
    for (segments kind : {segments::mixed, segments::all_empty})
    {
        std::vector<int> offsets = make_offsets<int>(kind, n, gen);
        const int num_segments = offsets.size() - 1;
        std::vector<int> expected(num_segments), result(num_segments);
        reduce_by_segment_offsets_serial(in.begin() + guard_length, in.begin() + guard_length + n, offsets.begin(),
                                         num_segments, 5, std::plus<int>{}, expected.begin());

        TestUtils::usm_data_transfer<alloc_type, int> in_usm(q, in.begin(), in.end());
        TestUtils::usm_data_transfer<alloc_type, int> offsets_usm(q, offsets.begin(), offsets.end());
        TestUtils::usm_data_transfer<alloc_type, int> out_usm(q, num_segments);
        auto res = oneapi::dpl::experimental::reduce_by_segment(CLONE_TEST_POLICY_NAME(policy, NewKernelName),
                                                                in_usm.get_data() + guard_length,
                                                                in_usm.get_data() + guard_length + n, out_usm.get_data(),
                                                                num_segments, offsets_usm.get_data(), 5, std::plus<int>{});
        EXPECT_EQ(out_usm.get_data() + num_segments, res, "wrong iterator returned by reduce_by_segment with USM");
        out_usm.retrieve_data(result.begin());
        EXPECT_EQ_N(expected.begin(), result.begin(), num_segments, "wrong result from reduce_by_segment with USM");
    }
}

// USM pointers with segments of the lengths around those that the vector loads of the device implementation take,
// from unaligned positions, so that the head and the tail of the vectors are reached: lengths 0..7, 31..33, 35..40,
// 63..65, 127..129 and 250..257, the first offset odd; for elements of 4 and of 8 bytes, whose vectors differ
template <sycl::usm::alloc alloc_type, typename T, typename KernelName>
void
test_usm_vector_edges()
{
    using NewKernelName =
        TestUtils::unique_kernel_name<KernelName, TestUtils::uniq_kernel_index<alloc_type>() + 2 * sizeof(T)>;

    auto policy = TestUtils::get_dpcpp_test_policy();
    sycl::queue q = policy.queue();
    const std::vector<int> lengths{0,  1,  2,  3,  4,   5,   6,   7,   31,  32,  33,  35,  36,  37,  38,  39, 40,
                                   63, 64, 65, 127, 128, 129, 250, 251, 252, 253, 254, 255, 256, 257};
    std::vector<int> offsets{3};
    for (int round = 0; round < 3; ++round)
        for (int length : lengths)
            offsets.push_back(offsets.back() + length + round);
    const int num_segments = offsets.size() - 1;
    const std::size_t n = offsets.back() + 5;
    std::vector<T> in(n + 2 * guard_length, poison);
    for (std::size_t i = 0; i < n; ++i)
        in[guard_length + i] = int(i % 13) - 6;
    std::vector<T> expected(num_segments), result(num_segments);
    reduce_by_segment_offsets_serial(in.begin() + guard_length, in.begin() + guard_length + n, offsets.begin(),
                                     num_segments, T(5), std::plus<T>{}, expected.begin());

    TestUtils::usm_data_transfer<alloc_type, T> in_usm(q, in.begin(), in.end());
    TestUtils::usm_data_transfer<alloc_type, int> offsets_usm(q, offsets.begin(), offsets.end());
    TestUtils::usm_data_transfer<alloc_type, T> out_usm(q, num_segments);
    auto res = oneapi::dpl::experimental::reduce_by_segment(CLONE_TEST_POLICY_NAME(policy, NewKernelName),
                                                            in_usm.get_data() + guard_length, in_usm.get_data() + guard_length + n,
                                                            out_usm.get_data(), num_segments, offsets_usm.get_data(), T(5),
                                                            std::plus<T>{});
    EXPECT_EQ(out_usm.get_data() + num_segments, res,
              "wrong iterator returned by reduce_by_segment with USM at the vector edges");
    out_usm.retrieve_data(result.begin());
    EXPECT_EQ_N(expected.begin(), result.begin(), num_segments,
                "wrong result from reduce_by_segment with USM at the vector edges");
}

template <typename KernelName>
void
test_buffer()
{
    auto policy = TestUtils::get_dpcpp_test_policy();
    const std::size_t n = 20000; // some segments are long, beyond the chunk length of the device implementation
    std::mt19937 gen(42);
    // The input is guarded by poison on both sides, as in test_input_bounds
    std::vector<int> in(n + 2 * guard_length, poison);
    std::iota(in.begin() + guard_length, in.begin() + guard_length + n, -500);
    for (segments kind : {segments::mixed, segments::all_empty})
    {
        std::vector<int> offsets = make_offsets<int>(kind, n, gen);
        const int num_segments = offsets.size() - 1;
        std::vector<int> expected(num_segments), result(num_segments, -1);
        reduce_by_segment_offsets_serial(in.begin() + guard_length, in.begin() + guard_length + n, offsets.begin(),
                                         num_segments, 5, std::plus<int>{}, expected.begin());
        {
            sycl::buffer<int> in_buf(in.data(), in.size());
            sycl::buffer<int> offsets_buf(offsets.data(), offsets.size());
            sycl::buffer<int> out_buf(result.data(), result.size());
            auto res = oneapi::dpl::experimental::reduce_by_segment(CLONE_TEST_POLICY_NAME(policy, KernelName),
                                                                    oneapi::dpl::begin(in_buf) + guard_length,
                                                                    oneapi::dpl::begin(in_buf) + guard_length + n,
                                                                    oneapi::dpl::begin(out_buf), num_segments,
                                                                    oneapi::dpl::begin(offsets_buf), 5, std::plus<int>{});
            EXPECT_EQ(oneapi::dpl::begin(out_buf) + num_segments, res,
                      "wrong iterator returned by reduce_by_segment with sycl::buffer");
        }
        EXPECT_EQ_N(expected.begin(), result.begin(), num_segments,
                    "wrong result from reduce_by_segment with sycl::buffer");
    }
}

// On a GPU with arithmetic types, the elements are converted to the accumulator type before the operation, also where
// two elements are reduced first: a 64-bit sum of 32-bit values near the maximum does not wrap, and a double sum of
// float values does not round. The other implementations may reduce two elements in the input type, as std::reduce may.
// A long segment in the work-group per segment path (n = 10000) and pieces in the other path (n = 2^20); through USM
// pointers (vector loads) and a sycl::buffer (element loads)
template <typename KernelName, typename T, typename Acc>
void
test_accumulator_type_first(Acc init, T big, T small)
{
    using BufferKernelName = TestUtils::unique_kernel_name<KernelName, 1>;

    auto policy = TestUtils::get_dpcpp_test_policy();
    sycl::queue q = policy.queue();
    const sycl::device device = q.get_device();
    if (!device.is_gpu() || oneapi::dpl::__internal::__min_max_sub_group_size(q).second == 0)
        return;

    std::mt19937 gen(42);
    for (std::size_t n : {std::size_t(10000), std::size_t(1) << 20})
    {
        std::vector<T> in(n);
        for (std::size_t i = 0; i < n; ++i)
            in[i] = (i * 7919) % 3 == 0 ? small : big;
        for (segments kind : {segments::one, segments::equal, segments::mixed})
        {
            std::vector<int> offsets = make_offsets<int>(kind, n, gen);
            const int num_segments = offsets.size() - 1;
            std::vector<Acc> expected(num_segments), result(num_segments);
            reduce_by_segment_offsets_serial(in.begin(), in.end(), offsets.begin(), num_segments, init, std::plus<>{},
                                             expected.begin());

            TestUtils::usm_data_transfer<sycl::usm::alloc::device, T> in_usm(q, in.begin(), in.end());
            TestUtils::usm_data_transfer<sycl::usm::alloc::device, int> offsets_usm(q, offsets.begin(), offsets.end());
            TestUtils::usm_data_transfer<sycl::usm::alloc::device, Acc> out_usm(q, num_segments);
            oneapi::dpl::experimental::reduce_by_segment(CLONE_TEST_POLICY_NAME(policy, KernelName), in_usm.get_data(),
                                                         in_usm.get_data() + n, out_usm.get_data(), num_segments,
                                                         offsets_usm.get_data(), init, std::plus<>{});
            out_usm.retrieve_data(result.begin());
            EXPECT_EQ_N(expected.begin(), result.begin(), num_segments,
                        "wrong result from reduce_by_segment with USM and a wider accumulator");

            std::fill(result.begin(), result.end(), Acc{});
            {
                sycl::buffer<T> in_buf(in.data(), in.size());
                sycl::buffer<int> offsets_buf(offsets.data(), offsets.size());
                sycl::buffer<Acc> out_buf(result.data(), result.size());
                oneapi::dpl::experimental::reduce_by_segment(
                    CLONE_TEST_POLICY_NAME(policy, BufferKernelName),
                    oneapi::dpl::begin(in_buf), oneapi::dpl::end(in_buf), oneapi::dpl::begin(out_buf), num_segments,
                    oneapi::dpl::begin(offsets_buf), init, std::plus<>{});
            }
            EXPECT_EQ_N(expected.begin(), result.begin(), num_segments,
                        "wrong result from reduce_by_segment with sycl::buffer and a wider accumulator");
        }
    }
}

class KernelNameUSM;
class KernelNameBuffer;
class KernelNameCounting;
class KernelNameNarrowCounting;
class KernelNameUSMVectorEdges;
class KernelNameSmallTypes;
class KernelNameAccumulator64;
class KernelNameAccumulatorDouble;
#endif // TEST_DPCPP_BACKEND_PRESENT

// Counting iterators help cover input with specific difference types.
void
test_counting_input()
{
    std::vector<int> offsets{0};
    for (int length : {100000, 70000})
    {
        offsets.push_back(offsets.back() + length);
        for (int i = 0; i < 500; ++i)
            offsets.push_back(offsets.back() + 1 + i % 3);
    }
    const int num_segments = offsets.size() - 1;
    const oneapi::dpl::counting_iterator<int> first(0);
    std::vector<std::int64_t> out(num_segments, -1);
    test_reduce_by_segment_offsets()(oneapi::dpl::execution::par_unseq, first, first + offsets.back(), out.begin(),
                                     out.end(), offsets.begin(), num_segments, std::int64_t{5},
                                     std::plus<std::int64_t>{}, std::int64_t{-1});
#if TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE
    std::fill(out.begin(), out.end(), -1);
    auto policy = TestUtils::get_dpcpp_test_policy();
    test_reduce_by_segment_offsets()(CLONE_TEST_POLICY_NAME(policy, KernelNameCounting),
                                     first, first + offsets.back(), out.begin(), out.end(), offsets.begin(),
                                     num_segments, std::int64_t{5}, std::plus<std::int64_t>{}, std::int64_t{-1});
#endif // TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE
}

// More segments than a 16-bit difference type can count
void
test_narrow_counting_input()
{
    const int n = 1000, num_segments = 40000;
    std::vector<int> offsets(num_segments + 1, n);
    offsets[0] = 0;
    const oneapi::dpl::counting_iterator<std::int16_t> first(0);
    std::vector<std::int64_t> out(num_segments, -1);
    test_reduce_by_segment_offsets()(oneapi::dpl::execution::par_unseq, first, first + n, out.begin(), out.end(),
                                     offsets.begin(), num_segments, std::int64_t{5}, std::plus<std::int64_t>{},
                                     std::int64_t{-1});
#if TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE
    std::fill(out.begin(), out.end(), -1);
    auto policy = TestUtils::get_dpcpp_test_policy();
    test_reduce_by_segment_offsets()(CLONE_TEST_POLICY_NAME(policy, KernelNameNarrowCounting), first, first + n,
                                     out.begin(), out.end(), offsets.begin(), num_segments, std::int64_t{5},
                                     std::plus<std::int64_t>{}, std::int64_t{-1});
#endif // TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE
}

// 8-bit values, accumulator and results, and enough segments for the kernels of __parallel_for which would vectorize
// over 8-bit values: the bricks of a device reduce whole segments or chunks and must not be vectorized
void
test_small_types()
{
    // Short segments, so that they are reduced one per work-item, and one long segment, so that the partial results of
    // its chunks are combined, one work-item per segment again; it is at an odd index, which a vectorized combination
    // would skip
    const std::size_t num_segments = 1 << 19;
    std::mt19937 gen(42);
    std::uniform_int_distribution<std::int64_t> length(0, 16);
    std::vector<std::int64_t> offsets(num_segments + 1, 0);
    for (std::size_t i = 0; i < num_segments; ++i)
        offsets[i + 1] = offsets[i] + (i == num_segments / 2 + 1 ? 100000 : length(gen));
    std::vector<std::uint8_t> in(offsets.back());
    for (std::size_t i = 0; i < in.size(); ++i)
        in[i] = i * 7919 % 251;
    std::vector<std::uint8_t> out(num_segments, 0xFF);
    // The number of segments of the signed difference type of the offsets, as a size_t one is converted to index them
    const std::int64_t m = num_segments;
    test_reduce_by_segment_offsets()(oneapi::dpl::execution::par_unseq, in.begin(), in.end(), out.begin(), out.end(),
                                     offsets.begin(), m, std::uint8_t{5}, std::bit_xor<std::uint8_t>{},
                                     std::uint8_t{0xFF});
#if TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE
    auto policy = TestUtils::get_dpcpp_test_policy();
    test_reduce_by_segment_offsets()(CLONE_TEST_POLICY_NAME(policy, KernelNameSmallTypes), in.begin(), in.end(),
                                     out.begin(), out.end(), offsets.begin(), m, std::uint8_t{5},
                                     std::bit_xor<std::uint8_t>{}, std::uint8_t{0xFF});
#endif // TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE
}

int
main()
{
#if ONEDPL_FPGA_DEVICE
    // reduce_by_segment with offsets does not support FPGA policies
    return done(0);
#else
    // The operations: the ones of the RFC (sum, min, max, product, logical), the accumulator types of its
    // examples, and the ones of the other reduction tests (a user-defined type, an accumulator which is not
    // default-constructible, bitwise operations)

    // Sum; the initial value is not the identity
    test_segments<0, int, int, int, int>(5, std::plus<int>{}, [](std::size_t i) { return int(i % 101) - 50; }, -1);

    // Sum of 32-bit values with the 64-bit accumulator deduced from the initial value. A partial result may start from
    // the operation on two elements, which adds them in 32 bits as in std::reduce, so two elements fit in 32 bits
    test_segments<1, std::uint32_t, std::uint64_t, std::int64_t, std::size_t>(
        std::uint64_t{1}, std::plus<>{}, [](std::size_t i) { return std::uint32_t(2'000'000'000u + i % 1000); },
        std::uint64_t{0});

    // Sum of a user-defined type
    test_segments<2, MatrixPoint<float>, MatrixPoint<float>, std::uint32_t, std::int64_t>(
        MatrixPoint<float>(1, 2), std::plus<>{},
        [](std::size_t i) { return MatrixPoint<float>(i % 7, i % 3); }, MatrixPoint<float>(-1, -1));

    // Sum with an accumulator which is not default-constructible
    test_segments<3, int, int, int, std::int64_t>(
        NoDefaultCtorWrapper<int>(5), std::plus<NoDefaultCtorWrapper<int>>{},
        [](std::size_t i) { return int(i % 101) - 50; }, -1);

    // Minimum; the initial value is the identity for the input (not the infinity, which EXPECT_EQ_N cannot compare)
    test_segments<4, float, float, std::uint64_t, int>(
        std::numeric_limits<float>::max(), oneapi::dpl::minimum<float>{},
        [](std::size_t i) { return float((i * 7919) % 1000) - 500.f; }, -1.f);

    // Maximum with a lambda, as in the example of the RFC
    test_segments<5, int, int, std::int64_t, std::uint32_t>(
        std::numeric_limits<int>::lowest(), [](int a, int b) { return std::max(a, b); },
        [](std::size_t i) { return int((i * 7919) % 1000) - 500; }, 0);

    // Product, wrapping around in 32 bits
    test_segments<6, std::uint32_t, std::uint32_t, int, std::int64_t>(
        std::uint32_t{1}, std::multiplies<>{}, [](std::size_t i) { return std::uint32_t(i % 13 + 1); },
        std::uint32_t{0});

    // Logical and with the bool accumulator
    test_segments<7, int, int, int, int>(
        true, std::logical_and<>{}, [](std::size_t i) { return int(i % 97 != 0); }, -1);

    // Bitwise exclusive or
    test_segments<8, std::uint64_t, std::uint64_t, std::uint32_t, std::size_t>(
        std::uint64_t{0}, std::bit_xor<std::uint64_t>{},
        [](std::size_t i) { return std::uint64_t(i) * 0x9E3779B97F4A7C15ull; }, std::uint64_t{1});

    // Sum into an accumulator which cannot be made from an input element
    test_segments<9, int, std::int64_t, std::int64_t, int>(
        sum_acc(5, nullptr), sum_acc_plus{}, [](std::size_t i) { return int(i % 101) - 50; }, std::int64_t{-1});

    // Set union into an accumulator which can be made from an input element, but with another meaning
    test_segments<10, int, std::uint64_t, std::uint32_t, std::int64_t>(
        bit_set(1), bit_set_union{}, [](std::size_t i) { return int(32 + (i * 7) % 32); }, std::uint64_t{0});

    // An accumulator which cannot keep the fraction of the initial value: an empty segment gets the initial value
    // converted to the accumulator type (2), not the initial value itself (2.5)
    test_segments<12, int, float, std::int64_t, int>(
        2.5f, int_sum_plus{}, [](std::size_t i) { return int(i % 101) - 50; }, -1.f);

    // Results of 1 and 2 bytes, which the writes of the initial value for an empty input take in vectors
    test_segments<13, std::uint8_t, std::uint8_t, int, int>(
        std::uint8_t{3}, std::plus<std::uint8_t>{}, [](std::size_t i) { return std::uint8_t(i % 7); },
        std::uint8_t{255});
    test_segments<14, std::uint16_t, std::uint16_t, std::int64_t, int>(
        std::uint16_t{3}, std::plus<std::uint16_t>{}, [](std::size_t i) { return std::uint16_t(i % 1000); },
        std::uint16_t{65535});

    test_unordered<39>();
    test_boundaries<42>();
    test_input_bounds<43>();
    test_edge_segment_distributions<44>();
    test_fixed_length_segments<45>();
    test_counting_input();
    test_narrow_counting_input();
    test_pieces<47>();
    test_empty_runs<48>();
    test_sub_group_per_segment<49>();
    test_few_long_segments<50>();
    test_guarded_per_segment<51>();
    test_guarded_input_bound<52>();
    test_small_types();

#if TEST_DPCPP_BACKEND_PRESENT
    test_usm<sycl::usm::alloc::shared, KernelNameUSM>();
    test_usm<sycl::usm::alloc::device, KernelNameUSM>();
    test_usm_vector_edges<sycl::usm::alloc::device, int, KernelNameUSMVectorEdges>();
    test_usm_vector_edges<sycl::usm::alloc::device, std::int64_t, KernelNameUSMVectorEdges>();
    test_buffer<KernelNameBuffer>();
    // Pairs of values near 2^32 wrap in 32 bits; pairs of 2^24 and 1 round in float
    test_accumulator_type_first<KernelNameAccumulator64>(std::uint64_t{1}, std::uint32_t{4'000'000'000u},
                                                         std::uint32_t{3'000'000'000u});
    test_accumulator_type_first<KernelNameAccumulatorDouble>(0.5, 16777216.f, 1.f);
#endif

    return done();
#endif // ONEDPL_FPGA_DEVICE
}
