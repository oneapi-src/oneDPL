// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Copyright (C) Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_BY_SEGMENT_OFFSETS_H
#define _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_BY_SEGMENT_OFFSETS_H

#include <algorithm>   // std::min, std::max, std::clamp
#include <cassert>     // assert
#include <cmath>       // std::sqrt
#include <cstddef>     // std::size_t
#include <cstdint>     // std::int32_t, std::uint8_t, std::uint32_t, std::uintptr_t
#include <functional>  // std::invoke, std::less, std::plus
#include <limits>      // std::numeric_limits
#include <tuple>       // std::get
#include <type_traits> // std::integral_constant, std::conditional_t, std::enable_if_t, std::is_*_v, ...
#include <utility>     // std::move, std::forward, std::declval, std::pair

#include "sycl_defs.h"
#include "parallel_backend_sycl.h"
#include "parallel_backend_sycl_utils.h"
#include "unseq_backend_sycl.h"
#include "utils_ranges_sycl.h"

#include "../../functional_impl.h" // oneapi::dpl::identity
#include "../../utils.h"

namespace oneapi
{
namespace dpl
{
namespace __par_backend_hetero
{

// reduce_by_segment with segments defined by offsets

// A work-item per short segment; a long one only reports its length (atomic max, capped to 32 bits)
template <typename _Acc, typename _Size, typename _BinaryOperation>
struct __segmented_reduce_short_brick
{
    static constexpr std::uint8_t __iters_per_item = 1;
    static constexpr std::uint8_t __vector_size = 1; // one segment or chunk per work-item, in a loop of its length

    _Size __input_size = {};
    _Size __short_segment_max = {}; // longest short segment length
    _Acc __init;                    // init converted to _Acc
    mutable _BinaryOperation __binary_op;

    template <typename _IsFull, typename _Params, typename _Offsets, typename _Result, typename _Input,
              typename _MaxLengthView>
    void
    operator()(_IsFull, const std::size_t __idx, _Params, _Offsets __offsets, _Result __result, _Input __input,
               _MaxLengthView __max_length_view) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;
        using oneapi::dpl::__internal::__serial_accumulate;
        using _MaxLength = oneapi::dpl::__internal::__value_t<_MaxLengthView>;
        using __atomic_ref_t = sycl::atomic_ref<_MaxLength, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                sycl::access::address_space::global_space>;

        const _Size __begin = __clamp_to_size_and_cast<_Size>(__offsets[__idx], __input_size);
        const _Size __end = __clamp_to_size_and_cast<_Size>(__offsets[__idx + 1], __input_size);

        // A reversed segment has a negative length: short, its reduce gives the init
        static_assert(std::is_signed_v<_Size>, "The size type must be signed");
        const _Size __length = __end - __begin;
        if (__length > __short_segment_max)
        {
            __atomic_ref_t __ref(__max_length_view[0]);

            __ref.fetch_max(__clamp_to_size_and_cast<_MaxLength>(__length, std::numeric_limits<_MaxLength>::max()));
        }
        else
        {
            __result[__idx] = __serial_accumulate<_Acc>(__input, __begin, __end, __init, __binary_op);
        }
    }
};

template <typename... _Name>
class __copy_scratch_to_result_kernel;

// Copies the value of a __combined_storage from its scratch into its result, by one work-item after an event
template <typename _KernelName>
struct __copy_scratch_to_result_submitter;

template <typename... _Name>
struct __copy_scratch_to_result_submitter<__internal::__optional_kernel_name<_Name...>>
{
    template <typename _ValueType>
    sycl::event
    operator()(sycl::queue& __q, const sycl::event& __e, __combined_storage<_ValueType>& __storage) const
    {
        return __q.submit([&](sycl::handler& __cgh) {

            __cgh.depends_on(__e);

            auto __scratch_acc = __get_accessor(sycl::read_only, __storage, __cgh);
            auto __result_acc = __get_result_accessor(sycl::write_only, __storage, __cgh, __dpl_sycl::__no_init{});

            __cgh.single_task<_Name...>([=]() { __result_acc.__data()[0] = __scratch_acc.__data()[0]; });
        });
    }
};

// A single zero-initialized value that kernels of a segmented reduction raise: either with atomics, or, for a flag,
// with a plain store (every writer stores the same value). Where the kernels write it depends on _ByAtomics:
// - _ByAtomics: in the scratch, in device memory, as atomics on host USM are not guaranteed to work. Where the result
//   is host USM, the value is copied into it on the device, as loading device memory on the host costs much on some
//   GPUs; otherwise the host loads the scratch itself.
// - otherwise: straight in the result. In host USM the host zeroes and loads it without any device command; otherwise
//   the device zeroes it, or the host through a SYCL buffer.
// Without USM, a SYCL buffer holds both the scratch and the result.
template <typename _ValueType, bool _ByAtomics>
struct __single_value_storage : public __combined_storage<_ValueType>
{
    sycl::event __zero_done; // the completion of the initial zero on the device, if it is not written by the host

    // The view of the scratch a brick of __parallel_for takes as a range
    struct __view
    {
        using value_type = _ValueType;
        using __acc_t = sycl::accessor<_ValueType, 1, sycl::access_mode::read_write, __dpl_sycl::__target_device>;

        _ValueType* __data = nullptr;
        __acc_t __acc;

        // Element access is only valid in device code
        _ValueType&
        operator[](std::size_t __idx) const
        {
            return __data ? __data[__idx] : __acc[__idx];
        }

        // The elements addressable through the view: __parallel_for checks its ranges are not empty in debug builds
        std::size_t
        size() const
        {
            return 1;
        }

        // ADL-discoverable call used by __ranges::__require_access in utils_ranges_sycl.h
        friend void
        __require_access_range(sycl::handler& __cgh, __view& __v)
        {
            if (__v.__acc.size() != 0)
                __cgh.require(__v.__acc);
        }
    };

    // The scratch comes first in device USM and in the SYCL buffer, the result after it
    explicit __single_value_storage(sycl::queue& __q) : __combined_storage<_ValueType>(__q, 1, 1)
    {
        // The element of the device USM or the SYCL buffer the kernels write
        const std::size_t __offset = _ByAtomics ? 0 : this->__sz;

        if (!_ByAtomics && this->__kind == sycl::usm::alloc::host)
            this->__result_buf.get()[0] = _ValueType{};
        else if (this->__usm_buf)
            __zero_done = __q.fill(this->__usm_buf.get() + __offset, _ValueType{}, 1);
        else
            this->__sycl_buf.get_host_access(sycl::write_only)[__offset] = _ValueType{};
    }

    __view
    __all_view()
    {
        static_assert(_ByAtomics, "the view is of the scratch, which only values raised by atomics use");

        // checking the buffer size is the simplest way to cover both "no device USM"
        // and _ONEDPL_SYCL2020_DEFAULT_ACCESSOR_CONSTRUCTOR_BROKEN
        if (this->__sycl_buf.size() != 0)
            return __view{this->__usm_buf.get(), {this->__sycl_buf}};
        else
            return __view{this->__usm_buf.get(), {}};
    }

    // Waits for the kernel that raised the value, the event __e, copies it into a result in host USM (by atomics only),
    // and loads it
    template <typename _ExecutionPolicy>
    _ValueType
    __load_result(_ExecutionPolicy&&, sycl::queue& __q, sycl::event __e)
    {
        if (_ByAtomics && this->__kind == sycl::usm::alloc::host)
        {
            using _CopyScratchToResultKernel = __internal::__kernel_name_provider<
                __copy_scratch_to_result_kernel<oneapi::dpl::__internal::__policy_kernel_name<_ExecutionPolicy>>>;

            __copy_scratch_to_result_submitter<_CopyScratchToResultKernel>{}(__q, __e, *this).wait_and_throw();
        }
        else
            __e.wait_and_throw();

        return __load();
    }

    // Loads the value from where the host can read it once the kernels that raise it have completed; by atomics,
    // only through __load_result
    _ValueType
    __load()
    {
        _ValueType __value = {};

        // By atomics, the value is in the scratch unless it has been copied into a result in host USM
        if (_ByAtomics && this->__kind != sycl::usm::alloc::host)
            this->__copy_n(&__value, nullptr, 1, /*offset*/ 0);
        else
            this->__copy_result(&__value, 1);

        return __value;
    }
};

// The longest segment length of the generic path, raised by atomics
template <typename _ValueType>
using __atomic_result_storage = __single_value_storage<_ValueType, true>;

// A flag that the sub-group and work-group kernels raise for a segment longer than their cap. Its concurrent plain
// stores are a benign race and need no atomics: every writer stores the same value, true, into the same element,
// which nothing else writes, so any order of the stores leaves true; the kernels never read it; it is set to false
// before the kernel starts; and the host loads it only after the kernel has completed, which makes all its stores
// visible. Atomics on host USM would need aspect::usm_atomic_host_allocations, which some GPUs lack.
using __segmented_reduce_long_segment_flag = __single_value_storage<bool, false>;

template <typename _Name>
class __segmented_reduce_fill_wrapper;

// Short segment: one work-item; long: chunks per work-item, then combined by one work-item. Tuned on GPUs and CPUs
class __segmented_reduce_chunk_tuning
{
    // A segment up to this length is short
    static constexpr std::size_t __gpu_short_segment_max = 512;
    static constexpr std::size_t __cpu_short_segment_max = 32768;

    // GPU: best chunk ~ sqrt(longest segment), balancing both levels, within these bounds; CPU: hardly matters >1024
    static constexpr std::size_t __gpu_min_chunk_size = 64;
    static constexpr std::size_t __gpu_max_chunk_size = 16384;
    static constexpr std::size_t __cpu_chunk_size = 4096;

  public:
    static std::size_t
    __short_segment_max(bool __is_gpu)
    {
        return __is_gpu ? __gpu_short_segment_max : __cpu_short_segment_max;
    }

    static std::size_t
    __chunk_size(bool __is_gpu, std::size_t __max_length)
    {
        // The serial work for the longest segment of length L is chunk + L / chunk: one work-item reduces a chunk,
        // another combines the L / chunk partial results; the chunk length sqrt(L) makes the sum the smallest
        return __is_gpu ? std::clamp<std::size_t>(
                              oneapi::dpl::__internal::__dpl_bit_ceil(std::size_t(std::sqrt(__max_length))),
                              __gpu_min_chunk_size, __gpu_max_chunk_size)
                        : __cpu_chunk_size;
    }
};

// Chunks of a segment (0 if not longer than __min_length), scanned into chunk ends; __length - 1 >= 0 when used
template <typename _Size>
struct __segmented_reduce_chunk_count
{
    _Size __input_size = {};
    _Size __chunk_size = {}; // chunk length
    _Size __min_length = {}; // segments not longer than this (>= 0) have no chunks

    template <typename _Bounds>
    _Size
    operator()(const _Bounds& __bounds) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;
        const _Size __begin = __clamp_to_size_and_cast<_Size>(std::get<0>(__bounds), __input_size);
        const _Size __end = __clamp_to_size_and_cast<_Size>(std::get<1>(__bounds), __input_size);

        // A reversed segment has a negative length, hence no chunks
        static_assert(std::is_signed_v<_Size>, "The size type must be signed");
        const _Size __length = __end - __begin;

        return __length > __min_length ? oneapi::dpl::__internal::__dpl_ceiling_div(__length, __chunk_size) : _Size{0};
    }
};

// Reduces one chunk of a long segment. The first chunk of a segment, its head, takes the remainder of its length and
// starts from the initial value converted to the accumulator type; every other chunk has exactly __chunk_size elements
// and starts from the operation on its first two elements.
template <typename _Acc, typename _Size, typename _BinaryOperation>
struct __segmented_reduce_chunk_brick
{
    static constexpr std::uint8_t __iters_per_item = 1;
    static constexpr std::uint8_t __vector_size = 1; // one segment or chunk per work-item, in a loop of its length

    _Size __input_size = {};
    _Size __num_segments = {};
    _Size __chunk_size = {}; // chunk length
    _Acc __init;             // init converted to _Acc
    mutable _BinaryOperation __binary_op;

    template <typename _IsFull, typename _Params, typename _ChunkEnds, typename _Offsets, typename _ChunkPartials,
              typename _Input>
    void
    operator()(_IsFull, const std::size_t __idx, _Params, _ChunkEnds __chunk_ends, _Offsets __offsets,
               _ChunkPartials __chunk_partials, _Input __input) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;
        using oneapi::dpl::__internal::__serial_accumulate;

        const _Size __chunk_idx = __idx;
        if (__chunk_idx >= __chunk_ends[__num_segments - 1])
            return;

        // The segment of the chunk: the first one whose chunks end after it, the last one if no other does
        const _Size __segment_idx = oneapi::dpl::__internal::__pstl_upper_bound(
            __chunk_ends, _Size{0}, __num_segments - 1, &__chunk_idx, std::less<>{}, oneapi::dpl::identity{},
            oneapi::dpl::identity{});
        const _Size __segment_first_chunk = __segment_idx == 0 ? _Size{0} : __chunk_ends[__segment_idx - 1];
        const _Size __segment_begin = __clamp_to_size_and_cast<_Size>(__offsets[__segment_idx], __input_size);
        const _Size __segment_end = __clamp_to_size_and_cast<_Size>(__offsets[__segment_idx + 1], __input_size);

        // Head length: the remainder after the full chunks, in [1, __chunk_size]
        const _Size __head_length = (__segment_end - __segment_begin) -
                                    (__chunk_ends[__segment_idx] - __segment_first_chunk - 1) * __chunk_size;

        // One loop for every chunk, so sub-group work-items do not diverge into two long loops
        const _Size __chunk_idx_in_segment = __chunk_idx - __segment_first_chunk;
        const bool __is_head = __chunk_idx_in_segment == 0;
        const _Size __chunk_begin =
            __is_head ? __segment_begin : __segment_begin + __head_length + (__chunk_idx_in_segment - 1) * __chunk_size;
        const _Size __chunk_end = __is_head ? __segment_begin + __head_length : __chunk_begin + __chunk_size;

        // Chunks other than the head start from op(first two elements), as std::reduce does: an accumulator made from a
        // lone element may mean something else to the op. Unlike __reduce_pair, the elements are not converted to the
        // accumulator type: this path also takes any types, whose accumulator may not be constructible from an element
        _Acc __start = __init;
        if (!__is_head)
            __start = std::invoke(__binary_op, __input[__chunk_begin], __input[__chunk_begin + 1]);

        __chunk_partials[__idx] = __serial_accumulate<_Acc>(__input, __chunk_begin + (__is_head ? 0 : 2), __chunk_end,
                                                            std::move(__start), __binary_op);
    }
};

// A work-item per segment combines its chunk partials in chunk order
template <typename _Acc, typename _Size, typename _BinaryOperation>
struct __segmented_reduce_combine_brick
{
    static constexpr std::uint8_t __iters_per_item = 1;
    static constexpr std::uint8_t __vector_size = 1; // one segment or chunk per work-item, in a loop of its length

    _Size __max_chunks = {}; // bound of the chunks: the size of the chunk partials
    mutable _BinaryOperation __binary_op;

    template <typename _IsFull, typename _Params, typename _ChunkEnds, typename _ChunkPartials, typename _Result>
    void
    operator()(_IsFull, const std::size_t __idx, _Params, _ChunkEnds __chunk_ends, _ChunkPartials __chunk_partials,
               _Result __result) const
    {
        using oneapi::dpl::__internal::__serial_accumulate;

        const _Size __first = __idx == 0 ? _Size{0} : __chunk_ends[__idx - 1];

        // No chunks: short and already reduced. Unordered offsets may exceed the computed chunks: results unspecified
        const _Size __last = std::min(__chunk_ends[__idx], __max_chunks);
        if (__first < __last)
            __result[__idx] = __serial_accumulate<_Acc>(__chunk_partials, std::size_t(__first) + 1, std::size_t(__last),
                                                        __chunk_partials[__first], __binary_op);
    }
};

// Whether a range is pointer-based, so consecutive elements load as one vector; most views are not
template <typename _Range, typename = void>
inline constexpr bool __has_pointer_begin_v = false;
template <typename _Range>
inline constexpr bool __has_pointer_begin_v<
    _Range, std::enable_if_t<std::is_pointer_v<decltype(std::declval<const _Range&>().begin())>>> = true;

// The sub-group size known at compile time in a GPU kernel, where the required size is honored (SPIR-V), else 0, as the
// kernels then read the actual size at run time, see __get_actual_sub_group_size. Like __get_req_sub_group_size_device,
// it may only be called in device code, as it depends on _ONEDPL_DETECT_SPIRV_COMPILATION
constexpr std::uint32_t
__segmented_reduce_known_sub_group_size()
{
#if _ONEDPL_DETECT_SPIRV_COMPILATION
    return __get_req_sub_group_size_device();
#else
    return 0;
#endif
}

struct __segmented_reduce_flat_geometry
{
    std::size_t __work_group_size = {}; // multiple of the largest sub-group size
    std::size_t __num_work_groups = {};
    std::size_t __inputs_per_item = {};
};

// The smallest (first) and the largest (second) sub-group size the device supports. Like reduce-then-scan, the
// sub-groups of a kernel may take any of them, and differ: storage per sub-group is sized for the smallest one, and
// work-groups are multiples of the largest one
using __segmented_reduce_sub_group_sizes = std::pair<std::uint32_t, std::uint32_t>;

// GPU, arithmetic types: each sub-group reduces a piece of consecutive elements, its first segment found by search,
// writing whole segments; a second kernel combines the partial ones. With unsorted offsets (results unspecified)
// a segment may stay unwritten
struct __segmented_reduce_flat_tuning
{
    // The sub-group size the pieces and the lanes of a hardware thread are tuned for. Only the tuning uses it: the
    // kernels require the size __get_req_sub_group_size_device() where the attribute is honored, and elsewhere take
    // the one the implementation picks among the supported ones
    static constexpr std::size_t __sub_group_size = 32;

    // Min elements per work-item for small inputs, to amortize the search and combination; large inputs take 4x
    static constexpr std::size_t __min_inputs_per_item = 16;
    static constexpr std::size_t __max_inputs_per_item = 4 * __min_inputs_per_item;

    // Small and tiny inputs, up to these elements per hardware thread, take fewer elements per work-item
    static constexpr std::size_t __small_input_size_max_per_thread = 1024;
    static constexpr std::size_t __tiny_input_size_max_per_thread = 256;
    static constexpr std::size_t __small_min_inputs_per_item = 8;
    static constexpr std::size_t __tiny_min_inputs_per_item = 4;

    // Work-group size limit of both kernels, also of the work-group per segment path
    static constexpr std::size_t __work_group_size_limit = 256;

    // The largest work-group within that limit and the one of the device that is a multiple of the largest sub-group
    // size, so that it holds whole sub-groups of any supported size
    static std::size_t
    __compute_max_work_group_size(const sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes)
    {
        return std::max<std::size_t>(__sub_group_sizes.second,
                                     oneapi::dpl::__internal::__max_work_group_size(__q, __work_group_size_limit) /
                                         __sub_group_sizes.second * __sub_group_sizes.second);
    }

    // Whole segments up to this many elements get a lane each: cheaper than a sub-group per segment
    static constexpr std::size_t __tiny_segment_max = 128;

    // Min whole vectors for sub-group vector loads; shorter ranges go faster per element (alignment/head/tail cost)
    static constexpr std::size_t __min_vectors = 8;

    // Above this input size a work-group combines its pieces in local memory before the second kernel
    static constexpr std::size_t __piece_store_input_size_max = std::size_t(1) << 24;

    // A piece per hardware thread for the tuned sub-group size, elements per work-item within the bounds, at least two
    // work-groups per GPU core. A piece is the elements per work-item times the largest supported sub-group size, and a
    // work-group takes as many pieces as it holds sub-groups of that size, so the number of work-groups does not depend
    // on the sizes the sub-groups take. The caller passes the supported sub-group sizes and the largest work-group,
    // which it has queried
    static __segmented_reduce_flat_geometry
    __geometry(const sycl::queue& __q, const std::size_t __input_size,
               const __segmented_reduce_sub_group_sizes __sub_group_sizes, const std::size_t __max_work_group_size)
    {
        const std::size_t __max_sub_group_size = __sub_group_sizes.second;
        std::size_t __work_group_size = __max_work_group_size;
        const oneapi::dpl::__internal::__device_compute_units __compute_units(__q);
        const std::size_t __min_work_groups = 2 * __compute_units.__num_xe_cores;
        const std::size_t __hw_threads = __compute_units.__hw_threads;

        const std::size_t __min_inputs =
            __input_size <= __tiny_input_size_max_per_thread * __hw_threads    ? __tiny_min_inputs_per_item
            : __input_size <= __small_input_size_max_per_thread * __hw_threads ? __small_min_inputs_per_item
                                                                               : __min_inputs_per_item;
        const std::size_t __inputs_per_item = std::clamp<std::size_t>(
            oneapi::dpl::__internal::__dpl_ceiling_div(__input_size, __hw_threads * __sub_group_size), __min_inputs,
            __max_inputs_per_item);

        auto __num_work_groups_for = [__input_size, __inputs_per_item](std::size_t __size) {
            return oneapi::dpl::__internal::__dpl_ceiling_div(__input_size, __inputs_per_item * __size);
        };

        while (__work_group_size > __max_sub_group_size && __num_work_groups_for(__work_group_size) < __min_work_groups)
            __work_group_size =
                std::max(__max_sub_group_size, __work_group_size / 2 / __max_sub_group_size * __max_sub_group_size);

        return {__work_group_size, __num_work_groups_for(__work_group_size), __inputs_per_item};
    }
};

template <typename... _Name>
class __segmented_reduce_flat_kernel;
template <typename... _Name>
class __segmented_reduce_flat_in_work_group_kernel;
template <typename... _Name>
class __segmented_reduce_flat_tail_kernel;

// First-kernel local memory to combine pieces in a work-group: heads, tails, tail segments, head states, one slot per
// piece of a work-group
template <bool _InWorkGroup, typename _Acc, typename _Size>
struct __segmented_reduce_flat_local
{
    __segmented_reduce_flat_local(sycl::handler&, std::size_t) {}
};

// The head of a piece of the flat path: the part of the segment begun before the piece
enum class __segmented_reduce_head_state : std::uint8_t
{
    __none = 0,      // the piece begins with a segment of its own
    __ends_in_piece, // the segment ends in the piece
    __goes_on        // the segment goes on past the piece
};

template <typename _Acc, typename _Size>
struct __segmented_reduce_flat_local<true, _Acc, _Size>
{
    __dpl_sycl::__local_accessor<_Acc> __loc_heads_tails_acc;
    __dpl_sycl::__local_accessor<_Size> __loc_tail_segments_acc;
    __dpl_sycl::__local_accessor<__segmented_reduce_head_state> __loc_head_states_acc;

    __segmented_reduce_flat_local(sycl::handler& __cgh, std::size_t __pieces_per_work_group)
        : __loc_heads_tails_acc(sycl::range<1>(2 * __pieces_per_work_group), __cgh),
          __loc_tail_segments_acc(sycl::range<1>(__pieces_per_work_group), __cgh),
          __loc_head_states_acc(sycl::range<1>(__pieces_per_work_group), __cgh)
    {
    }
};

// Op on two values converted to the accumulator type, so that it does not run in a narrower input type
template <typename _Acc, typename _T1, typename _T2, typename _BinaryOperation>
_Acc
__reduce_pair(_T1 __a, _T2 __b, _BinaryOperation __binary_op)
{
    return _Acc(std::invoke(__binary_op, _Acc(__a), _Acc(__b)));
}

// Combines the first __active lanes of a sub-group of __sub_group_size onto lane 0: a sub-group reduce with a known
// identity, else shifts, which are compile-time ones where the size is a constant, as run-time ones reach other lanes'
// registers indirectly. Every lane passes a constructed value, unused off lane 0
template <typename _Acc, typename _SubGroup, typename _BinaryOperation>
_Acc
__reduce_active_lanes(const _SubGroup __sg, const std::uint32_t __sub_group_size, _Acc __acc,
                      const std::uint32_t __active, _BinaryOperation __binary_op)
{
    const std::uint32_t __lane = __sg.get_local_linear_id();

    if constexpr (oneapi::dpl::unseq_backend::__can_use_group_reduce_scan<_BinaryOperation, _Acc>::value)
    {
        return __dpl_sycl::__reduce_over_group(
            __sg, __lane < __active ? __acc : sycl::known_identity_v<_BinaryOperation, _Acc>, __binary_op);
    }
    else
    {
        // The shifts below the size cover all its lanes; __shift < __active is uniform, as the shift needs all lanes
#pragma unroll
        for (std::uint32_t __shift = 1; __shift < __sub_group_size; __shift *= 2)
        {
            if (__shift < __active)
            {
                const _Acc __other = sycl::shift_group_left(__sg, __acc, __shift);
                if (__lane + __shift < __active)
                    __acc = __reduce_pair<_Acc>(__acc, __other, __binary_op);
            }
        }

        return __acc;
    }
}

// Op on four values as two accumulator pairs; by value so all four load before the op waits on any
template <typename _Acc, typename _T, typename _BinaryOperation>
_Acc
__reduce_four(_T __a, _T __b, _T __c, _T __d, _BinaryOperation __binary_op)
{
    return __reduce_pair<_Acc>(__reduce_pair<_Acc>(__a, __b, __binary_op), __reduce_pair<_Acc>(__c, __d, __binary_op),
                               __binary_op);
}

// Folds __load(__index) for __index below __end by __stride: by eight, four, two and one, the loads of a step at once
template <typename _Acc, typename _Load, typename _BinaryOperation>
_Acc
__fold_strided(_Acc __acc, std::uint32_t __index, const std::uint32_t __end, const std::uint32_t __stride, _Load __load,
               _BinaryOperation __binary_op)
{
    auto __four = [&](std::uint32_t __i) {
        return __reduce_four<_Acc>(__load(__i), __load(__i + __stride), __load(__i + 2 * __stride),
                                   __load(__i + 3 * __stride), __binary_op);
    };

    for (; __index + 7 * __stride < __end; __index += 8 * __stride)
        __acc = __reduce_pair<_Acc>(
            __acc, __reduce_pair<_Acc>(__four(__index), __four(__index + 4 * __stride), __binary_op), __binary_op);

    if (__index + 3 * __stride < __end)
    {
        __acc = __reduce_pair<_Acc>(__acc, __four(__index), __binary_op);
        __index += 4 * __stride;
    }

    if (__index + __stride < __end)
    {
        __acc = __reduce_pair<_Acc>(
            __acc, __reduce_pair<_Acc>(__load(__index), __load(__index + __stride), __binary_op), __binary_op);
        __index += 2 * __stride;
    }

    if (__index < __end)
        __acc = __reduce_pair<_Acc>(__acc, __load(__index), __binary_op);

    return __acc;
}

template <typename _Acc, typename _KernelName, typename _InWorkGroupKernelName, typename _TailKernelName,
          typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_flat_submitter;

template <typename _Acc, typename... _Name, typename... _InWorkGroupName, typename... _TailName,
          typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_flat_submitter<_Acc, __internal::__optional_kernel_name<_Name...>,
                                         __internal::__optional_kernel_name<_InWorkGroupName...>,
                                         __internal::__optional_kernel_name<_TailName...>, _BinaryOperation, _Tuning>
{
    _Acc __init; // init converted to _Acc
    mutable _BinaryOperation __binary_op;

    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size>
    void
    operator()(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes, _InRange&& __input,
               _OffsetRange&& __offsets, _OutRange&& __result, const _Size __input_size,
               const _Size __num_segments) const
    {
        // Accumulators in __lazy_ctor_storage are never destroyed: arithmetic types only
        static_assert(std::is_trivially_destructible_v<_Acc>);
        // A reversed segment has a negative length, so it is tiny
        static_assert(std::is_signed_v<_Size>, "The size type must be signed");
        const std::size_t __max_work_group_size = _Tuning::__compute_max_work_group_size(__q, __sub_group_sizes);
        const __segmented_reduce_flat_geometry __geometry =
            _Tuning::__geometry(__q, __input_size, __sub_group_sizes, __max_work_group_size);
        // Kernel values in 32 bits (counted in work-items and work-groups) so kernel arguments stay in registers
        const std::uint32_t __work_group_size = __geometry.__work_group_size;
        const std::uint32_t __num_work_groups = __geometry.__num_work_groups;
        const std::uint32_t __inputs_per_item = __geometry.__inputs_per_item;

        // A piece is the work of a sub-group of the largest supported size. A work-group has at least as many
        // sub-groups, whatever sizes they take, so its pieces go to the sub-groups of the first ones by their index in
        // the work-group, and the others idle. Thus the layout of pieces does not depend on the sub-group sizes
        const std::uint32_t __pieces_per_work_group = __work_group_size / __sub_group_sizes.second;
        const std::uint32_t __piece_size = __inputs_per_item * __sub_group_sizes.second;
        const std::uint32_t __num_pieces = __num_work_groups * __pieces_per_work_group;

        // Second-kernel units: work-groups when pieces are combined in local memory, else pieces
        const bool __combine_in_work_group = std::size_t(__input_size) > _Tuning::__piece_store_input_size_max;
        const std::uint32_t __num_units = __combine_in_work_group ? __num_work_groups : __num_pieces;
        const std::uint32_t __unit_size =
            __combine_in_work_group ? __piece_size * __pieces_per_work_group : __piece_size;

        // Unit tail segments, then head and tail partials, in one storage (measured faster) of the more aligned type
        using _StorageUnit = std::conditional_t<(alignof(_Acc) > alignof(_Size)), _Acc, _Size>;
        const std::uint32_t __segment_slots =
            oneapi::dpl::__internal::__dpl_ceiling_div(__num_units * sizeof(_Size), sizeof(_StorageUnit));
        const std::size_t __head_tail_slots =
            oneapi::dpl::__internal::__dpl_ceiling_div(2 * __num_units * sizeof(_Acc), sizeof(_StorageUnit));
        __device_storage<_StorageUnit> __units_storage(__q, __segment_slots + __head_tail_slots);

        // First kernel, with or without in-group combining: separate so the latter sets up no local memory
        auto __pieces = [&](auto __in_work_group_tag) {
            constexpr bool __in_work_group_v = decltype(__in_work_group_tag)::value;

            return __q.submit([&](sycl::handler& __cgh) {
                oneapi::dpl::__ranges::__require_access(__cgh, __input, __offsets, __result);
                auto __units_acc = __get_accessor(sycl::write_only, __units_storage, __cgh, __dpl_sycl::__no_init{});

                const __segmented_reduce_flat_local<__in_work_group_v, _Acc, _Size> __local(__cgh,
                                                                                            __pieces_per_work_group);

                __cgh.parallel_for<std::conditional_t<__in_work_group_v, _InWorkGroupName, _Name>...>(
                    sycl::nd_range<1>(sycl::range<1>(std::size_t(__num_work_groups) * __work_group_size),
                                      sycl::range<1>(__work_group_size)),
                    [=, *this](sycl::nd_item<1> __item)
                        [[_ONEDPL_SYCL_REQD_SUB_GROUP_SIZE_IF_SUPPORTED(__get_req_sub_group_size_device())]] {
                            _Size* const __tail_segment_of = reinterpret_cast<_Size*>(__units_acc.__data());
                            _Acc* const __heads = reinterpret_cast<_Acc*>(__units_acc.__data() + __segment_slots);
                            _Acc* const __tails = __heads + __num_units;

                            const auto __sg = __item.get_sub_group();
                            const std::uint32_t __sg_size = __get_actual_sub_group_size(__sg);
                            const std::uint32_t __lane = __sg.get_local_linear_id();
                            const std::uint32_t __sg_id = __sg.get_group_linear_id();
                            const std::uint32_t __sg_base = __get_sub_group_base(__item);
                            const std::uint32_t __work_group_id = __item.get_group(0);

                            // A sub-group beyond the pieces of its work-group idles, but joins the barrier below
                            const bool __has_piece = __sg_id < __pieces_per_work_group;
                            const std::uint32_t __piece = __work_group_id * __pieces_per_work_group + __sg_id;

                            // In 64 bits: the product may exceed 32 bits before clamping to __input_size
                            const _Size __piece_begin =
                                __has_piece ? std::min(__input_size, _Size(std::size_t(__piece) * __piece_size))
                                            : __input_size;
                            const _Size __piece_end = std::min(__input_size, __piece_begin + _Size(__piece_size));

                            __piece_parts<_Size> __parts(__num_segments);

                            // All the sub-groups write empty segments, the idle ones too
                            __write_empty_segments(__sg, __sg_size, __offsets, __result, __input_size, __num_segments,
                                                   __work_group_id * __work_group_size + __sg_base,
                                                   __num_work_groups * __work_group_size);
                            if (__piece_begin < __piece_end)
                                __reduce_piece(__sg, __sg_size, __input, __offsets, __result, __input_size,
                                               __num_segments, __piece_begin, __piece_end, __parts);

                            if constexpr (__in_work_group_v)
                                __combine_pieces_in_work_group(__item, __sg_size, __sg_id, __lane, __work_group_id,
                                                               __pieces_per_work_group, __num_segments, __parts,
                                                               __local, __result, __heads, __tails, __tail_segment_of);
                            else if (__has_piece)
                                __store_piece_parts(__lane, __piece, __num_segments, __parts, __heads, __tails,
                                                    __tail_segment_of);
                        });
            });
        };

        sycl::event __event = __combine_in_work_group ? __pieces(/*__in_work_group_tag = */ std::true_type{})
                                                      : __pieces(/*__in_work_group_tag = */ std::false_type{});

        // Each unit's tail with the following heads its segment covers, a sub-group per unit; none for a single unit
        if (__num_units > 1)
        {
            const std::uint32_t __num_tail_sub_groups = __max_work_group_size / __sub_group_sizes.second;
            const std::size_t __num_tail_work_groups =
                oneapi::dpl::__internal::__dpl_ceiling_div(__num_units, __num_tail_sub_groups);

            __event = __q.submit([&](sycl::handler& __cgh) {
                oneapi::dpl::__ranges::__require_access(__cgh, __offsets, __result);
                auto __units_acc = __get_accessor(sycl::read_only, __units_storage, __cgh);

                __cgh.depends_on(__event);

                __cgh.parallel_for<_TailName...>(
                    sycl::nd_range<1>(sycl::range<1>(__num_tail_work_groups * __max_work_group_size),
                                      sycl::range<1>(__max_work_group_size)),
                    [=, *this](sycl::nd_item<1> __item)
                        [[_ONEDPL_SYCL_REQD_SUB_GROUP_SIZE_IF_SUPPORTED(__get_req_sub_group_size_device())]] {
                            const auto __sg = __item.get_sub_group();
                            const std::uint32_t __sg_id = __sg.get_group_linear_id();
                            const std::uint32_t __unit = __item.get_group(0) * __num_tail_sub_groups + __sg_id;

                            // Uniform across the sub-group; the sub-groups beyond the units of the work-group idle
                            if (__sg_id < __num_tail_sub_groups && __unit < __num_units)
                                __combine_tail_with_heads(
                                    __sg, __get_actual_sub_group_size(__sg), __offsets, __result, __input_size,
                                    __num_segments, __unit, __num_units, __unit_size,
                                    reinterpret_cast<const _Size*>(__units_acc.__data()),
                                    reinterpret_cast<const _Acc*>(__units_acc.__data() + __segment_slots));
                        });
            });
        }

        // Wait: the temporary data is released on return
        __event.wait_and_throw();
    }

  private:
    // Whether lanes may load vectors from a pointer input: not where sycl::vec::load is broken
    static constexpr bool
    __vector_loads()
    {
#if _ONEDPL_SYCL2020_VEC_LOAD_BROKEN
        return false;
#else
        return true;
#endif
    }

    // A piece's output on lane 0: head partial with its state, tail partial with its segment (__num_segments for none)
    template <typename _Size>
    struct __piece_parts
    {
        _Size __tail_segment = {};
        __segmented_reduce_head_state __head_state = __segmented_reduce_head_state::__none;
        oneapi::dpl::__internal::__lazy_ctor_storage<_Acc> __head, __tail;

        explicit __piece_parts(const _Size __num_segments) : __tail_segment(__num_segments) {}
    };

    // A very short segment held whole by the piece
    template <typename _Size>
    static bool
    __is_tiny(const _Size __begin, const _Size __end, const _Size __piece_begin, const _Size __piece_end)
    {
        // A reversed segment in the piece has a negative length, so it is tiny
        return __begin >= __piece_begin && __end <= __piece_end &&
               __end - __begin <= _Size(_Tuning::__tiny_segment_max);
    }

    // Element at an offset from the piece start, via a pointer where the input has one
    template <typename _InRange, typename _Size>
    static decltype(auto)
    __element(const _InRange __input, const _Size __piece_begin, const std::uint32_t __index_in_piece)
    {
        if constexpr (__has_pointer_begin_v<_InRange>)
            return (__input.begin() + __piece_begin)[__index_in_piece];
        else
            return __input[__piece_begin + _Size(__index_in_piece)];
    }

    // Sub-group reduces [__first, __last) of the piece (non-empty) onto lane 0, lanes interleaved for coalescing;
    // a segment start adds the init
    template <typename _SubGroup, typename _Size, typename _Input>
    _Acc
    __reduce_by_sub_group(const _SubGroup __sg, const std::uint32_t __sub_group_size, const _Size __piece_begin,
                          const std::uint32_t __first, const std::uint32_t __last, const bool __is_first,
                          const _Input __input) const
    {
        const std::uint32_t __lane = __sg.get_local_linear_id();

        // At least two values a lane, so that an accumulator never comes from a lone element; idle lanes hold the init
        std::uint32_t __active = std::min(__sub_group_size, (__last - __first) / 2);
        oneapi::dpl::__internal::__lazy_ctor_storage<_Acc> __acc;

        // With a pointer input, lanes load aligned vectors; the unaligned head and tail go to lane 0
        bool __by_vectors = false;
        if constexpr (__has_pointer_begin_v<_Input> && __vector_loads())
        {
            using _T = std::remove_cv_t<std::remove_pointer_t<decltype(__input.begin())>>;
            if constexpr (std::is_arithmetic_v<_T> && !std::is_same_v<_T, bool> &&
                          (sizeof(_T) == 1 || sizeof(_T) == 2 || sizeof(_T) == 4 || sizeof(_T) == 8))
            {
                const _T* const __piece_data = __input.begin() + __piece_begin;

                // Four elements a vector, two for 8-byte types, to stay within 16 bytes and be aligned as often
                constexpr std::uint32_t __vector_width = std::min<std::uint32_t>(4, 16 / sizeof(_T));
                using _V = sycl::vec<_T, __vector_width>;
                constexpr std::uint32_t __vector_bytes = sizeof(_V);
                const std::uint32_t __misalignment =
                    std::uint32_t(reinterpret_cast<std::uintptr_t>(__piece_data + __first) % __vector_bytes);

                // First vector-aligned index, at most __last
                const std::uint32_t __aligned_first = std::min<std::uint32_t>(
                    __last, __first + (__vector_bytes - __misalignment) % __vector_bytes / sizeof(_T));
                const std::uint32_t __num_vectors = (__last - __aligned_first) / __vector_width;
                if (__num_vectors >= _Tuning::__min_vectors)
                {
                    __by_vectors = true;
                    __active = std::min(__sub_group_size, __num_vectors);

                    auto __load_vector = [&](std::uint32_t __vector_index) -> _Acc {
                        _V __values;
                        __values.load(0, sycl::address_space_cast<sycl::access::address_space::generic_space,
                                                                  sycl::access::decorated::no>(
                                             __piece_data + __aligned_first + __vector_width * __vector_index));
                        if constexpr (__vector_width == 2)
                            return __reduce_pair<_Acc>(_T(__values[0]), _T(__values[1]), __binary_op);
                        else
                            return __reduce_four<_Acc>(_T(__values[0]), _T(__values[1]), _T(__values[2]),
                                                       _T(__values[3]), __binary_op);
                    };

                    if (__lane < __active)
                    {
                        __acc.__setup(__fold_strided(__load_vector(__lane), __lane + __active, __num_vectors, __active,
                                                     __load_vector, __binary_op));
                    }

                    // Unaligned head and tail, at most three elements each (one for 8 bytes), to lane 0
                    if (__lane == 0)
                    {
                        for (std::uint32_t __i = __first; __i < __aligned_first; ++__i)
                            __acc.__v = __reduce_pair<_Acc>(__acc.__v, __piece_data[__i], __binary_op);
                        for (std::uint32_t __i = __aligned_first + __vector_width * __num_vectors; __i < __last; ++__i)
                            __acc.__v = __reduce_pair<_Acc>(__acc.__v, __piece_data[__i], __binary_op);
                    }
                }
            }
        }

        if (!__by_vectors && __lane < __active)
        {
            const std::uint32_t __i = __first + __lane;

            __acc.__setup(__fold_strided(
                __reduce_pair<_Acc>(__element(__input, __piece_begin, __i),
                                    __element(__input, __piece_begin, __i + __active), __binary_op),
                __i + 2 * __active, __last, __active,
                [&](std::uint32_t __j) { return __element(__input, __piece_begin, __j); }, __binary_op));
        }

        if (__lane >= __active)
            __acc.__setup(__init);

        if (__active > 0)
            __acc.__v = __reduce_active_lanes<_Acc>(__sg, __sub_group_size, __acc.__v, __active, __binary_op);

        // A range of one element (no active lane) is that element; a segment start adds the init
        const _Acc __total = __active > 0 ? __acc.__v : _Acc(__element(__input, __piece_begin, __first));

        return __is_first ? __reduce_pair<_Acc>(__init, __total, __binary_op) : __total;
    }

    // Run of very short segments from __first_segment, a lane each, up to a longer one; empty and reversed ones are
    // left to __write_empty_segments. Returns the run's segment count and the end of its last segment
    template <typename _SubGroup, typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size>
    std::pair<std::uint32_t, _Size>
    __reduce_tiny_run(const _SubGroup __sg, const std::uint32_t __sub_group_size, const _InRange __input,
                      const _OffsetRange __offsets, const _OutRange __result, const _Size __input_size,
                      const _Size __num_segments, const _Size __first_segment, const _Size __first_begin,
                      const _Size __piece_begin, const _Size __piece_end) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;

        const std::uint32_t __lane = __sg.get_local_linear_id();
        const _Size __lane_segment = __first_segment + _Size(__lane);
        _Size __lane_begin = __first_begin;
        _Size __lane_end = __first_begin;
        bool __in_run = false;

        if (__lane_segment < __num_segments)
        {
            __lane_begin = __clamp_to_size_and_cast<_Size>(__offsets[__lane_segment], __input_size);
            __lane_end = __clamp_to_size_and_cast<_Size>(__offsets[__lane_segment + 1], __input_size);
            __in_run = __is_tiny(__lane_begin, __lane_end, __piece_begin, __piece_end);
        }

        // Run length: the first lane not in the run, or the sub-group size if all are
        const std::uint32_t __count =
            __dpl_sycl::__reduce_over_group(__sg, __in_run ? __sub_group_size : __lane, sycl::minimum<std::uint32_t>());

        if (__lane < __count && __lane_begin < __lane_end)
        {
            // Within the piece, whose size fits in 32 bits
            const std::uint32_t __begin_in_piece = std::uint32_t(__lane_begin - __piece_begin);
            const std::uint32_t __end_in_piece = std::uint32_t(__lane_end - __piece_begin);

            // One lane per tiny segment, hence stride 1
            __result[__lane_segment] = __fold_strided(
                __reduce_pair<_Acc>(__init, __element(__input, __piece_begin, __begin_in_piece), __binary_op),
                __begin_in_piece + 1, __end_in_piece, 1,
                [&](std::uint32_t __j) { return __element(__input, __piece_begin, __j); }, __binary_op);
        }

        return {__count, __dpl_sycl::__select_from_group(__sg, __lane_end, __count - 1)};
    }

    // Skips the empty segments from __first_segment, all at __begin, which __write_empty_segments writes; returns the
    // last of them
    template <typename _SubGroup, typename _OffsetRange, typename _Size>
    static _Size
    __skip_empty_run(const _SubGroup __sg, const _OffsetRange __offsets, const _Size __input_size,
                     const _Size __num_segments, const _Size __first_segment, const _Size __begin)
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;

        // The segment before the first offset after __begin is not empty, or the run reaches the last segment
        const _Size __after_run = __group_lower_bound<__segmented_reduce_known_sub_group_size()>(
            __sg, __first_segment, __num_segments + 1,
            [&](const _Size __i) { return __clamp_to_size_and_cast<_Size>(__offsets[__i], __input_size) <= __begin; });

        // Unsorted offsets (results unspecified) may end the search before __first_segment
        return std::max(__first_segment - 1, __after_run - 2);
    }

    // Empty and reversed segments get the init from the work-items of their index: each takes the same number of
    // segments, so that a long run of empty segments at one offset spreads over all the sub-groups, whatever their
    // sizes. The sub-group takes those of its work-items, which begin at the index __first_item of __num_items
    template <typename _SubGroup, typename _OffsetRange, typename _OutRange, typename _Size>
    void
    __write_empty_segments(const _SubGroup __sg, const std::uint32_t __sub_group_size, const _OffsetRange __offsets,
                           const _OutRange __result, const _Size __input_size, const _Size __num_segments,
                           const std::uint32_t __first_item, const std::uint32_t __num_items) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;

        const _Size __per_item = oneapi::dpl::__internal::__dpl_ceiling_div(__num_segments, _Size(__num_items));

        // At most __num_segments + __num_items: no overflow
        const _Size __first = std::min(__num_segments, _Size(__first_item) * __per_item);
        const _Size __last = std::min(__num_segments, _Size(__first_item + __sub_group_size) * __per_item);

        for (_Size __segment = __first + _Size(__sg.get_local_linear_id()); __segment < __last;
             __segment += _Size(__sub_group_size))
            if (__clamp_to_size_and_cast<_Size>(__offsets[__segment], __input_size) >=
                __clamp_to_size_and_cast<_Size>(__offsets[__segment + 1], __input_size))
                __result[__segment] = __init;
    }

    // Part [__begin, __end) of __segment in the piece: whole segments are written, empty ones are left to
    // __write_empty_segments; a part begun before the piece is its head, one going on past its end its tail
    template <typename _SubGroup, typename _InRange, typename _OutRange, typename _Size>
    void
    __reduce_segment_part(const _SubGroup __sg, const std::uint32_t __sub_group_size, const _InRange __input,
                          const _OutRange __result, const _Size __segment, const _Size __begin, const _Size __end,
                          const _Size __piece_begin, const _Size __piece_end, __piece_parts<_Size>& __parts) const
    {
        const std::uint32_t __lane = __sg.get_local_linear_id();
        const std::uint32_t __part_first = __begin > __piece_begin ? std::uint32_t(__begin - __piece_begin) : 0;
        const std::uint32_t __part_last =
            std::uint32_t(std::max(__piece_begin, std::min(__end, __piece_end)) - __piece_begin);

        if (__part_first < __part_last)
        {
            const bool __is_first = __begin >= __piece_begin;
            const _Acc __acc = __reduce_by_sub_group(__sg, __sub_group_size, __piece_begin, __part_first, __part_last,
                                                     __is_first, __input);

            const bool __ends_in_piece = __end <= __piece_end;

            if (__is_first)
            {
                if (__ends_in_piece && __lane == 0)
                    __result[__segment] = __acc;

                if (!__ends_in_piece)
                {
                    __parts.__tail.__setup(__acc);
                    __parts.__tail_segment = __segment;
                }
            }
            else
            {
                __parts.__head.__setup(__acc);
                __parts.__head_state = __ends_in_piece ? __segmented_reduce_head_state::__ends_in_piece
                                                       : __segmented_reduce_head_state::__goes_on;
            }
        }
    }

    // Walks the piece's segments, uniform across lanes, from the last one beginning before it (its head)
    template <typename _SubGroup, typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size>
    void
    __reduce_piece(const _SubGroup __sg, const std::uint32_t __sub_group_size, const _InRange __input,
                   const _OffsetRange __offsets, const _OutRange __result, const _Size __input_size,
                   const _Size __num_segments, const _Size __piece_begin, const _Size __piece_end,
                   __piece_parts<_Size>& __parts) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;

        // The last segment beginning before the piece, 0 for the first piece
        _Size __segment = std::max<_Size>(0, __group_lower_bound<__segmented_reduce_known_sub_group_size()>(
                                                 __sg, _Size{0}, __num_segments,
                                                 [&](const _Size __i) {
                                                     return __clamp_to_size_and_cast<_Size>(
                                                                __offsets[__i], __input_size) < __piece_begin;
                                                 }) -
                                                 1);

        // Each offset is loaded once, as a segment begins where the previous one ends; the walk ends at the piece end
        _Size __begin = __clamp_to_size_and_cast<_Size>(__offsets[__segment], __input_size);
        for (; __segment < __num_segments && __begin < __piece_end; ++__segment)
        {
            const _Size __end = __clamp_to_size_and_cast<_Size>(__offsets[__segment + 1], __input_size);
            if (__is_tiny(__begin, __end, __piece_begin, __piece_end))
            {
                const auto [__count, __run_end] =
                    __reduce_tiny_run(__sg, __sub_group_size, __input, __offsets, __result, __input_size,
                                      __num_segments, __segment, __begin, __piece_begin, __piece_end);

                // Continue after the run; its last segment may end the piece. __count >= 1, as __segment is tiny
                __segment += _Size(__count) - 1;

                // A sub-group of empty segments at __begin: their run may go on far, so the rest of it is skipped
                if (__count == __sub_group_size && __run_end == __begin)
                    __segment = __skip_empty_run(__sg, __offsets, __input_size, __num_segments, __segment + 1, __begin);

                __begin = __run_end;

                continue;
            }

            __reduce_segment_part(__sg, __sub_group_size, __input, __result, __segment, __begin, __end, __piece_begin,
                                  __piece_end, __parts);
            __begin = __end;
        }
    }

    // Piece parts for the second kernel, from lane 0
    template <typename _Size>
    static void
    __store_piece_parts(const std::uint32_t __lane, const std::uint32_t __piece, const _Size __num_segments,
                        const __piece_parts<_Size>& __parts, _Acc* const __heads, _Acc* const __tails,
                        _Size* const __tail_segment_of)
    {
        if (__lane == 0 && __parts.__head_state != __segmented_reduce_head_state::__none)
            __heads[__piece] = __parts.__head.__v;
        if (__lane == 0 && __parts.__tail_segment < __num_segments)
            __tails[__piece] = __parts.__tail.__v;
        if (__lane == 0)
            __tail_segment_of[__piece] = __parts.__tail_segment;
    }

    // Combine the pieces of a work-group in local memory. Piece i is that of sub-group i; the sub-groups from
    // __pieces_per_work_group on have none and write nothing, but reach the barrier. Lane j of sub-group 0 joins piece
    // j's tail with following heads (lane j + the sub-group size too, if there are more pieces than lanes), lane 0 the
    // work-group head; a segment past the work-group leaves its tail and that head to the second kernel
    template <typename _Size, typename _Local, typename _OutRange>
    void
    __combine_pieces_in_work_group(const sycl::nd_item<1> __item, const std::uint32_t __sub_group_size,
                                   const std::uint32_t __sg_id, const std::uint32_t __lane,
                                   const std::uint32_t __work_group_id, const std::uint32_t __pieces_per_work_group,
                                   const _Size __num_segments, const __piece_parts<_Size>& __parts,
                                   const _Local __local, const _OutRange __result, _Acc* const __heads,
                                   _Acc* const __tails, _Size* const __tail_segment_of) const
    {
        if (__lane == 0 && __sg_id < __pieces_per_work_group)
        {
            if (__parts.__head_state != __segmented_reduce_head_state::__none)
                __local.__loc_heads_tails_acc[__sg_id] = __parts.__head.__v;
            if (__parts.__tail_segment < __num_segments)
                __local.__loc_heads_tails_acc[__pieces_per_work_group + __sg_id] = __parts.__tail.__v;
            __local.__loc_tail_segments_acc[__sg_id] = __parts.__tail_segment;
            __local.__loc_head_states_acc[__sg_id] = __parts.__head_state;
        }

        // No tail unless found below; the barrier orders this before the writes after it
        if (__sg_id == 0 && __lane == 0)
            __tail_segment_of[__work_group_id] = __num_segments;

        sycl::group_barrier(__item.get_group());
        if (__sg_id != 0)
            return;

        // Folds the heads from __piece on into __acc while the segment goes on; returns the state it stops at
        auto __chain = [&](_Acc& __acc, __segmented_reduce_head_state __state, std::uint32_t __piece) {
            for (; __state == __segmented_reduce_head_state::__goes_on && __piece < __pieces_per_work_group; ++__piece)
            {
                __state = __local.__loc_head_states_acc[__piece];
                if (__state != __segmented_reduce_head_state::__none)
                    __acc = __reduce_pair<_Acc>(__acc, __local.__loc_heads_tails_acc[__piece], __binary_op);
            }
            return __state;
        };

        for (std::uint32_t __tail_piece = __lane; __tail_piece < __pieces_per_work_group;
             __tail_piece += __sub_group_size)
        {
            const _Size __tail_segment = __local.__loc_tail_segments_acc[__tail_piece];
            if (__tail_segment < __num_segments)
            {
                _Acc __acc = __local.__loc_heads_tails_acc[__pieces_per_work_group + __tail_piece];
                const __segmented_reduce_head_state __state =
                    __chain(__acc, __segmented_reduce_head_state::__goes_on, __tail_piece + 1);

                if (__state == __segmented_reduce_head_state::__ends_in_piece)
                    __result[__tail_segment] = __acc;

                if (__state != __segmented_reduce_head_state::__ends_in_piece)
                {
                    __tails[__work_group_id] = __acc;
                    __tail_segment_of[__work_group_id] = __tail_segment;
                }
            }
        }

        if (__lane == 0 && __local.__loc_head_states_acc[0] != __segmented_reduce_head_state::__none)
        {
            _Acc __acc = __local.__loc_heads_tails_acc[0];
            __chain(__acc, __local.__loc_head_states_acc[0], 1);
            __heads[__work_group_id] = __acc;
        }
    }

    // Second kernel for __unit, by its sub-group: the unit's tail with the following heads its segment covers
    template <typename _SubGroup, typename _OffsetRange, typename _OutRange, typename _Size>
    void
    __combine_tail_with_heads(const _SubGroup __sg, const std::uint32_t __sub_group_size, const _OffsetRange __offsets,
                              const _OutRange __result, const _Size __input_size, const _Size __num_segments,
                              const std::uint32_t __unit, const std::size_t __num_units, const std::size_t __unit_size,
                              const _Size* const __tail_segment_of, const _Acc* const __heads) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;

        const std::uint32_t __lane = __sg.get_local_linear_id();

        const _Size __tail_segment = __tail_segment_of[__unit];
        if (__tail_segment >= __num_segments)
            return;

        // Tails follow the heads in the storage; the tail loads with its segment end, so neither waits for the other
        const _Acc __tail = (__heads + __num_units)[__unit];
        const _Size __segment_end = __clamp_to_size_and_cast<_Size>(__offsets[__tail_segment + 1], __input_size);
        // Units after this one up to the one holding the segment's last element
        const std::uint32_t __num_heads = std::uint32_t(std::size_t(__segment_end - 1) / __unit_size) - __unit;
        if (__num_heads == 0 && __lane == 0)
            __result[__tail_segment] = __tail;
        if (__num_heads == 0)
            return;

        // Following heads, one per lane, then by four; heads are accumulators, so a lane may start from one alone; idle
        // lanes hold the tail, unused
        const _Acc* const __first_head = __heads + (__unit + 1);

        _Acc __acc = __fold_strided(
            __lane < __num_heads ? __first_head[__lane] : __tail, __lane + __sub_group_size, __num_heads,
            __sub_group_size, [&](std::uint32_t __head_index) { return __first_head[__head_index]; }, __binary_op);

        __acc = __reduce_active_lanes<_Acc>(__sg, __sub_group_size, __acc, std::min(__num_heads, __sub_group_size),
                                            __binary_op);

        if (__lane == 0)
            __result[__tail_segment] = __reduce_pair<_Acc>(__tail, __acc, __binary_op);
    }
};

// GPU, arithmetic types, small input: one kernel, a work-group per segment; empty, out-of-input or reversed
// segments get the init
struct __segmented_reduce_work_group_tuning
{
    // Up to this many elements, a single kernel with a work-group per segment (or a sub-group per segment, see
    // __segmented_reduce_sub_group_tuning) beats the search and the second kernel of the flat path, whatever the
    // segment lengths; larger inputs take the flat path, whose pieces do not depend on them. Positions within a
    // segment then fit in 32 bits
    static constexpr std::size_t __max_input_size = std::size_t(1) << 16;
    static_assert(__max_input_size <= std::numeric_limits<std::uint32_t>::max());

    // Up to this many segments of such an input, also for a sub-group per segment
    static constexpr std::size_t __max_segments = std::size_t(1) << 14;

    // Up to this many elements, a work-group of a power of two about the average segment length
    static constexpr std::size_t __max_fitted_input_size = std::size_t(1) << 12;

    // Up to this many segments per GPU core of at least this average length, a larger work-group spreads each segment
    // over more work-items while the device would otherwise stay mostly idle; with about as many segments as the device
    // runs work-groups at once, the larger work-groups are slower
    static constexpr std::size_t __large_work_group_size = 1024;
    static constexpr std::size_t __min_large_average_length = 1024;
    static constexpr std::size_t __max_large_segments_per_core = 2;

    // Beyond the small inputs, up to this many elements, the per-segment paths take the inputs that the rules below
    // choose, guarded: a segment longer than a cap is left unreduced and the flat path then reduces them all. The
    // single kernel is faster there, but its time follows the longest segment, which the dispatch cannot see
    static constexpr std::size_t __max_guarded_input_size = std::size_t(1) << 23;

    // The cap of a work-group: its time on a capped segment stays within about twice that of the flat path on such
    // inputs, and the rerun of the flat path costs a host read of the flag but no extra device command
    static constexpr std::size_t __max_guarded_segment_length = std::size_t(1) << 17;

    // Guarded inputs of at least this many segments: a work-group per segment for few elements and segments per
    // hardware thread, or for a few segments per GPU core of at most a few thousand elements on average. Longer
    // averages stay on the flat path: among few long segments a giant one is likely, and then the guard pays the
    // kernel and the rerun
    static constexpr std::size_t __min_guarded_segments = 16;
    static constexpr std::size_t __max_input_size_per_thread = 4;
    static constexpr std::size_t __max_mid_input_size_per_thread = 512;
    static constexpr std::size_t __max_mid_average_length = 4096;
    static constexpr std::size_t __max_segments_per_core = 40;

    static bool
    __applies(const sycl::queue& __q, const std::size_t __input_size, const std::size_t __num_segments)
    {
        // More segments launch more work-groups than the flat path needs work-items
        if (__input_size <= __max_input_size)
            return __num_segments <= __max_segments;

        return __input_size <= __max_guarded_input_size && __applies_guarded(__q, __input_size, __num_segments);
    }

    // The longest segment that a work-group reduces; none is longer than a small input, so it needs no guard
    static std::size_t
    __max_segment_length(const std::size_t __input_size)
    {
        return __input_size <= __max_input_size ? __input_size : __max_guarded_segment_length;
    }

    static bool
    __applies_guarded(const sycl::queue& __q, const std::size_t __input_size, const std::size_t __num_segments)
    {
        if (__num_segments < __min_guarded_segments)
            return false;

        const oneapi::dpl::__internal::__device_compute_units __compute_units(__q);
        const std::size_t __max_input_size_beyond = __max_input_size_per_thread * __compute_units.__hw_threads;
        if (__input_size <= __max_input_size_beyond && __num_segments <= __max_input_size_beyond)
            return true;

        return __input_size <= __max_mid_input_size_per_thread * __compute_units.__hw_threads &&
               __input_size <= __max_mid_average_length * __num_segments &&
               __num_segments <= __max_segments_per_core * __compute_units.__num_xe_cores;
    }

    // A power of two about the average segment length within the bounds; the largest beyond small inputs, and a larger
    // one for few long segments
    static std::size_t
    __work_group_size(const sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes,
                      const std::size_t __input_size, const std::size_t __num_segments)
    {
        // A work-group is at least one sub-group of the largest supported size, a multiple of it
        const std::size_t __max_sub_group_size = __sub_group_sizes.second;
        const std::size_t __largest_work_group_size =
            __segmented_reduce_flat_tuning::__compute_max_work_group_size(__q, __sub_group_sizes);
        if (__input_size > __max_fitted_input_size && __input_size >= __min_large_average_length * __num_segments)
        {
            const oneapi::dpl::__internal::__device_compute_units __compute_units(__q);
            if (__num_segments <= __max_large_segments_per_core * __compute_units.__num_xe_cores)
                return std::max(__max_sub_group_size,
                                oneapi::dpl::__internal::__max_work_group_size(__q, __large_work_group_size) /
                                    __max_sub_group_size * __max_sub_group_size);
        }
        if (__input_size > __max_fitted_input_size)
            return __largest_work_group_size;

        const std::size_t __average = oneapi::dpl::__internal::__dpl_ceiling_div(__input_size, __num_segments);
        // Rounded up to a multiple of the largest sub-group size, as is the largest work-group
        return std::min(__largest_work_group_size,
                        oneapi::dpl::__internal::__dpl_ceiling_div(
                            std::max(__max_sub_group_size, oneapi::dpl::__internal::__dpl_bit_ceil(__average)),
                            __max_sub_group_size) *
                            __max_sub_group_size);
    }
};

// A slot of the local memory of the work-group per segment path: the partial of a sub-group, and in slot 0 also the
// number of active sub-groups where their size is not known at compile time. One accessor for both, as a second
// one costs a measurable share of the time of small inputs
template <typename _Acc>
struct __segmented_reduce_work_group_slot
{
    _Acc __partial;
    std::uint32_t __num_active_sub_groups = {};
};

template <typename... _Name>
class __segmented_reduce_work_group_kernel;
template <typename... _Name>
class __segmented_reduce_work_group_capped_kernel;

template <typename _Acc, typename _KernelName, typename _CappedKernelName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_work_group_submitter;

template <typename _Acc, typename... _Name, typename... _CappedName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_work_group_submitter<_Acc, __internal::__optional_kernel_name<_Name...>,
                                               __internal::__optional_kernel_name<_CappedName...>, _BinaryOperation,
                                               _Tuning>
{
    static_assert(std::is_arithmetic_v<_Acc>, "the work-group per segment path takes arithmetic accumulators only");

    _Acc __init; // init converted to _Acc
    mutable _BinaryOperation __binary_op;

    // Returns false if a segment was longer than the cap and left unreduced: the flat path then reduces all of them
    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size>
    bool
    operator()(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes, _InRange&& __input,
               _OffsetRange&& __offsets, _OutRange&& __result, const _Size __input_size,
               const _Size __num_segments) const
    {
        const std::uint32_t __work_group_size =
            _Tuning::__work_group_size(__q, __sub_group_sizes, __input_size, __num_segments);
        // A partial per sub-group, at most as many as the smallest supported size gives
        const std::uint32_t __min_sub_group_size = __sub_group_sizes.first;
        const std::uint32_t __max_sub_groups = __work_group_size / __min_sub_group_size;
        const sycl::nd_range<1> __range(sycl::range<1>(std::size_t(__num_segments) * __work_group_size),
                                        sycl::range<1>(__work_group_size));
        const std::size_t __max_length = _Tuning::__max_segment_length(__input_size);

        // No segment is longer than the input: no cap, no flag
        if (std::size_t(__input_size) <= __max_length)
        {
            sycl::event __event = __q.submit([&](sycl::handler& __cgh) {
                oneapi::dpl::__ranges::__require_access(__cgh, __input, __offsets, __result);
                __dpl_sycl::__local_accessor<__segmented_reduce_work_group_slot<_Acc>> __loc_slots_acc(
                    sycl::range<1>(__max_sub_groups), __cgh);

                __cgh.parallel_for<_Name...>(
                    __range, [=, *this](sycl::nd_item<1> __item)
                                 [[_ONEDPL_SYCL_REQD_SUB_GROUP_SIZE_IF_SUPPORTED(__get_req_sub_group_size_device())]] {
                                     __reduce_segment(__item, __work_group_size, __min_sub_group_size, __input,
                                                      __offsets, __result, __input_size, __loc_slots_acc,
                                                      /*__max_length*/ __input_size, /*__raise_flag*/ [] {});
                                 });
            });

            // Wait: the algorithm has no asynchronous interface
            __event.wait_and_throw();

            return true;
        }

        __segmented_reduce_long_segment_flag __flag(__q);
        sycl::event __event = __q.submit([&](sycl::handler& __cgh) {
            oneapi::dpl::__ranges::__require_access(__cgh, __input, __offsets, __result);
            __dpl_sycl::__local_accessor<__segmented_reduce_work_group_slot<_Acc>> __loc_slots_acc(
                sycl::range<1>(__max_sub_groups), __cgh);
            auto __flag_acc = __get_result_accessor(sycl::write_only, __flag, __cgh);
            const _Size __max_length_size = _Size(__max_length);

            __cgh.depends_on(__flag.__zero_done);

            __cgh.parallel_for<_CappedName...>(
                __range, [=, *this](sycl::nd_item<1> __item)
                             [[_ONEDPL_SYCL_REQD_SUB_GROUP_SIZE_IF_SUPPORTED(__get_req_sub_group_size_device())]] {
                                 __reduce_segment(__item, __work_group_size, __min_sub_group_size, __input, __offsets,
                                                  __result, __input_size, __loc_slots_acc, __max_length_size,
                                                  [&] { __flag_acc.__data()[0] = true; });
                             });
        });

        // Wait: the algorithm has no asynchronous interface
        __event.wait_and_throw();

        return !__flag.__load();
    }

  private:
    // The segment of the work-group; one longer than __max_length only calls __raise_flag, by work-item 0
    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size, typename _Local,
              typename _RaiseFlag>
    void
    __reduce_segment(const sycl::nd_item<1> __item, const std::uint32_t __work_group_size,
                     const std::uint32_t __min_sub_group_size, const _InRange __input, const _OffsetRange __offsets,
                     const _OutRange __result, const _Size __input_size, const _Local __loc_slots_acc,
                     const _Size __max_length, _RaiseFlag __raise_flag) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;

        const std::uint32_t __segment = __item.get_group(0);
        const std::uint32_t __local_id = __item.get_local_id(0);

        const _Size __begin = __clamp_to_size_and_cast<_Size>(__offsets[__segment], __input_size);
        const _Size __end = __clamp_to_size_and_cast<_Size>(__offsets[__segment + 1], __input_size);

        // Uniform across the work-group, so it leaves before any barrier
        if (__begin >= __end)
        {
            if (__local_id == 0)
                __result[__segment] = __init;
            return;
        }

        // Uniform across the work-group too; the flat path reduces the segment
        if (__end - __begin > __max_length)
        {
            if (__local_id == 0)
                __raise_flag();
            return;
        }

        // Work-item 0 starts from op(init, first); those past the length start from the first,
        // skipped below
        const std::uint32_t __length = __end - __begin;
        const std::uint32_t __first = __local_id < __length ? __local_id : 0;
        _Acc __acc = __local_id == 0 ? __reduce_pair<_Acc>(__init, __input[__begin], __binary_op)
                                     : _Acc(__input[__begin + __first]);
        // Up to two work-groups long, at most one more element a work-item:
        // a plain step is cheaper than the fold
        if (__length > 2 * __work_group_size)
            __acc = __fold_strided(
                __acc, __local_id + __work_group_size, __length, __work_group_size,
                [&](std::uint32_t __i) { return __input[__begin + __i]; }, __binary_op);
        else if (__local_id + __work_group_size < __length)
            __acc = __reduce_pair<_Acc>(__acc, __input[__begin + __local_id + __work_group_size], __binary_op);

        const auto __sg = __item.get_sub_group();
        const std::uint32_t __sg_size = __get_actual_sub_group_size(__sg);
        const std::uint32_t __sg_id = __sg.get_group_linear_id();
        const std::uint32_t __items = std::min(__length, __work_group_size);
        const std::uint32_t __sg_first = __get_sub_group_base(__item);
        const std::uint32_t __active = __items > __sg_first ? std::min(__sg_size, __items - __sg_first) : 0;
        __acc = __reduce_active_lanes<_Acc>(__sg, __sg_size, __acc, __active, __binary_op);

        // The condition is uniform across the work-group, as the barrier needs. Up to this many active work-items are
        // all in the first sub-group, whose size is the known one or else at least the smallest supported size, so they
        // need no barrier
        constexpr std::uint32_t __known_sub_group_size = __segmented_reduce_known_sub_group_size();
        const std::uint32_t __first_sub_group_items =
            __known_sub_group_size != 0 ? __known_sub_group_size : __min_sub_group_size;
        if (__items > __first_sub_group_items)
        {
            if (__active > 0 && __sg.get_local_linear_id() == 0)
                __loc_slots_acc[__sg_id].__partial = __acc;

            // The active sub-groups are the first ones, up to the one of the last active work-item; of a known size
            // their number needs no local memory
            if constexpr (__known_sub_group_size == 0)
            {
                if (__local_id == __items - 1)
                    __loc_slots_acc[0].__num_active_sub_groups = __sg_id + 1;
            }

            sycl::group_barrier(__item.get_group());

            if (__sg_id == 0)
            {
                const std::uint32_t __lane = __sg.get_local_linear_id();
                const std::uint32_t __num_active_sub_groups =
                    __known_sub_group_size != 0
                        ? oneapi::dpl::__internal::__dpl_ceiling_div(__items, __known_sub_group_size)
                        : __loc_slots_acc[0].__num_active_sub_groups;
                // A lane takes the partials of the sub-groups __lane, __lane + the size, ...; inactive lanes read slot
                // 0 to stay in bounds, their values are not used
                __acc = __fold_strided(
                    __loc_slots_acc[__lane < __num_active_sub_groups ? __lane : 0].__partial, __lane + __sg_size,
                    __num_active_sub_groups, __sg_size,
                    [&](std::uint32_t __i) { return __loc_slots_acc[__i].__partial; }, __binary_op);
                __acc = __reduce_active_lanes<_Acc>(__sg, __sg_size, __acc,
                                                    std::min(__num_active_sub_groups, __sg_size), __binary_op);
            }
        }

        if (__local_id == 0)
            __result[__segment] = __acc;
    }
};

// A sub-group per segment: one kernel without local memory or barriers, where a work-group per segment leaves most of
// its work-items idle. For the small inputs of the work-group path with many segments, of at most 128 elements on
// average; beyond them, guarded as the work-group path is, for many segments of tens to about a thousand elements on
// average
struct __segmented_reduce_sub_group_tuning
{
    // Fewer segments leave the device underused
    static constexpr std::size_t __min_segments = 512;

    // Guarded inputs: also fewer segments leave the device underused, and one long segment among them would hold up the
    // kernel
    static constexpr std::size_t __min_guarded_average_length = 64;
    static constexpr std::size_t __max_guarded_average_length = 1024;
    static constexpr std::size_t __min_guarded_segments = 1024;

    // The cap of a sub-group: its time on a capped segment stays within about twice that of the flat path on the
    // guarded inputs, and the rerun of the flat path costs a host read of the flag but no extra device command
    static constexpr std::size_t __max_guarded_segment_length = std::size_t(1) << 15;

    static bool
    __applies(const std::size_t __input_size, const std::size_t __num_segments)
    {
        if (__input_size <= __segmented_reduce_work_group_tuning::__max_input_size)
            return __num_segments >= __min_segments &&
                   __num_segments <= __segmented_reduce_work_group_tuning::__max_segments;

        return __input_size <= __segmented_reduce_work_group_tuning::__max_guarded_input_size &&
               __num_segments >= __min_guarded_segments &&
               __input_size >= __min_guarded_average_length * __num_segments &&
               __input_size <= __max_guarded_average_length * __num_segments;
    }

    // The longest segment that a sub-group reduces; none is longer than a small input, so it needs no guard
    static std::size_t
    __max_segment_length(const std::size_t __input_size)
    {
        return __input_size <= __segmented_reduce_work_group_tuning::__max_input_size ? __input_size
                                                                                      : __max_guarded_segment_length;
    }
};

template <typename... _Name>
class __segmented_reduce_sub_group_kernel;
template <typename... _Name>
class __segmented_reduce_sub_group_capped_kernel;

template <typename _Acc, typename _KernelName, typename _CappedKernelName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_sub_group_submitter;

template <typename _Acc, typename... _Name, typename... _CappedName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_sub_group_submitter<_Acc, __internal::__optional_kernel_name<_Name...>,
                                              __internal::__optional_kernel_name<_CappedName...>, _BinaryOperation,
                                              _Tuning>
{
    static_assert(std::is_arithmetic_v<_Acc>, "the sub-group per segment path takes arithmetic accumulators only");

    _Acc __init; // init converted to _Acc
    mutable _BinaryOperation __binary_op;

    // Returns false if a segment was longer than the cap and left unreduced: the flat path then reduces all of them
    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size>
    bool
    operator()(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes, _InRange&& __input,
               _OffsetRange&& __offsets, _OutRange&& __result, const _Size __input_size,
               const _Size __num_segments) const
    {
        const std::uint32_t __work_group_size =
            __segmented_reduce_flat_tuning::__compute_max_work_group_size(__q, __sub_group_sizes);
        // A work-group takes as many segments as it has sub-groups of the largest supported size; it has at least that
        // many, whatever sizes they take, and the surplus ones idle
        const std::uint32_t __segments_per_work_group = __work_group_size / __sub_group_sizes.second;
        const std::size_t __num_work_groups =
            oneapi::dpl::__internal::__dpl_ceiling_div(std::size_t(__num_segments), __segments_per_work_group);
        const sycl::nd_range<1> __range(sycl::range<1>(__num_work_groups * __work_group_size),
                                        sycl::range<1>(__work_group_size));
        const std::size_t __max_length = _Tuning::__max_segment_length(__input_size);

        // No segment is longer than the input: no cap, no flag
        if (std::size_t(__input_size) <= __max_length)
        {
            sycl::event __event = __q.submit([&](sycl::handler& __cgh) {
                oneapi::dpl::__ranges::__require_access(__cgh, __input, __offsets, __result);

                __cgh.parallel_for<_Name...>(
                    __range, [=, *this](sycl::nd_item<1> __item)
                                 [[_ONEDPL_SYCL_REQD_SUB_GROUP_SIZE_IF_SUPPORTED(__get_req_sub_group_size_device())]] {
                                     __reduce_segment(__item, __segments_per_work_group, __input, __offsets, __result,
                                                      __input_size, __num_segments, /*__max_length*/ __input_size,
                                                      /*__raise_flag*/ [] {});
                                 });
            });

            // Wait: the algorithm has no asynchronous interface
            __event.wait_and_throw();

            return true;
        }

        __segmented_reduce_long_segment_flag __flag(__q);
        sycl::event __event = __q.submit([&](sycl::handler& __cgh) {
            oneapi::dpl::__ranges::__require_access(__cgh, __input, __offsets, __result);
            auto __flag_acc = __get_result_accessor(sycl::write_only, __flag, __cgh);
            const _Size __max_length_size = _Size(__max_length);

            __cgh.depends_on(__flag.__zero_done);

            __cgh.parallel_for<_CappedName...>(
                __range, [=, *this](sycl::nd_item<1> __item)
                             [[_ONEDPL_SYCL_REQD_SUB_GROUP_SIZE_IF_SUPPORTED(__get_req_sub_group_size_device())]] {
                                 __reduce_segment(__item, __segments_per_work_group, __input, __offsets, __result,
                                                  __input_size, __num_segments, __max_length_size,
                                                  [&] { __flag_acc.__data()[0] = true; });
                             });
        });

        // Wait: the algorithm has no asynchronous interface
        __event.wait_and_throw();

        return !__flag.__load();
    }

  private:
    // The segment of the sub-group; one longer than __max_length only calls __raise_flag, by lane 0. The sub-groups
    // beyond the segments of their work-group idle
    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size, typename _RaiseFlag>
    void
    __reduce_segment(const sycl::nd_item<1> __item, const std::uint32_t __segments_per_work_group,
                     const _InRange __input, const _OffsetRange __offsets, const _OutRange __result,
                     const _Size __input_size, const _Size __num_segments, const _Size __max_length,
                     _RaiseFlag __raise_flag) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;

        const auto __sg = __item.get_sub_group();
        const std::uint32_t __sg_size = __get_actual_sub_group_size(__sg);
        const std::uint32_t __lane = __sg.get_local_linear_id();
        const std::uint32_t __sg_id = __sg.get_group_linear_id();
        const std::size_t __segment = __item.get_group(0) * std::size_t(__segments_per_work_group) + __sg_id;

        // Uniform across the sub-group, which needs no other one
        if (__sg_id >= __segments_per_work_group || __segment >= std::size_t(__num_segments))
            return;

        const _Size __begin = __clamp_to_size_and_cast<_Size>(__offsets[__segment], __input_size);
        const _Size __end = __clamp_to_size_and_cast<_Size>(__offsets[__segment + 1], __input_size);
        if (__begin >= __end)
        {
            if (__lane == 0)
                __result[__segment] = __init;
            return;
        }

        // The flat path reduces the segment
        if (__end - __begin > __max_length)
        {
            if (__lane == 0)
                __raise_flag();
            return;
        }

        // Lane 0 starts from op(init, first); those past the length start from the first, skipped below
        const std::uint32_t __length = __end - __begin;
        const std::uint32_t __first = __lane < __length ? __lane : 0;
        _Acc __acc =
            __lane == 0 ? __reduce_pair<_Acc>(__init, __input[__begin], __binary_op) : _Acc(__input[__begin + __first]);
        __acc = __fold_strided(
            __acc, __lane + __sg_size, __length, __sg_size, [&](std::uint32_t __i) { return __input[__begin + __i]; },
            __binary_op);
        __acc = __reduce_active_lanes<_Acc>(__sg, __sg_size, __acc, std::min(__length, __sg_size), __binary_op);

        if (__lane == 0)
            __result[__segment] = __acc;
    }
};

template <typename _Name>
class __segmented_reduce_scan_wrapper;
template <typename _Name>
class __segmented_reduce_chunk_wrapper;
template <typename _Name>
class __segmented_reduce_combine_wrapper;
template <typename _Name>
class __segmented_reduce_init_wrapper;

// Writes the init into every result: the input is empty, or the offsets give no element to any segment
template <typename _BackendTag, typename _ExecutionPolicy, typename _Range, typename _Size, typename _Acc>
void
__parallel_reduce_by_segment_offsets_fill(_BackendTag, _ExecutionPolicy&& __exec, _Range&& __result,
                                          _Size __num_segments, const _Acc& __init)
{
    using _Fill = oneapi::dpl::__internal::__brick_fill<oneapi::dpl::__internal::__hetero_tag<_BackendTag>, _Acc>;
    // Separate kernel name, as the same call also instantiates the reduction kernel
    __parallel_for(_BackendTag{},
                   make_wrapped_policy<__segmented_reduce_fill_wrapper>(std::forward<_ExecutionPolicy>(__exec)),
                   unseq_backend::walk_n_vectors_or_scalars<_Fill>(_Fill{__init}, __num_segments), __num_segments,
                   std::forward<_Range>(__result))
        .event()
        .wait_and_throw();
}

// Reduces the segments of [0, __input_size) given by __num_segments + 1 offsets into __num_segments results
template <typename _Acc, typename _ChunkTuning = __segmented_reduce_chunk_tuning,
          typename _FlatTuning = __segmented_reduce_flat_tuning,
          typename _WorkGroupTuning = __segmented_reduce_work_group_tuning,
          typename _SubGroupTuning = __segmented_reduce_sub_group_tuning>
struct __parallel_reduce_by_segment_offsets
{
    template <typename _BackendTag, typename _ExecutionPolicy, typename _InRange, typename _OffsetRange,
              typename _OutRange, typename _Size, typename _BinaryOperation>
    void
    operator()(_BackendTag, _ExecutionPolicy&& __exec, _InRange&& __input, _OffsetRange&& __offsets,
               _OutRange&& __result, const _Size __input_size, const _Size __num_segments, const _Acc __init,
               _BinaryOperation __binary_op) const
    {
        // Segment lengths and index steps may go negative before they are clamped
        static_assert(std::is_signed_v<_Size>, "The size type must be signed");

        // No segments and an empty input are handled by the caller; the divisions below need both sizes positive
        assert(__num_segments > 0 && __input_size > 0);

        sycl::queue __q = __exec.queue();
        const sycl::device __device = __q.get_device();
        const bool __is_gpu = __device.is_gpu();

        if (__try_reduce_on_gpu(_BackendTag{}, __exec, __q, __is_gpu, __input, __offsets, __result, __input_size,
                                __num_segments, __init, __binary_op))
            return;

        if (__try_reduce_without_device_scope_atomics(_BackendTag{}, __exec, __q, __device, __is_gpu, __input,
                                                      __offsets, __result, __input_size, __num_segments, __init,
                                                      __binary_op))
            return;

        __reduce_short_and_long_segments(_BackendTag{}, __exec, __q, __is_gpu, __input, __offsets, __result,
                                         __input_size, __num_segments, __init, __binary_op);
    }

  private:
    // Arithmetic input and accumulator on a GPU with supported sub-group sizes use the sub-group, work-group or flat
    // path; use 32-bit indices when safe.
    template <typename _BackendTag, typename _ExecutionPolicy, typename _InRange, typename _OffsetRange,
              typename _OutRange, typename _Size, typename _BinaryOperation>
    static bool
    __try_reduce_on_gpu(_BackendTag, _ExecutionPolicy&&, sycl::queue& __q, const bool __is_gpu, _InRange& __input,
                        _OffsetRange& __offsets, _OutRange& __result, const _Size __input_size,
                        const _Size __num_segments, const _Acc& __init, _BinaryOperation __binary_op)
    {
        if constexpr (std::is_arithmetic_v<_Acc> &&
                      std::is_arithmetic_v<oneapi::dpl::__internal::__value_t<std::decay_t<_InRange>>>)
        {
            // Like reduce-then-scan, the GPU paths take any non-empty list of sub-group sizes, queried once per call
            const __segmented_reduce_sub_group_sizes __sub_group_sizes =
                __is_gpu ? oneapi::dpl::__internal::__min_max_sub_group_size(__q)
                         : __segmented_reduce_sub_group_sizes(0, 0);
            if (__sub_group_sizes.second != 0)
            {
                using _CustomName = oneapi::dpl::__internal::__policy_kernel_name<_ExecutionPolicy>;

                // 32-bit index arithmetic when the sizes allow it, with room for sums past __input_size and
                // __num_segments: GPUs emulate 64-bit ones
                using _Index32 = std::int32_t;
                if constexpr (sizeof(_Size) > sizeof(_Index32))
                {
                    constexpr _Size __index32_max = std::numeric_limits<_Index32>::max() / 2;
                    if (__input_size <= __index32_max && __num_segments <= __index32_max)
                    {
                        __reduce_on_gpu<_CustomName>(__q, __sub_group_sizes, __input, __offsets, __result,
                                                     _Index32(__input_size), _Index32(__num_segments), __init,
                                                     __binary_op);
                        return true;
                    }
                }

                __reduce_on_gpu<_CustomName>(__q, __sub_group_sizes, __input, __offsets, __result, __input_size,
                                             __num_segments, __init, __binary_op);
                return true;
            }
        }

        return false;
    }

    // Without device-scope atomics, initialize all outputs and reduce the input in chunks.
    template <typename _BackendTag, typename _ExecutionPolicy, typename _InRange, typename _OffsetRange,
              typename _OutRange, typename _Size, typename _BinaryOperation>
    static bool
    __try_reduce_without_device_scope_atomics(_BackendTag, _ExecutionPolicy&& __exec, sycl::queue& __q,
                                              const sycl::device& __device, const bool __is_gpu, _InRange& __input,
                                              _OffsetRange& __offsets, _OutRange& __result, const _Size __input_size,
                                              const _Size __num_segments, const _Acc& __init,
                                              _BinaryOperation __binary_op)
    {
        if (oneapi::dpl::__internal::__has_device_scope_atomics(__device))
            return false;

        // Then the longest length is not reported: init for the empty segments, all the others in chunks
        __parallel_reduce_by_segment_offsets_fill(_BackendTag{},
                                                  make_wrapped_policy<__segmented_reduce_init_wrapper>(__exec),
                                                  __result, std::size_t(__num_segments), __init);
        __reduce_in_chunks(_BackendTag{}, __exec, __q, __is_gpu, __input, __offsets, __result, __input_size,
                           __num_segments, __init, __binary_op, _Size{0}, __input_size, __num_segments);

        return true;
    }

    // Reduce short segments per work-item; split longer segments into chunks and combine their partial results.
    template <typename _BackendTag, typename _ExecutionPolicy, typename _InRange, typename _OffsetRange,
              typename _OutRange, typename _Size, typename _BinaryOperation>
    static void
    __reduce_short_and_long_segments(_BackendTag, _ExecutionPolicy&& __exec, sycl::queue& __q, const bool __is_gpu,
                                     _InRange& __input, _OffsetRange& __offsets, _OutRange& __result,
                                     const _Size __input_size, const _Size __num_segments, const _Acc& __init,
                                     _BinaryOperation __binary_op)
    {
        // Short segments by a work-item each, which also writes the empty ones; the longer ones in chunks
        const _Size __short_segment_max = _ChunkTuning::__short_segment_max(__is_gpu);
        const _Size __max_length =
            __reduce_short_segments(_BackendTag{}, __exec, __q, __input, __offsets, __result, __input_size,
                                    __num_segments, __short_segment_max, __init, __binary_op);
        // At most __input_size / __short_segment_max segments are longer than __short_segment_max
        if (__max_length > 0)
            __reduce_in_chunks(_BackendTag{}, __exec, __q, __is_gpu, __input, __offsets, __result, __input_size,
                               __num_segments, __init, __binary_op, __short_segment_max, __max_length,
                               __input_size / __short_segment_max);
    }

    // GPU, arithmetic types: a work-group or a sub-group per segment for a small or mid-size input, else pieces of the
    // input independent of the segments. The kernel names include the index type, which the caller chooses by the sizes
    template <typename _CustomName, typename _InRange, typename _OffsetRange, typename _OutRange, typename _Index,
              typename _BinaryOperation>
    static void
    __reduce_on_gpu(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes, _InRange& __input,
                    _OffsetRange& __offsets, _OutRange& __result, const _Index __input_size,
                    const _Index __num_segments, const _Acc& __init, _BinaryOperation __binary_op)
    {
        // Both per-segment paths leave a segment longer than their cap to the flat path, which then reduces all
        if (_SubGroupTuning::__applies(__input_size, __num_segments))
        {
            using _SubGroupKernel =
                __internal::__kernel_name_provider<__segmented_reduce_sub_group_kernel<_CustomName, _Index>>;
            using _SubGroupCappedKernel =
                __internal::__kernel_name_provider<__segmented_reduce_sub_group_capped_kernel<_CustomName, _Index>>;
            if (__segmented_reduce_sub_group_submitter<_Acc, _SubGroupKernel, _SubGroupCappedKernel, _BinaryOperation,
                                                       _SubGroupTuning>{__init, __binary_op}(
                    __q, __sub_group_sizes, __input, __offsets, __result, __input_size, __num_segments))
                return;
        }
        else if (_WorkGroupTuning::__applies(__q, __input_size, __num_segments))
        {
            using _WorkGroupKernel =
                __internal::__kernel_name_provider<__segmented_reduce_work_group_kernel<_CustomName, _Index>>;
            using _WorkGroupCappedKernel =
                __internal::__kernel_name_provider<__segmented_reduce_work_group_capped_kernel<_CustomName, _Index>>;
            if (__segmented_reduce_work_group_submitter<_Acc, _WorkGroupKernel, _WorkGroupCappedKernel,
                                                        _BinaryOperation, _WorkGroupTuning>{__init, __binary_op}(
                    __q, __sub_group_sizes, __input, __offsets, __result, __input_size, __num_segments))
                return;
        }

        using _FlatKernel = __internal::__kernel_name_provider<__segmented_reduce_flat_kernel<_CustomName, _Index>>;
        using _FlatInWorkGroupKernel =
            __internal::__kernel_name_provider<__segmented_reduce_flat_in_work_group_kernel<_CustomName, _Index>>;
        using _FlatTailKernel =
            __internal::__kernel_name_provider<__segmented_reduce_flat_tail_kernel<_CustomName, _Index>>;
        __segmented_reduce_flat_submitter<_Acc, _FlatKernel, _FlatInWorkGroupKernel, _FlatTailKernel, _BinaryOperation,
                                          _FlatTuning>{__init, __binary_op}(__q, __sub_group_sizes, __input, __offsets,
                                                                            __result, __input_size, __num_segments);
    }

    // Short segments, a work-item each; returns the longest long-segment length, 0 if none
    template <typename _BackendTag, typename _ExecutionPolicy, typename _InRange, typename _OffsetRange,
              typename _OutRange, typename _Size, typename _BinaryOperation>
    static _Size
    __reduce_short_segments(_BackendTag, _ExecutionPolicy&& __exec, sycl::queue& __q, _InRange& __input,
                            _OffsetRange& __offsets, _OutRange& __result, const _Size __input_size,
                            const _Size __num_segments, const _Size __short_segment_max, const _Acc& __init,
                            _BinaryOperation __binary_op)
    {
        // 32 bits: the atomics of every device; the cap of the length by the brick does not change the chunk size
        __atomic_result_storage<std::uint32_t> __max_length_storage(__q);
        sycl::event __short_done =
            __parallel_for(_BackendTag{}, __exec, __max_length_storage.__zero_done,
                           __segmented_reduce_short_brick<_Acc, _Size, _BinaryOperation>{
                               __input_size, __short_segment_max, __init, __binary_op},
                           __num_segments, __offsets, __result, __input, __max_length_storage.__all_view())
                .event();

        return __max_length_storage.__load_result(__exec, __q, __short_done);
    }

    // Reduces segments longer than __min_length in chunks; __max_long_segments bounds their number
    template <typename _BackendTag, typename _ExecutionPolicy, typename _InRange, typename _OffsetRange,
              typename _OutRange, typename _Size, typename _BinaryOperation>
    static void
    __reduce_in_chunks(_BackendTag, _ExecutionPolicy&& __exec, sycl::queue& __q, const bool __is_gpu, _InRange& __input,
                       _OffsetRange& __offsets, _OutRange& __result, const _Size __input_size,
                       const _Size __num_segments, const _Acc& __init, _BinaryOperation __binary_op,
                       const _Size __min_length, const _Size __max_length, const _Size __max_long_segments)
    {
        const _Size __chunk_size = _ChunkTuning::__chunk_size(__is_gpu, __max_length);

        // Chunk ends per segment: inclusive scan of chunk counts; its future keeps the temporaries
        // alive until combining
        __block_storage<_Size, 0> __chunk_ends(__q, __num_segments);

        auto __scan = __parallel_transform_scan(
            _BackendTag{}, make_wrapped_policy<__segmented_reduce_scan_wrapper>(__exec),
            oneapi::dpl::__ranges::make_zip_view(oneapi::dpl::__ranges::take_view_simple(__offsets, __num_segments),
                                                 oneapi::dpl::__ranges::drop_view_simple(__offsets, _Size{1})),
            __chunk_ends.__all_view(), __num_segments,
            __segmented_reduce_chunk_count<_Size>{__input_size, __chunk_size, __min_length},
            unseq_backend::__no_init_value<_Size>{}, std::plus<_Size>{}, /*_Inclusive=*/std::true_type{});

        // At most __input_size / __chunk_size + 1 chunks per segment, unless the offsets are not ordered
        const _Size __max_chunks = __input_size / __chunk_size + __max_long_segments + 1;
        __block_storage<_Acc, 0> __chunk_partials(__q, __max_chunks);

        auto __chunks =
            __parallel_for(_BackendTag{}, make_wrapped_policy<__segmented_reduce_chunk_wrapper>(__exec), __scan.event(),
                           __segmented_reduce_chunk_brick<_Acc, _Size, _BinaryOperation>{
                               __input_size, __num_segments, __chunk_size, __init, __binary_op},
                           __max_chunks, __chunk_ends.__all_view(), __offsets, __chunk_partials.__all_view(), __input);

        __parallel_for(_BackendTag{}, make_wrapped_policy<__segmented_reduce_combine_wrapper>(__exec), __chunks.event(),
                       __segmented_reduce_combine_brick<_Acc, _Size, _BinaryOperation>{__max_chunks, __binary_op},
                       __num_segments, __chunk_ends.__all_view(), __chunk_partials.__all_view(), __result)
            .event()
            .wait_and_throw();
    }
};

} // namespace __par_backend_hetero
} // namespace dpl
} // namespace oneapi

#endif // _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_BY_SEGMENT_OFFSETS_H
