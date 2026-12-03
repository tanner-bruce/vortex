// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Integer compression statistics.

use std::borrow::Cow;
use std::hash::Hash;

use num_traits::PrimInt;
use rustc_hash::FxBuildHasher;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::primitive::NativeValue;
use vortex_array::dtype::IntegerPType;
use vortex_array::expr::stats::Stat;
use vortex_array::match_each_integer_ptype;
use vortex_array::scalar::PValue;
use vortex_array::scalar::Scalar;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_mask::AllOr;
use vortex_utils::aliases::hash_map::HashMap;

use super::GenerateStatsOptions;
use super::reservation_census;
use super::reservation_census::Reservation;

/// The map representation used by dictionary encoding and sparse tie-breaking.
type DistinctMap<T> = HashMap<NativeValue<T>, u32, FxBuildHasher>;

/// Retained counts. Dense pairs are kept in ascending value order.
#[derive(Debug, Clone)]
enum DistinctValues<T> {
    /// Nonzero entries of the dense counter.
    Dense(Vec<(NativeValue<T>, u32)>),
    /// The original map for wide ranges.
    Hashed(DistinctMap<T>),
}

/// Information about the distinct values in an integer array.
#[derive(Debug, Clone)]
pub struct DistinctInfo<T> {
    _reservation: Option<Reservation>,
    /// The unique values and their occurrences.
    distinct_values: DistinctValues<T>,
    /// The most frequent value when no lookup is needed.
    most_frequent_value: T,
    /// Whether the caller must look up the last key with the peak count.
    top_value_pending: bool,
    /// The number of times the most frequent value occurs.
    top_frequency: u32,
}

impl<T: Copy> DistinctInfo<T>
where
    NativeValue<T>: Eq + Hash,
{
    /// Returns the distinct values map, materializing dense counts when needed.
    /// Map iteration order is unspecified.
    pub fn distinct_values(&self) -> Cow<'_, DistinctMap<T>> {
        match &self.distinct_values {
            DistinctValues::Dense(pairs) => {
                // Preserve the existing tie-break when materializing dense counts.
                let mut map = DistinctMap::default();
                for &(value, count) in pairs {
                    map.insert(value, count);
                }
                Cow::Owned(map)
            }
            DistinctValues::Hashed(map) => Cow::Borrowed(map),
        }
    }

    /// Produces ascending dictionary values, using the existing order of dense counts.
    pub(crate) fn sorted_dictionary_values(&self) -> Buffer<T>
    where
        T: Ord,
    {
        match &self.distinct_values {
            DistinctValues::Dense(pairs) => pairs.iter().map(|&(value, _)| value.0).collect(),
            DistinctValues::Hashed(map) => {
                let mut values: BufferMut<T> = map.keys().map(|value| value.0).collect();
                values.as_mut_slice().sort_unstable();
                values.freeze()
            }
        }
    }

    /// Resolve a peak key, taking the last match in the counter's map order.
    fn most_frequent_value(&self) -> T {
        if !self.top_value_pending {
            return self.most_frequent_value;
        }
        let (&NativeValue(value), _) = self
            .distinct_values()
            .iter()
            .filter(|&(_, &count)| count == self.top_frequency)
            .last()
            .vortex_expect("the recorded peak must have a matching key");
        value
    }
}

/// Typed statistics for a specific integer type.
#[derive(Debug, Clone)]
pub struct TypedStats<T> {
    /// The minimum value.
    min: T,
    /// The maximum value.
    max: T,
    /// Distinct value information, or `None` if not computed.
    distinct: Option<DistinctInfo<T>>,
}

impl<T> TypedStats<T> {
    /// Returns the distinct value information, if computed.
    pub fn distinct(&self) -> Option<&DistinctInfo<T>> {
        self.distinct.as_ref()
    }

    /// Get the count of distinct values, if we have computed it already.
    fn distinct_count(&self) -> Option<u32> {
        let count = match &self.distinct.as_ref()?.distinct_values {
            DistinctValues::Dense(pairs) => pairs.len(),
            DistinctValues::Hashed(map) => map.len(),
        };
        Some(u32::try_from(count).vortex_expect("distinct count cannot exceed the value count"))
    }

    /// Read the maximum frequency without resolving ties.
    fn top_frequency(&self) -> Option<u32> {
        Some(self.distinct.as_ref()?.top_frequency)
    }
}

impl<T: Copy> TypedStats<T>
where
    NativeValue<T>: Eq + Hash,
{
    /// Get the most frequently occurring value and its count when distinct counting was enabled.
    fn most_frequent_value_and_count(&self) -> Option<(T, u32)> {
        let distinct = self.distinct.as_ref()?;
        Some((distinct.most_frequent_value(), distinct.top_frequency))
    }
}

/// Type-erased container for one of the [`TypedStats`] variants.
///
/// Building the `TypedStats` is considerably faster and cheaper than building a type-erased
/// set of stats. We then perform a variety of access methods on them.
#[derive(Clone, Debug)]
pub enum ErasedStats {
    /// Stats for `u8` arrays.
    U8(TypedStats<u8>),
    /// Stats for `u16` arrays.
    U16(TypedStats<u16>),
    /// Stats for `u32` arrays.
    U32(TypedStats<u32>),
    /// Stats for `u64` arrays.
    U64(TypedStats<u64>),
    /// Stats for `i8` arrays.
    I8(TypedStats<i8>),
    /// Stats for `i16` arrays.
    I16(TypedStats<i16>),
    /// Stats for `i32` arrays.
    I32(TypedStats<i32>),
    /// Stats for `i64` arrays.
    I64(TypedStats<i64>),
}

impl ErasedStats {
    /// Returns `true` if the minimum value is zero.
    pub fn min_is_zero(&self) -> bool {
        match &self {
            ErasedStats::U8(x) => x.min == 0,
            ErasedStats::U16(x) => x.min == 0,
            ErasedStats::U32(x) => x.min == 0,
            ErasedStats::U64(x) => x.min == 0,
            ErasedStats::I8(x) => x.min == 0,
            ErasedStats::I16(x) => x.min == 0,
            ErasedStats::I32(x) => x.min == 0,
            ErasedStats::I64(x) => x.min == 0,
        }
    }

    /// Returns `true` if the minimum value is negative.
    pub fn min_is_negative(&self) -> bool {
        match &self {
            ErasedStats::U8(_)
            | ErasedStats::U16(_)
            | ErasedStats::U32(_)
            | ErasedStats::U64(_) => false,
            ErasedStats::I8(x) => x.min < 0,
            ErasedStats::I16(x) => x.min < 0,
            ErasedStats::I32(x) => x.min < 0,
            ErasedStats::I64(x) => x.min < 0,
        }
    }

    /// Difference between max and min.
    pub fn max_minus_min(&self) -> u64 {
        match &self {
            ErasedStats::U8(x) => (x.max - x.min) as u64,
            ErasedStats::U16(x) => (x.max - x.min) as u64,
            ErasedStats::U32(x) => (x.max - x.min) as u64,
            ErasedStats::U64(x) => x.max - x.min,
            ErasedStats::I8(x) => (x.max as i16 - x.min as i16) as u64,
            ErasedStats::I16(x) => (x.max as i32 - x.min as i32) as u64,
            ErasedStats::I32(x) => (x.max as i64 - x.min as i64) as u64,
            ErasedStats::I64(x) => u64::try_from(x.max as i128 - x.min as i128)
                .vortex_expect("max minus min result bigger than u64"),
        }
    }

    /// Returns the ilog2 of the max value when transmuted to unsigned, or `None` if zero.
    ///
    /// This matches how BitPacking computes bit width: it reinterprets signed values as
    /// unsigned (preserving bit pattern) and uses `leading_zeros`. For non-negative signed
    /// values, the transmuted value equals the original value.
    ///
    /// This is used to determine if FOR encoding would reduce bit width compared to
    /// direct BitPacking. If `max_ilog2() == max_minus_min_ilog2()`, FOR doesn't help.
    pub fn max_ilog2(&self) -> Option<u32> {
        match &self {
            ErasedStats::U8(x) => x.max.checked_ilog2(),
            ErasedStats::U16(x) => x.max.checked_ilog2(),
            ErasedStats::U32(x) => x.max.checked_ilog2(),
            ErasedStats::U64(x) => x.max.checked_ilog2(),
            // Transmute signed to unsigned (bit pattern preserved) to match BitPacking behavior.
            ErasedStats::I8(x) => (x.max as u8).checked_ilog2(),
            ErasedStats::I16(x) => (x.max as u16).checked_ilog2(),
            ErasedStats::I32(x) => (x.max as u32).checked_ilog2(),
            ErasedStats::I64(x) => (x.max as u64).checked_ilog2(),
        }
    }

    /// Get the count of distinct values, if we have computed it already.
    pub fn distinct_count(&self) -> Option<u32> {
        match &self {
            ErasedStats::U8(x) => x.distinct_count(),
            ErasedStats::U16(x) => x.distinct_count(),
            ErasedStats::U32(x) => x.distinct_count(),
            ErasedStats::U64(x) => x.distinct_count(),
            ErasedStats::I8(x) => x.distinct_count(),
            ErasedStats::I16(x) => x.distinct_count(),
            ErasedStats::I32(x) => x.distinct_count(),
            ErasedStats::I64(x) => x.distinct_count(),
        }
    }

    /// Get the count of the most frequent value without resolving ties.
    pub fn top_frequency(&self) -> Option<u32> {
        match self {
            ErasedStats::U8(x) => x.top_frequency(),
            ErasedStats::U16(x) => x.top_frequency(),
            ErasedStats::U32(x) => x.top_frequency(),
            ErasedStats::U64(x) => x.top_frequency(),
            ErasedStats::I8(x) => x.top_frequency(),
            ErasedStats::I16(x) => x.top_frequency(),
            ErasedStats::I32(x) => x.top_frequency(),
            ErasedStats::I64(x) => x.top_frequency(),
        }
    }

    /// Get the most commonly occurring value and its count.
    /// The choice among equally frequent values is unspecified.
    pub fn most_frequent_value_and_count(&self) -> Option<(PValue, u32)> {
        match &self {
            ErasedStats::U8(x) => {
                let (top_value, count) = x.most_frequent_value_and_count()?;
                Some((top_value.into(), count))
            }
            ErasedStats::U16(x) => {
                let (top_value, count) = x.most_frequent_value_and_count()?;
                Some((top_value.into(), count))
            }
            ErasedStats::U32(x) => {
                let (top_value, count) = x.most_frequent_value_and_count()?;
                Some((top_value.into(), count))
            }
            ErasedStats::U64(x) => {
                let (top_value, count) = x.most_frequent_value_and_count()?;
                Some((top_value.into(), count))
            }
            ErasedStats::I8(x) => {
                let (top_value, count) = x.most_frequent_value_and_count()?;
                Some((top_value.into(), count))
            }
            ErasedStats::I16(x) => {
                let (top_value, count) = x.most_frequent_value_and_count()?;
                Some((top_value.into(), count))
            }
            ErasedStats::I32(x) => {
                let (top_value, count) = x.most_frequent_value_and_count()?;
                Some((top_value.into(), count))
            }
            ErasedStats::I64(x) => {
                let (top_value, count) = x.most_frequent_value_and_count()?;
                Some((top_value.into(), count))
            }
        }
    }
}

/// Implements `From<TypedStats<$T>>` for [`ErasedStats`].
macro_rules! impl_from_typed {
    ($T:ty, $variant:path) => {
        impl From<TypedStats<$T>> for ErasedStats {
            fn from(typed: TypedStats<$T>) -> Self {
                $variant(typed)
            }
        }
    };
}

impl_from_typed!(u8, ErasedStats::U8);
impl_from_typed!(u16, ErasedStats::U16);
impl_from_typed!(u32, ErasedStats::U32);
impl_from_typed!(u64, ErasedStats::U64);
impl_from_typed!(i8, ErasedStats::I8);
impl_from_typed!(i16, ErasedStats::I16);
impl_from_typed!(i32, ErasedStats::I32);
impl_from_typed!(i64, ErasedStats::I64);

/// Array of integers and relevant stats for compression.
#[derive(Clone, Debug)]
pub struct IntegerStats {
    /// Cache for `validity.false_count()`.
    null_count: u32,
    /// Cache for `validity.true_count()`.
    value_count: u32,
    /// The average run length.
    average_run_length: u32,
    /// Type-erased typed statistics.
    erased: ErasedStats,
}

impl IntegerStats {
    /// Generates stats, returning an error on failure.
    fn generate_opts_fallible(
        input: &PrimitiveArray,
        opts: GenerateStatsOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        match_each_integer_ptype!(input.ptype(), |T| {
            typed_int_stats::<T>(input, opts.count_distinct_values, ctx)
        })
    }

    /// Get the count of distinct values, if we have computed it already.
    pub fn distinct_count(&self) -> Option<u32> {
        self.erased.distinct_count()
    }

    /// Get the most commonly occurring value and its count, if we have computed it already.
    /// The choice among equally frequent values is unspecified.
    pub fn most_frequent_value_and_count(&self) -> Option<(PValue, u32)> {
        self.erased.most_frequent_value_and_count()
    }
}

impl IntegerStats {
    /// Generates stats with default options.
    pub fn generate(input: &PrimitiveArray, ctx: &mut ExecutionCtx) -> Self {
        Self::generate_opts(input, GenerateStatsOptions::default(), ctx)
    }

    /// Generates stats with provided options.
    pub fn generate_opts(
        input: &PrimitiveArray,
        opts: GenerateStatsOptions,
        ctx: &mut ExecutionCtx,
    ) -> Self {
        Self::generate_opts_fallible(input, opts, ctx)
            .vortex_expect("IntegerStats::generate_opts should not fail")
    }

    /// Returns the number of null values.
    pub fn null_count(&self) -> u32 {
        self.null_count
    }

    /// Returns the number of non-null values.
    pub fn value_count(&self) -> u32 {
        self.value_count
    }

    /// Returns the average run length.
    pub fn average_run_length(&self) -> u32 {
        self.average_run_length
    }

    /// Returns the type-erased typed statistics.
    pub fn erased(&self) -> &ErasedStats {
        &self.erased
    }
}

/// Computes typed integer statistics for a specific integer type.
fn typed_int_stats<T>(
    array: &PrimitiveArray,
    count_distinct_values: bool,
    ctx: &mut ExecutionCtx,
) -> VortexResult<IntegerStats>
where
    T: IntegerPType + PrimInt + for<'a> TryFrom<&'a Scalar, Error = VortexError>,
    TypedStats<T>: Into<ErasedStats>,
    NativeValue<T>: Eq + Hash,
{
    // Special case: empty array.
    if array.is_empty() {
        return Ok(IntegerStats {
            null_count: 0,
            value_count: 0,
            average_run_length: 0,
            erased: TypedStats {
                min: T::max_value(),
                max: T::min_value(),
                distinct: None,
            }
            .into(),
        });
    }

    if array.all_invalid(ctx)? {
        return Ok(IntegerStats {
            null_count: u32::try_from(array.len())?,
            value_count: 0,
            average_run_length: 0,
            erased: TypedStats {
                min: T::max_value(),
                max: T::min_value(),
                distinct: Some(DistinctInfo {
                    _reservation: None,
                    distinct_values: DistinctValues::Hashed(DistinctMap::default()),
                    most_frequent_value: T::zero(),
                    top_value_pending: false,
                    top_frequency: 0,
                }),
            }
            .into(),
        });
    }

    let validity = array
        .as_ref()
        .validity()?
        .execute_mask(array.as_ref().len(), ctx)?;
    let null_count = validity.false_count();
    let value_count = validity.true_count();

    let array_ref = array.as_ref();
    let min = array_ref
        .statistics()
        .compute_as::<T>(Stat::Min, ctx)
        .vortex_expect("min should be computed");

    let max = array_ref
        .statistics()
        .compute_as::<T>(Stat::Max, ctx)
        .vortex_expect("max should be computed");

    // Initialize loop state.
    let head_idx = validity
        .first()
        .vortex_expect("All null masks have been handled before");
    let buffer = array.to_buffer::<T>();
    let head = buffer[head_idx];

    let mut loop_state = LoopState {
        distinct: if count_distinct_values {
            DistinctCounter::new(min, max, array.len(), value_count)
        } else {
            DistinctCounter::Off
        },
        prev: head,
        pending: 0,
        runs: 1,
    };

    let sliced = buffer.slice(head_idx..array.len());
    let (chunks, remainder) = sliced.as_slice().as_chunks::<64>();
    let remainder_valid = match validity.bit_buffer() {
        AllOr::All => {
            for chunk in chunks {
                inner_loop_nonnull(chunk, count_distinct_values, &mut loop_state)
            }
            (1u64 << remainder.len()) - 1
        }
        AllOr::None => unreachable!("All invalid arrays have been handled before"),
        AllOr::Some(v) => {
            let mask = v.slice(head_idx..array.len());
            let words = mask.chunks();
            // One validity word per chunk of 64 values.
            for (chunk, valid) in chunks.iter().zip(words.iter()) {
                match valid {
                    // All nulls -> no stats to update.
                    0 => {}
                    // Inner loop for when validity check can be elided.
                    u64::MAX => inner_loop_nonnull(chunk, count_distinct_values, &mut loop_state),
                    // Inner loop for when we need to check validity.
                    _ => inner_loop_nullable(chunk, count_distinct_values, valid, &mut loop_state),
                }
            }
            words.remainder_bits()
        }
    };

    // Pad the trailing values into a last chunk, whose padding is null.
    if remainder_valid != 0 {
        let mut last = [loop_state.prev; 64];
        last[..remainder.len()].copy_from_slice(remainder);
        inner_loop_nullable(
            &last,
            count_distinct_values,
            remainder_valid,
            &mut loop_state,
        );
    }

    if count_distinct_values {
        loop_state.flush();
    }

    let runs = loop_state.runs;
    let distinct = loop_state.distinct.finish();

    let typed = TypedStats { min, max, distinct };

    let null_count = u32::try_from(null_count)?;
    let value_count = u32::try_from(value_count)?;

    Ok(IntegerStats {
        null_count,
        value_count,
        average_run_length: value_count / runs,
        erased: typed.into(),
    })
}

/// Value ranges up to this many values may be counted in a dense array instead of a hash map.
const DENSE_DISTINCT_MAX_RANGE: usize = 1 << 16;

/// Value ranges up to this many values are always counted in a dense array, regardless of the array
/// length. This covers every `u8` and `i8` array.
const DENSE_DISTINCT_ALWAYS_RANGE: usize = 1 << 8;

/// Accumulates the occurrences of each distinct valid value.
enum DistinctCounter<T> {
    /// Distinct values are not being counted.
    Off,
    /// Counts indexed by `value - min`, used when the value range is narrow. This avoids hashing
    /// entirely.
    Dense {
        /// The minimum valid value.
        min: T,
        /// `min` cast to `usize`. Casting preserves values modulo `2^usize::BITS`, so the wrapping
        /// difference of two cast values is the exact difference of any two values in the range.
        min_index: usize,
        /// The number of occurrences of `min + index`.
        counts: Vec<u32>,
    },
    /// Counts keyed by value, with the peak frequency updated during inserts.
    Hashed {
        /// Counts keyed by value.
        values: DistinctMap<T>,
        reservation: Reservation,
        /// The largest count observed so far.
        peak: u32,
    },
}

impl<T: IntegerPType> DistinctCounter<T>
where
    NativeValue<T>: Eq + Hash,
{
    /// Chooses a dense counter when the valid values span a narrow range, otherwise a hash map.
    fn new(min: T, max: T, len: usize, value_count: usize) -> Self {
        let range_len = match (min.to_i128(), max.to_i128()) {
            (Some(min), Some(max)) => usize::try_from(max - min + 1).unwrap_or(usize::MAX),
            _ => usize::MAX,
        };

        // A dense counter is only worthwhile when it is not much larger than the array itself.
        if range_len <= DENSE_DISTINCT_ALWAYS_RANGE
            || (range_len <= DENSE_DISTINCT_MAX_RANGE && range_len <= len)
        {
            Self::Dense {
                min,
                min_index: min.as_(),
                counts: vec![0; range_len],
            }
        } else {
            // The valid row count and range both bound the number of distinct keys.
            // If reserving that bound fails, use the previous half-row allocation and grow
            // only as the actual cardinality requires.
            let mut values = DistinctMap::with_hasher(FxBuildHasher);
            if reservation_census::legacy()
                || values.try_reserve(value_count.min(range_len)).is_err()
            {
                values = DistinctMap::with_capacity_and_hasher(len / 2, FxBuildHasher);
            }
            let reservation = Reservation::new(value_count, values.allocation_size());
            Self::Hashed {
                values,
                reservation,
                peak: 0,
            }
        }
    }

    /// Records `count` occurrences of a valid value.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn add(&mut self, value: T, count: u32) {
        match self {
            Self::Off => {}
            Self::Dense {
                min_index, counts, ..
            } => counts[value.as_().wrapping_sub(*min_index)] += count,
            Self::Hashed { values, peak, .. } => {
                let total = values.entry(NativeValue(value)).or_insert(0);
                *total += count;
                *peak = (*peak).max(*total);
            }
        }
    }

    /// Returns the distinct value information, or `None` if counting was off.
    fn finish(self) -> Option<DistinctInfo<T>> {
        match self {
            Self::Off => None,
            Self::Dense { min, counts, .. } => {
                let min = min.to_i128().vortex_expect("integers fit in i128");
                let mut pairs = Vec::new();
                let mut top_count = 0;
                let mut top_value = T::default();
                let mut top_is_tied = false;
                for (index, count) in counts.into_iter().enumerate() {
                    if count == 0 {
                        continue;
                    }
                    let value = <T as num_traits::NumCast>::from(min + index as i128)
                        .vortex_expect("values between min and max fit in the type");
                    pairs.push((NativeValue(value), count));
                    if count > top_count {
                        top_count = count;
                        top_value = value;
                        top_is_tied = false;
                    } else if count == top_count {
                        top_is_tied = true;
                    }
                }
                Some(DistinctInfo {
                    _reservation: None,
                    most_frequent_value: top_value,
                    top_frequency: top_count,
                    top_value_pending: top_is_tied,
                    distinct_values: DistinctValues::Dense(pairs),
                })
            }
            Self::Hashed {
                values,
                peak,
                mut reservation,
            } => {
                reservation.finish(values.len(), values.allocation_size());
                Some(DistinctInfo {
                    _reservation: Some(reservation),
                    most_frequent_value: T::zero(),
                    top_value_pending: true,
                    top_frequency: peak,
                    distinct_values: DistinctValues::Hashed(values),
                })
            }
        }
    }
}

/// Internal loop state for integer stats computation.
struct LoopState<T> {
    /// The previous value seen.
    prev: T,
    /// Occurrences of `prev` in the current run not yet added to `distinct`.
    pending: u32,
    /// The run count.
    runs: u32,
    /// The distinct values counter.
    distinct: DistinctCounter<T>,
}

impl<T: IntegerPType> LoopState<T>
where
    NativeValue<T>: Eq + Hash,
{
    /// Adds the pending occurrences of `prev` to the distinct values counter.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn flush(&mut self) {
        self.distinct.add(self.prev, self.pending);
        self.pending = 0;
    }

    /// Records one value, hashing only when the value differs from `prev`.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn push<const COUNT_DISTINCT_VALUES: bool>(&mut self, value: T) {
        if value != self.prev {
            if COUNT_DISTINCT_VALUES {
                self.flush();
            }
            self.prev = value;
            self.runs += 1;
        }
        if COUNT_DISTINCT_VALUES {
            self.pending += 1;
        }
    }
}

/// Inner loop for non-null chunks of 64 values.
#[allow(clippy::inline_always)]
#[inline(always)]
fn inner_loop_nonnull<T: IntegerPType>(
    values: &[T; 64],
    count_distinct_values: bool,
    state: &mut LoopState<T>,
) where
    NativeValue<T>: Eq + Hash,
{
    if count_distinct_values {
        inner_loop_nonnull_impl::<T, true>(values, state);
    } else {
        inner_loop_nonnull_impl::<T, false>(values, state);
    }
}

/// Processes one non-null chunk, monomorphized on whether distinct values are counted.
#[allow(clippy::inline_always)]
#[inline(always)]
fn inner_loop_nonnull_impl<T: IntegerPType, const COUNT_DISTINCT_VALUES: bool>(
    values: &[T; 64],
    state: &mut LoopState<T>,
) where
    NativeValue<T>: Eq + Hash,
{
    // Branch-free count of value changes, including the change from the previous chunk. At
    // most 64, so a `u8` accumulator lets the comparison use full-width byte lanes.
    let transitions = u8::from(values[0] != state.prev)
        + values
            .iter()
            .zip(&values[1..])
            .map(|(a, b)| u8::from(a != b))
            .sum::<u8>();

    if COUNT_DISTINCT_VALUES {
        if transitions == 0 {
            state.pending += 64;
            return;
        }
        for &value in values {
            if value != state.prev {
                state.flush();
                state.prev = value;
            }
            state.pending += 1;
        }
    }

    state.runs += u32::from(transitions);
    state.prev = values[63];
}

/// Inner loop for chunks of 64 values with nulls, whose bits are unset in `valid`.
#[allow(clippy::inline_always)]
#[inline(always)]
fn inner_loop_nullable<T: IntegerPType>(
    values: &[T; 64],
    count_distinct_values: bool,
    valid: u64,
    state: &mut LoopState<T>,
) where
    NativeValue<T>: Eq + Hash,
{
    if count_distinct_values {
        // A filled null would count as an occurrence, so only the valid values are pushed.
        let mut valid = valid;
        while valid != 0 {
            state.push::<true>(values[valid.trailing_zeros() as usize]);
            valid &= valid - 1;
        }
    } else {
        // A null filled with the valid value before it adds no run, so the chunk takes the
        // branch-free loop of non-null chunks.
        inner_loop_nonnull_impl::<T, false>(&forward_fill(values, valid, state.prev), state);
    }
}

/// Returns `values` with each null, whose bit is unset in `valid`, replaced by the closest valid
/// value before it, or by `prev`, the last valid value before the chunk. The cost is one store per
/// null.
#[allow(clippy::inline_always)]
#[inline(always)]
fn forward_fill<T: Copy>(values: &[T; 64], valid: u64, prev: T) -> [T; 64] {
    let mut filled = *values;
    let mut nulls = !valid;
    while nulls != 0 {
        let i = nulls.trailing_zeros() as usize;
        filled[i] = if i == 0 { prev } else { filled[i - 1] };
        nulls &= nulls - 1;
    }
    filled
}

#[cfg(test)]
mod tests {
    use std::iter;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::validity::Validity;
    use vortex_buffer::BitBuffer;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;
    use vortex_utils::aliases::hash_map::HashMap;

    use super::DistinctCounter;
    use super::DistinctMap;
    use super::ErasedStats;
    use super::FxBuildHasher;
    use super::IntegerStats;
    use super::typed_int_stats;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn test_hashed_reservation_falls_back_at_capacity_overflow() {
        // Force a failed speculative reservation without allocating the oversized input.
        let counter = DistinctCounter::new(0u64, u64::MAX, 64, usize::MAX);
        let DistinctCounter::Hashed { values, .. } = counter else {
            panic!("a wide integer range uses hashed counts");
        };
        let smaller = DistinctMap::<u64>::with_capacity_and_hasher(32, FxBuildHasher);
        assert_eq!(values.capacity(), smaller.capacity());
        assert_eq!(values.allocation_size(), smaller.allocation_size());
    }

    #[test]
    fn test_hashed_reservation_uses_the_valid_row_bound() {
        for valid_rows in [240, 4096] {
            let counter = DistinctCounter::new(0u32, u32::MAX, 4096, valid_rows);
            let DistinctCounter::Hashed { values, .. } = counter else {
                panic!("a wide integer range uses hashed counts");
            };
            let expected = DistinctMap::<u32>::with_capacity_and_hasher(valid_rows, FxBuildHasher);
            assert_eq!(values.capacity(), expected.capacity());
            assert_eq!(values.allocation_size(), expected.allocation_size());
        }
    }

    #[test]
    fn test_naive_count_distinct_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = PrimitiveArray::new(buffer![217u8, 0], Validity::NonNullable);
        let stats = typed_int_stats::<u8>(&array, true, &mut ctx)?;
        assert_eq!(stats.distinct_count().unwrap(), 2);
        Ok(())
    }

    #[test]
    fn test_naive_count_distinct_values_nullable() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = PrimitiveArray::new(
            buffer![217u8, 0],
            Validity::from(BitBuffer::from(vec![true, false])),
        );
        let stats = typed_int_stats::<u8>(&array, true, &mut ctx)?;
        assert_eq!(stats.distinct_count().unwrap(), 1);
        Ok(())
    }

    #[test]
    fn test_count_distinct_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = PrimitiveArray::new((0..128u8).collect::<Buffer<u8>>(), Validity::NonNullable);
        let stats = typed_int_stats::<u8>(&array, true, &mut ctx)?;
        assert_eq!(stats.distinct_count().unwrap(), 128);
        Ok(())
    }

    #[test]
    fn test_count_distinct_values_nullable() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = PrimitiveArray::new(
            (0..128u8).collect::<Buffer<u8>>(),
            Validity::from(BitBuffer::from_iter(
                iter::repeat_n(vec![true, false], 64).flatten(),
            )),
        );
        let stats = typed_int_stats::<u8>(&array, true, &mut ctx)?;
        assert_eq!(stats.distinct_count().unwrap(), 64);
        Ok(())
    }

    #[test]
    fn dense_distinct_signed_full_range() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values: Buffer<i8> = (i8::MIN..=i8::MAX)
            .chain(i8::MIN..=i8::MAX)
            .chain(iter::once(i8::MAX))
            .collect();
        let array = PrimitiveArray::new(values, Validity::NonNullable);

        let stats = typed_int_stats::<i8>(&array, true, &mut ctx)?;
        assert_eq!(stats.distinct_count(), Some(256));
        assert_eq!(
            stats.most_frequent_value_and_count(),
            Some((i8::MAX.into(), 3))
        );
        Ok(())
    }

    #[test]
    fn dense_distinct_ignores_values_under_nulls() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = PrimitiveArray::new(
            buffer![1000i32, 1001, 1000, 5_000_000, 1003],
            Validity::from_iter([true, true, true, false, true]),
        );

        let stats = typed_int_stats::<i32>(&array, true, &mut ctx)?;
        assert_eq!(stats.distinct_count(), Some(3));
        assert_eq!(
            stats.most_frequent_value_and_count(),
            Some((1000i32.into(), 2))
        );
        Ok(())
    }

    #[test]
    fn wide_range_distinct() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = PrimitiveArray::new(buffer![0u64, u64::MAX, 0], Validity::NonNullable);

        let stats = typed_int_stats::<u64>(&array, true, &mut ctx)?;
        assert_eq!(stats.distinct_count(), Some(2));
        assert_eq!(
            stats.most_frequent_value_and_count(),
            Some((0u64.into(), 2))
        );
        Ok(())
    }

    #[test]
    fn test_integer_stats_leading_nulls() {
        let mut ctx = SESSION.create_execution_ctx();
        let ints = PrimitiveArray::new(buffer![0, 1, 2], Validity::from_iter([false, true, true]));

        let stats = IntegerStats::generate_opts(
            &ints,
            crate::stats::GenerateStatsOptions {
                count_distinct_values: true,
            },
            &mut ctx,
        );

        assert_eq!(stats.value_count, 2);
        assert_eq!(stats.null_count, 1);
        assert_eq!(stats.average_run_length, 1);
        assert_eq!(stats.distinct_count().unwrap(), 2);
    }

    /// Returns the per-value counts and the run count of the valid values, computed naively.
    fn naive_stats(values: &[u32], valid: &[bool]) -> (HashMap<u32, u32>, u32) {
        let mut counts = HashMap::default();
        let mut runs = 0;
        let mut prev = None;
        for (&value, _) in values.iter().zip(valid).filter(|(_, ok)| **ok) {
            *counts.entry(value).or_insert(0) += 1;
            if prev.replace(value) != Some(value) {
                runs += 1;
            }
        }
        (counts, runs)
    }

    /// Checks the chunked loops against a naive reference. The run lengths cover aligned
    /// constant chunks (64), runs that cross chunk boundaries (3, 100), and chunks where every
    /// value changes (1). With nulls, `null_chunks` also nulls two whole chunks.
    #[rstest]
    fn test_matches_naive_reference(
        #[values(1, 63, 64, 65, 64 * 20 + 17)] len: u32,
        #[values(1, 3, 64, 100)] run_len: u32,
        #[values(None, Some(97), Some(3))] null_every: Option<u32>,
        #[values(false, true)] null_chunks: bool,
        #[values(false, true)] count_distinct_values: bool,
    ) -> VortexResult<()> {
        let values: Vec<u32> = (0..len).map(|i| (i / run_len) % 16).collect();
        let valid: Vec<bool> = (0..len)
            .map(|i| {
                null_every.is_none_or(|n| i % n != 0 && !(null_chunks && (64..192).contains(&i)))
            })
            .collect();
        let (expected, runs) = naive_stats(&values, &valid);

        let validity = match null_every {
            None => Validity::NonNullable,
            Some(_) => Validity::from(BitBuffer::from(valid)),
        };
        let array = PrimitiveArray::new(Buffer::from(values), validity);
        let mut ctx = SESSION.create_execution_ctx();
        let stats = typed_int_stats::<u32>(&array, count_distinct_values, &mut ctx)?;

        let ErasedStats::U32(typed) = stats.erased() else {
            unreachable!()
        };
        if count_distinct_values {
            let actual: HashMap<u32, u32> = typed
                .distinct()
                .map(|d| d.distinct_values().iter().map(|(k, &c)| (k.0, c)).collect())
                .unwrap_or_default();
            assert_eq!(actual, expected);
        }
        let value_count: u32 = expected.values().sum();
        assert_eq!(stats.value_count, value_count);
        if value_count > 0 {
            assert_eq!(stats.average_run_length, value_count / runs);
        }
        Ok(())
    }
}

#[cfg(test)]
mod legacy_tests;
