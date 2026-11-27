// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::future;
use std::iter::once;
use std::ops::Range;
use std::sync::Arc;
use std::sync::LazyLock;

use futures::FutureExt;
use futures::TryStreamExt;
use futures::future::BoxFuture;
use futures::stream::FuturesOrdered;
use once_cell::sync::OnceCell;
use tracing::trace;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::arrays::ChunkedArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_array::expr::BoundExpression;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_panic;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::LayoutReaderContext;
use crate::LayoutReaderRef;
use crate::LazyReaderChildren;
use crate::layouts::chunked::ChunkedLayout;
use crate::reader::LayoutReader;
use crate::reader::RowSplits;
use crate::reader::SplitRange;
use crate::segments::SegmentSource;

/// A [`LayoutReader`] for chunked layouts.
pub struct ChunkedReader {
    layout: ChunkedLayout,
    name: Arc<str>,
    lazy_children: LazyReaderChildren,
    /// Lazily computed classification of which chunks register no interior splits, letting
    /// [`ChunkedReader::register_splits`] avoid materializing those chunks' readers.
    chunk_skips: OnceCell<ChunkSkips>,
    /// Lazily computed classification of which chunks return their input mask from pruning
    /// evaluation, letting [`ChunkedReader::pruning_evaluation`] avoid materializing those
    /// chunks' readers.
    chunk_pruning_skips: OnceCell<ChunkSkips>,
}

/// Which chunks of a chunked layout a traversal can skip without materializing them.
enum ChunkSkips {
    /// Every chunk can be skipped (e.g. all-flat chunks).
    All,
    /// No chunk can be skipped.
    None,
    /// Per-chunk answers.
    Mixed(Box<[bool]>),
}

impl ChunkSkips {
    /// Classify the chunks by `skip`, which must answer without materializing the chunk.
    fn classify(nchildren: usize, skip: impl Fn(usize) -> bool) -> Self {
        if nchildren == 0 {
            return Self::All;
        }
        let skips = (0..nchildren).map(skip).collect::<Box<[bool]>>();
        if skips.iter().all(|&skip| skip) {
            Self::All
        } else if skips.iter().all(|&skip| !skip) {
            Self::None
        } else {
            Self::Mixed(skips)
        }
    }

    fn skips(&self, chunk_idx: usize) -> bool {
        match self {
            Self::All => true,
            Self::None => false,
            Self::Mixed(skips) => skips[chunk_idx],
        }
    }
}

static UNKNOWN: LazyLock<Arc<str>> = LazyLock::new(|| Arc::from("chunked-child"));

impl ChunkedReader {
    pub fn new(
        layout: ChunkedLayout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: LayoutReaderContext,
    ) -> Self {
        let lazy_children = if cfg!(debug_assertions) {
            // format!() has non-marginal overhead for short queries like random
            // access benchmarks
            let nchildren = layout.nchildren();
            let dtypes = vec![layout.dtype().clone(); nchildren];
            let names = (0..nchildren)
                .map(|idx| Arc::from(format!("{name}.[{idx}]")))
                .collect();
            LazyReaderChildren::new(
                Arc::clone(layout.children()),
                dtypes,
                names,
                segment_source,
                session.clone(),
                ctx,
            )
        } else {
            LazyReaderChildren::new_uniform(
                Arc::clone(layout.children()),
                layout.dtype().clone(),
                Arc::clone(&*UNKNOWN),
                segment_source,
                session.clone(),
                ctx,
            )
        };

        Self {
            layout,
            name,
            lazy_children,
            chunk_skips: OnceCell::new(),
            chunk_pruning_skips: OnceCell::new(),
        }
    }

    /// Return the [`LayoutReader`] for the given chunk.
    fn chunk_reader(&self, idx: usize) -> VortexResult<&LayoutReaderRef> {
        self.lazy_children.get(idx)
    }

    /// Classify which chunks are known to be indivisible, without materializing any chunk
    /// layouts or readers.
    fn chunk_skips(&self) -> &ChunkSkips {
        self.chunk_skips.get_or_init(|| {
            let children = self.layout.children();
            ChunkSkips::classify(self.layout.nchildren(), |idx| {
                children.child_is_indivisible(idx)
            })
        })
    }

    /// Classify which chunks are known to return their input mask from pruning evaluation,
    /// without materializing any chunk layouts or readers.
    fn chunk_pruning_skips(&self) -> &ChunkSkips {
        self.chunk_pruning_skips.get_or_init(|| {
            let children = self.layout.children();
            ChunkSkips::classify(self.layout.nchildren(), |idx| {
                children.child_is_pruning_passthrough(idx)
            })
        })
    }

    fn chunk_offset(&self, idx: usize) -> u64 {
        if idx >= self.layout.chunk_offsets.len() {
            vortex_panic!(
                "Internal error: Chunk offset {idx} out of bounds (num_children: {}, num_offsets: {}). \
                This indicates a bug in ChunkedReader initialization or chunk_range calculation.",
                self.layout.nchildren(),
                self.layout.chunk_offsets.len()
            )
        }
        self.layout.chunk_offsets[idx]
    }

    fn chunk_range(&self, row_range: &Range<u64>) -> Range<usize> {
        let start_chunk = self
            .layout
            .chunk_offsets
            .binary_search(&row_range.start)
            .unwrap_or_else(|x| x.saturating_sub(1));
        let end_chunk = self
            .layout
            .chunk_offsets
            .binary_search(&row_range.end)
            .unwrap_or_else(|x| x);
        start_chunk..end_chunk
    }

    fn ranges<'a>(
        &'a self,
        row_range: &'a Range<u64>,
    ) -> impl Iterator<Item = (usize, u64, Range<u64>, Range<usize>)> + 'a {
        self.chunk_range(row_range).map(move |chunk_idx| {
            // Figure out the chunk row range relative to the mask's row range.
            let chunk_row_range = self.chunk_offset(chunk_idx)..self.chunk_offset(chunk_idx + 1);
            let chunk_start = chunk_row_range.start;

            // Find the intersection of the mask and the chunk row ranges.
            let intersecting_row_range =
                row_range.start.max(chunk_row_range.start)..row_range.end.min(chunk_row_range.end);
            let intersecting_len = usize::try_from(
                intersecting_row_range
                    .end
                    .checked_sub(intersecting_row_range.start)
                    .vortex_expect("Invalid row range"),
            )
            .vortex_expect("Row range length exceeds usize::MAX");

            // Figure out the offset into the mask.
            let mask_relative_start = usize::try_from(
                intersecting_row_range
                    .start
                    .checked_sub(row_range.start)
                    .vortex_expect("Invalid row range"),
            )
            .vortex_expect("Mask offset exceeds usize::MAX");
            let mask_relative_end = mask_relative_start
                .checked_add(intersecting_len)
                .vortex_expect("Mask range calculation overflow");
            let mask_range = mask_relative_start..mask_relative_end;

            // Figure out the row range within the chunk.
            let chunk_relative_start = intersecting_row_range
                .start
                .checked_sub(chunk_row_range.start)
                .vortex_expect("Chunk range calculation underflow");
            let chunk_relative_end = chunk_relative_start
                .checked_add(intersecting_len as u64)
                .vortex_expect("Chunk range calculation overflow");
            let chunk_range = chunk_relative_start..chunk_relative_end;

            (chunk_idx, chunk_start, chunk_range, mask_range)
        })
    }
}

impl LayoutReader for ChunkedReader {
    fn name(&self) -> &Arc<str> {
        &self.name
    }

    fn dtype(&self) -> &DType {
        self.layout.dtype()
    }

    fn row_count(&self) -> u64 {
        self.layout.row_count()
    }

    fn register_splits(
        &self,
        field_mask: &[FieldMask],
        split_range: &SplitRange,
        splits: &mut RowSplits,
    ) -> VortexResult<()> {
        split_range.check_bounds(self.layout.row_count())?;

        if split_range.is_empty() {
            return Ok(());
        }

        let row_range = split_range.row_range();
        let row_offset = split_range.row_offset();

        // Fast path: no chunk has interior splits (e.g. all-flat chunks), so the splits are
        // exactly the chunk-end boundaries — no chunk layouts or readers needed.
        if matches!(self.chunk_skips(), ChunkSkips::All) {
            let chunk_range = self.chunk_range(row_range);
            if chunk_range.is_empty() {
                return Ok(());
            }
            let offsets = &self.layout.chunk_offsets;
            // The boundaries below are all bounded by the last one, so a single overflow check
            // covers the whole batch.
            let last = row_offset
                .checked_add(offsets[chunk_range.end].min(row_range.end))
                .vortex_expect("Chunked layout split offset overflow");
            splits.reserve(chunk_range.len());
            splits.extend_ascending(
                offsets[chunk_range.start + 1..chunk_range.end]
                    .iter()
                    .map(|&offset| row_offset + offset)
                    .chain(once(last)),
            );
            return Ok(());
        }

        let iter = self.ranges(row_range);
        splits.reserve(iter.size_hint().0);

        let chunk_skips = self.chunk_skips();

        for (chunk_idx, chunk_start, child_range, _) in iter {
            let child_end = child_range.end;

            // Children without interior splits (e.g. flat) would only re-register this chunk's
            // end boundary, so skip materializing a layout and reader for them.
            if !chunk_skips.skips(chunk_idx) {
                let child = self.chunk_reader(chunk_idx)?;
                let child_row_offset = row_offset
                    .checked_add(chunk_start)
                    .vortex_expect("Chunked layout split offset overflow");
                let child_split_range = SplitRange::try_new(child_row_offset, child_range)?;

                child.register_splits(field_mask, &child_split_range, splits)?;
            }

            // Register the split indicating the end of this chunk
            splits.push(
                row_offset
                    .checked_add(chunk_start + child_end)
                    .vortex_expect("Chunked layout split offset overflow"),
            );
        }

        Ok(())
    }

    fn pruning_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        if row_range.is_empty() {
            return Ok(MaskFuture::ready(mask));
        }

        // Fast path: every chunk returns its slice of the mask unchanged (e.g. all-flat
        // chunks), so their concatenation is the mask itself — no chunk layouts or readers
        // needed.
        let pruning_skips = self.chunk_pruning_skips();
        if matches!(pruning_skips, ChunkSkips::All) {
            return Ok(MaskFuture::ready(mask));
        }

        let mut chunk_evals = vec![];

        for (chunk_idx, _, chunk_range, mask_range) in self.ranges(row_range) {
            // A pass-through chunk would return this slice unchanged, so skip materializing a
            // layout and reader for it.
            if pruning_skips.skips(chunk_idx) {
                chunk_evals.push(MaskFuture::ready(mask.slice(mask_range)));
                continue;
            }
            let chunk_reader = self.chunk_reader(chunk_idx)?;
            let chunk_eval = chunk_reader
                .pruning_evaluation(&chunk_range, expr, mask.slice(mask_range))
                .map_err(|err| {
                    err.with_context(format!(
                        "While evaluating pruning filter on chunk {chunk_idx}"
                    ))
                })?;

            chunk_evals.push(chunk_eval);
        }

        let name = Arc::clone(&self.name);
        Ok(MaskFuture::new(mask.len(), async move {
            trace!(
                "Chunked pruning evaluation {} (mask = {})",
                name,
                mask.density()
            );

            // Split the mask over each chunk.
            let masks: Vec<_> = FuturesOrdered::from_iter(chunk_evals).try_collect().await?;

            // If there is only one mask, we can return it directly.
            if masks.len() == 1 {
                return Ok(masks.into_iter().next().vortex_expect("one mask"));
            }

            // Combine the masks.
            Ok(Mask::from_iter(masks))
        }))
    }

    fn filter_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        if row_range.is_empty() {
            return Ok(mask);
        }

        let mut chunk_evals = vec![];

        for (chunk_idx, _, chunk_range, mask_range) in self.ranges(row_range) {
            let chunk_reader = self.chunk_reader(chunk_idx)?;
            let chunk_eval = chunk_reader
                .filter_evaluation(&chunk_range, expr, mask.slice(mask_range))
                .map_err(|err| {
                    err.with_context(format!("While evaluating filter on chunk {chunk_idx}"))
                })?;
            chunk_evals.push(chunk_eval);
        }

        let name = Arc::clone(&self.name);
        Ok(MaskFuture::new(mask.len(), async move {
            trace!("Chunked mask evaluation {}", name);

            // Split the mask over each chunk.
            let masks: Vec<_> = FuturesOrdered::from_iter(chunk_evals).try_collect().await?;

            // If there is only one mask, we can return it directly.
            if masks.len() == 1 {
                return Ok(masks.into_iter().next().vortex_expect("one mask"));
            }

            // Combine the masks.
            Ok(Mask::from_iter(masks))
        }))
    }

    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<BoxFuture<'static, VortexResult<ArrayRef>>> {
        if row_range.is_empty() {
            return Ok(future::ready(Ok(Canonical::empty(expr.dtype()).into_array())).boxed());
        }

        let mut chunk_evals = vec![];

        for (chunk_idx, _, chunk_range, mask_range) in self.ranges(row_range) {
            let chunk_mask = mask.slice(mask_range);

            // A chunk known to have no selected rows is not read, decoded or filtered, and adds
            // no empty chunk to the result. Random row reads select few rows from many chunks.
            if chunk_mask.peek().is_some_and(Mask::all_false) {
                continue;
            }

            let chunk_reader = self.chunk_reader(chunk_idx)?;
            let chunk_eval = chunk_reader
                .projection_evaluation(&chunk_range, expr, chunk_mask)
                .map_err(|err| {
                    err.with_context(format!("While evaluating projection on chunk {chunk_idx}"))
                })?;
            chunk_evals.push(chunk_eval);
        }

        if chunk_evals.is_empty() {
            return Ok(future::ready(Ok(Canonical::empty(expr.dtype()).into_array())).boxed());
        }

        Ok(async move {
            // Split the mask over each chunk.
            let chunks: Vec<_> = FuturesOrdered::from_iter(chunk_evals).try_collect().await?;

            vortex_ensure!(!chunks.is_empty(), "Empty chunks were checked earlier");

            // If there is only one chunk, we can return it directly.
            if chunks.len() == 1 {
                return Ok(chunks.into_iter().next().vortex_expect("one chunk"));
            }

            let return_dtype = chunks[0].dtype().clone();
            // Combine the arrays.
            Ok(ChunkedArray::try_new(chunks, return_dtype)?.into_array())
        }
        .boxed())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod test {
    use std::sync::Arc;

    use futures::stream;
    use rstest::fixture;
    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::Chunked;
    use vortex_array::arrays::chunked::ChunkedArrayExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::FieldMask;
    use vortex_array::dtype::Nullability::NonNullable;
    use vortex_array::dtype::PType;
    use vortex_array::expr::root;
    use vortex_buffer::buffer;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_mask::Mask;
    use vortex_session::registry::ReadContext;

    use super::ChunkedReader;
    use crate::LayoutRef;
    use crate::LayoutStrategy;
    use crate::OwnedLayoutChildren;
    use crate::layouts::chunked::ChunkedLayout;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::flat::FlatLayout;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::scan::split_by::SplitBy;
    use crate::segments::SegmentId;
    use crate::segments::SegmentSource;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialStreamAdapter;
    use crate::sequence::SequentialStreamExt as _;
    use crate::test::SESSION;
    use crate::test::new_session;

    #[fixture]
    /// Create a chunked layout with three chunks of primitive arrays.
    fn chunked_layout() -> (Arc<dyn SegmentSource>, LayoutRef) {
        let ctx = ArrayContext::empty();

        let segments = Arc::new(TestSegments::default());
        let strategy = ChunkedLayoutStrategy::new(FlatLayoutStrategy::default());
        let (mut sequence_id, eof) = SequenceId::root().split();
        let segments2 = Arc::<TestSegments>::clone(&segments);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(
                    ctx.into(),
                    segments2,
                    SequentialStreamAdapter::new(
                        DType::Primitive(PType::I32, NonNullable),
                        stream::iter([
                            Ok((sequence_id.advance(), buffer![1, 2, 3].into_array())),
                            Ok((sequence_id.advance(), buffer![4, 5, 6].into_array())),
                            Ok((sequence_id.advance(), buffer![7, 8, 9].into_array())),
                        ]),
                    )
                    .sendable(),
                    eof,
                    &session,
                )
                .await
        })
        .unwrap();

        (segments, layout)
    }

    fn nested_chunked_layout() -> LayoutRef {
        let dtype = DType::Primitive(PType::U8, NonNullable);
        let ctx = ReadContext::new([]);
        let flat = |segment_id| {
            FlatLayout::new(5, dtype.clone(), SegmentId::from(segment_id), ctx.clone())
                .into_layout()
        };
        let nested = |first_segment_id| {
            ChunkedLayout::new(
                10,
                dtype.clone(),
                OwnedLayoutChildren::layout_children(vec![
                    flat(first_segment_id),
                    flat(first_segment_id + 1),
                ]),
            )
            .into_layout()
        };

        ChunkedLayout::new(
            30,
            dtype.clone(),
            OwnedLayoutChildren::layout_children(vec![nested(0), nested(2), nested(4)]),
        )
        .into_layout()
    }

    #[rstest]
    #[case(0..30, [0, 5, 10, 15, 20, 25, 30])]
    #[case(7..23, [7, 10, 15, 20, 23])]
    fn test_nested_chunked_layout_splits(
        #[case] row_range: std::ops::Range<u64>,
        #[case] expected: impl IntoIterator<Item = u64>,
    ) {
        let layout = nested_chunked_layout();
        let reader = layout
            .new_reader(
                "".into(),
                Arc::new(TestSegments::default()),
                &SESSION,
                &Default::default(),
            )
            .unwrap();

        let splits = SplitBy::Layout
            .splits(reader.as_ref(), &row_range, &[FieldMask::All])
            .unwrap();

        assert_eq!(splits, expected.into_iter().collect::<Vec<_>>());
    }

    #[rstest]
    fn test_chunked_evaluator(
        #[from(chunked_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) {
        block_on(|_h| async {
            let mut ctx = SESSION.create_execution_ctx();
            let reader = layout
                .new_reader("".into(), segments, &SESSION, &Default::default())
                .unwrap();
            let expr = root().bind(reader.dtype()).unwrap();
            let result = reader
                .projection_evaluation(
                    &(0..layout.row_count()),
                    &expr,
                    MaskFuture::new_true(usize::try_from(layout.row_count()).unwrap()),
                )
                .unwrap()
                .await
                .unwrap();

            let expected = buffer![1i32, 2, 3, 4, 5, 6, 7, 8, 9].into_array();
            assert_arrays_eq!(result, expected, &mut ctx);
        })
    }

    /// Evaluate the whole layout with `mask`, as a projection of every column.
    fn evaluate(
        (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
        mask: MaskFuture,
    ) -> ArrayRef {
        block_on(|_h| async {
            let reader = layout
                .new_reader("".into(), segments, &SESSION, &Default::default())
                .unwrap();
            let expr = root().bind(reader.dtype()).unwrap();
            reader
                .projection_evaluation(&(0..layout.row_count()), &expr, mask)
                .unwrap()
                .await
                .unwrap()
        })
    }

    #[rstest]
    fn test_known_mask_skips_unselected_chunks(
        #[from(chunked_layout)] layout: (Arc<dyn SegmentSource>, LayoutRef),
    ) {
        let mut ctx = SESSION.create_execution_ctx();
        let mask = Mask::from_indices(9, vec![0, 7]);
        let result = evaluate(layout, MaskFuture::ready(mask));

        // The middle chunk has no selected rows, so it adds no chunk.
        let chunked = result.as_opt::<Chunked>().unwrap();
        assert_eq!(chunked.nchunks(), 2);
        assert_arrays_eq!(result, buffer![1i32, 8].into_array(), &mut ctx);
    }

    #[rstest]
    fn test_known_all_false_mask_reads_nothing(
        #[from(chunked_layout)] layout: (Arc<dyn SegmentSource>, LayoutRef),
    ) {
        let result = evaluate(layout, MaskFuture::ready(Mask::new_false(9)));
        assert_eq!(result.len(), 0);
    }

    /// Prune `layout` over `row_range` with `mask`, returning the mask and how many chunk
    /// readers the evaluation built.
    fn prune(layout: &LayoutRef, row_range: std::ops::Range<u64>, mask: Mask) -> (Mask, usize) {
        block_on(|_h| async {
            let reader = layout
                .new_reader(
                    "".into(),
                    Arc::new(TestSegments::default()),
                    &SESSION,
                    &Default::default(),
                )
                .unwrap();
            let expr = root().bind(reader.dtype()).unwrap();
            let pruned = reader
                .pruning_evaluation(&row_range, &expr, mask)
                .unwrap()
                .await
                .unwrap();
            let chunked = reader.as_any().downcast_ref::<ChunkedReader>().unwrap();
            (pruned, chunked.lazy_children.built())
        })
    }

    #[rstest]
    fn test_flat_chunks_prune_to_the_input_mask_without_readers(
        #[from(chunked_layout)] (_, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) {
        let mask = Mask::from_indices(7, vec![0, 3, 6]);
        let (pruned, built) = prune(&layout, 1..8, mask.clone());
        assert_eq!(pruned, mask);
        assert_eq!(built, 0);
    }

    #[rstest]
    #[case(0..20, Mask::from_indices(20, vec![1, 6, 12, 19]), 1)]
    #[case(0..5, Mask::from_indices(5, vec![1]), 0)]
    #[case(3..12, Mask::from_indices(9, vec![0, 4, 8]), 1)]
    fn test_mixed_chunks_build_readers_only_for_chunks_not_known_to_pass_through(
        #[case] row_range: std::ops::Range<u64>,
        #[case] mask: Mask,
        #[case] expected_built: usize,
    ) {
        let dtype = DType::Primitive(PType::U8, NonNullable);
        let ctx = ReadContext::new([]);
        let flat = |row_count, segment_id| {
            FlatLayout::new(
                row_count,
                dtype.clone(),
                SegmentId::from(segment_id),
                ctx.clone(),
            )
            .into_layout()
        };
        // A flat chunk, a chunked chunk of two flat chunks, and a flat chunk: rows 0..5,
        // 5..15 and 15..20.
        let nested = ChunkedLayout::new(
            10,
            dtype.clone(),
            OwnedLayoutChildren::layout_children(vec![flat(5, 1), flat(5, 2)]),
        )
        .into_layout();
        let layout = ChunkedLayout::new(
            20,
            dtype.clone(),
            OwnedLayoutChildren::layout_children(vec![flat(5, 0), nested, flat(5, 3)]),
        )
        .into_layout();

        let (pruned, built) = prune(&layout, row_range, mask.clone());
        assert_eq!(pruned, mask);
        assert_eq!(built, expected_built);
    }

    #[rstest]
    fn test_pending_mask_selects_the_same_rows(
        #[from(chunked_layout)] layout: (Arc<dyn SegmentSource>, LayoutRef),
    ) {
        let mut ctx = SESSION.create_execution_ctx();
        let mask = Mask::from_indices(9, vec![0, 7]);
        let pending = MaskFuture::new(9, async move { Ok(mask) });
        assert!(pending.peek().is_none());

        let result = evaluate(layout, pending);
        assert_arrays_eq!(result, buffer![1i32, 8].into_array(), &mut ctx);
    }
}
