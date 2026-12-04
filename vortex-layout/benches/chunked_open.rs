// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Rebuild a Chunked layout from verified metadata and exercise Flat passthrough pruning.

use std::env;
use std::fs;
use std::hint::black_box;
use std::sync::Arc;

use divan::AllocProfiler;
use divan::Bencher;
use futures::executor::block_on;
use mimalloc::MiMalloc;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::expr::BoundExpression;
use vortex_array::expr::eq;
use vortex_array::expr::lit;
use vortex_array::expr::root;
use vortex_array::flatbuffers::WriteFlatBufferExt;
use vortex_error::VortexExpect;
use vortex_error::vortex_panic;
use vortex_layout::LayoutContext;
use vortex_layout::LayoutRef;
use vortex_layout::layout_children;
use vortex_layout::layout_from_flatbuffer;
use vortex_layout::layouts::chunked::ChunkedLayout;
use vortex_layout::layouts::flat::FlatLayout;
use vortex_layout::segments::SegmentFuture;
use vortex_layout::segments::SegmentId;
use vortex_layout::segments::SegmentSource;
use vortex_layout::session::LayoutSession;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

#[global_allocator]
static GLOBAL: AllocProfiler<MiMalloc> = AllocProfiler::new(MiMalloc);

const CHUNKS: u32 = 8192;
const CHUNK_ROWS: u64 = 4096;
const ROWS: u64 = CHUNKS as u64 * CHUNK_ROWS;

fn main() {
    divan::main();
}

struct NoReads;

impl SegmentSource for NoReads {
    fn request(&self, id: SegmentId) -> SegmentFuture {
        vortex_panic!("Flat passthrough pruning requested {id}");
    }
}

struct Fixture {
    session: VortexSession,
    root: LayoutRef,
    predicate: BoundExpression,
    source: Arc<dyn SegmentSource>,
}

impl Fixture {
    fn new() -> Self {
        let session = VortexSession::empty().with::<LayoutSession>();
        let dtype = DType::Primitive(PType::I64, Nullability::NonNullable);
        let array_ctx = ReadContext::new([]);
        let children = (0..CHUNKS)
            .map(|id| {
                FlatLayout::new(CHUNK_ROWS, dtype.clone(), id.into(), array_ctx.clone())
                    .into_layout()
            })
            .collect();
        let layout =
            ChunkedLayout::new(ROWS, dtype.clone(), layout_children(children)).into_layout();
        let layout_ctx = LayoutContext::default();
        let bytes = layout
            .flatbuffer_writer(&layout_ctx, &session)
            .write_flatbuffer_bytes()
            .vortex_expect("serialize fixture");
        if let Some(path) = env::var_os("VORTEX_CHUNKED_FIXTURE_OUTPUT") {
            fs::write(path, bytes.as_ref()).vortex_expect("save benchmark fixture bytes");
        }
        let verified = layout_from_flatbuffer(
            bytes,
            &dtype,
            &ReadContext::new(layout_ctx.to_ids()),
            &array_ctx,
            &session,
        )
        .vortex_expect("open fixture");
        let predicate = eq(root(), lit(42i64))
            .bind(&dtype)
            .vortex_expect("bind predicate");
        Self {
            session,
            root: verified,
            predicate,
            source: Arc::new(NoReads),
        }
    }

    fn open(&self) -> LayoutRef {
        self.root
            .rebuild_uncached()
            .vortex_expect("verified layout")
            .vortex_expect("deserialize layout")
    }

    fn open_and_prune(&self) -> Mask {
        let layout = self.open();
        let reader = layout
            .new_reader(
                "chunked".into(),
                Arc::clone(&self.source),
                &self.session,
                &Default::default(),
            )
            .vortex_expect("build reader");
        // A stripe-sized subset of the column. The Flat children must leave the mask intact.
        let rows = ROWS / 3;
        let range = rows..2 * rows;
        let mask = Mask::new_true(rows as usize);
        let pending = reader
            .pruning_evaluation(&range, &self.predicate, mask)
            .vortex_expect("plan pruning");
        block_on(pending).vortex_expect("evaluate pruning")
    }
}

#[divan::bench]
fn deserialize(bencher: Bencher) {
    let fixture = Fixture::new();
    bencher.bench_local(|| drop(black_box(fixture.open())));
}

#[divan::bench]
fn deserialize_and_prune(bencher: Bencher) {
    let fixture = Fixture::new();
    let mask = fixture.open_and_prune();
    assert_eq!(mask.true_count(), (ROWS / 3) as usize);
    bencher.bench_local(|| drop(black_box(fixture.open_and_prune())));
}
