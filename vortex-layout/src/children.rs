// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::fmt::Formatter;
use std::sync::Arc;

use flatbuffers::Follow;
use itertools::Itertools;
use once_cell::sync::OnceCell;
use vortex_array::dtype::DType;
use vortex_array::flatbuffers::FlatBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;
use vortex_utils::aliases::hash_map::HashMap;

use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutPluginRef;
use crate::LayoutRef;
use crate::VisitCx;
use crate::VisitedPosition;
use crate::flatbuffers::layout as fbl;
use crate::layouts::foreign::new_foreign_layout;
use crate::segments::SegmentId;
use crate::session::LayoutRegistry;
use crate::session::LayoutSessionExt;

/// Abstract way of accessing the children of a layout.
///
/// This allows us to abstract over the lazy flatbuffer-based layouts, as well as the in-memory
/// layout trees.
pub trait LayoutChildren: 'static + Send + Sync {
    fn to_arc(&self) -> Arc<dyn LayoutChildren>;

    fn child(&self, idx: usize, dtype: &DType) -> VortexResult<LayoutRef>;

    /// Build without retaining a newly constructed child, where supported.
    fn child_uncached(&self, idx: usize, dtype: &DType) -> VortexResult<LayoutRef> {
        self.child(idx, dtype)
    }

    /// Visit one child at the position selected by the caller.
    fn visit_child(&self, idx: usize, dtype: &DType, cx: &mut VisitCx<'_>) -> VortexResult<()> {
        cx.materialised(self.child(idx, dtype)?.as_ref())
    }

    /// Visit row chunks in order, borrowing the parent's dtype for the whole batch.
    fn visit_children(&self, dtype: &DType, cx: &mut VisitCx<'_>) -> VortexResult<()> {
        let mut offset = 0;
        for idx in 0..self.nchildren() {
            cx.position = VisitedPosition::Positioned(cx.row_offsets().then_some(offset));
            self.visit_child(idx, dtype, cx)?;
            offset += self.child_row_count(idx);
        }
        Ok(())
    }

    /// Rebuild the owner node from the same verified flatbuffer with an independent child cache.
    /// Struct leaves the new cache empty; Zoned populates it eagerly during deserialization.
    /// Returns `None` when these children are not flatbuffer-backed.
    fn rebuild_owner(&self, _dtype: &DType) -> Option<VortexResult<LayoutRef>> {
        None
    }

    /// [`Self::rebuild_owner`] under `session`: the rebuilt node and every child it later builds
    /// use `session` and its layout registry instead of the ones these children were parsed with.
    fn rebuild_owner_in(
        &self,
        _dtype: &DType,
        _session: &VortexSession,
    ) -> Option<VortexResult<LayoutRef>> {
        None
    }

    /// Number of retained child cache entries, when this adapter has a cache.
    fn cached_children(&self) -> usize {
        0
    }

    fn child_row_count(&self, idx: usize) -> u64;

    fn nchildren(&self) -> usize;

    /// Visit every child row count in order without materializing children.
    fn visit_child_row_counts(
        &self,
        visit: &mut dyn FnMut(u64) -> VortexResult<()>,
    ) -> VortexResult<()> {
        (0..self.nchildren()).try_for_each(|idx| visit(self.child_row_count(idx)))
    }

    /// Returns `true` if the child at `idx` is known — without materializing it — to be
    /// indivisible: it registers no split boundaries strictly inside its row range (see
    /// [`VTable::is_indivisible`](crate::VTable::is_indivisible)).
    ///
    /// Implementations must conservatively return `false` when answering would require
    /// materializing the child.
    fn child_is_indivisible(&self, _idx: usize) -> bool {
        false
    }

    /// Returns `true` if the child at `idx` is known — without materializing it — to return its
    /// input mask from pruning evaluation unchanged (see
    /// [`VTable::is_pruning_passthrough`](crate::VTable::is_pruning_passthrough)).
    ///
    /// Implementations must conservatively return `false` when answering would require
    /// materializing the child.
    fn child_is_pruning_passthrough(&self, _idx: usize) -> bool {
        false
    }
}

impl Debug for dyn LayoutChildren {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LayoutChildren")
            .field("nchildren", &self.nchildren())
            .finish()
    }
}

impl LayoutChildren for Arc<dyn LayoutChildren> {
    fn to_arc(&self) -> Arc<dyn LayoutChildren> {
        Arc::clone(self)
    }

    fn child(&self, idx: usize, dtype: &DType) -> VortexResult<LayoutRef> {
        self.as_ref().child(idx, dtype)
    }

    fn child_uncached(&self, idx: usize, dtype: &DType) -> VortexResult<LayoutRef> {
        self.as_ref().child_uncached(idx, dtype)
    }
    fn visit_child(&self, idx: usize, dtype: &DType, cx: &mut VisitCx<'_>) -> VortexResult<()> {
        self.as_ref().visit_child(idx, dtype, cx)
    }
    fn visit_children(&self, dtype: &DType, cx: &mut VisitCx<'_>) -> VortexResult<()> {
        self.as_ref().visit_children(dtype, cx)
    }
    fn rebuild_owner(&self, dtype: &DType) -> Option<VortexResult<LayoutRef>> {
        self.as_ref().rebuild_owner(dtype)
    }
    fn rebuild_owner_in(
        &self,
        dtype: &DType,
        session: &VortexSession,
    ) -> Option<VortexResult<LayoutRef>> {
        self.as_ref().rebuild_owner_in(dtype, session)
    }
    fn cached_children(&self) -> usize {
        self.as_ref().cached_children()
    }

    fn child_row_count(&self, idx: usize) -> u64 {
        self.as_ref().child_row_count(idx)
    }

    fn nchildren(&self) -> usize {
        self.as_ref().nchildren()
    }

    fn visit_child_row_counts(
        &self,
        visit: &mut dyn FnMut(u64) -> VortexResult<()>,
    ) -> VortexResult<()> {
        self.as_ref().visit_child_row_counts(visit)
    }

    fn child_is_indivisible(&self, idx: usize) -> bool {
        self.as_ref().child_is_indivisible(idx)
    }

    fn child_is_pruning_passthrough(&self, idx: usize) -> bool {
        self.as_ref().child_is_pruning_passthrough(idx)
    }
}

/// An implementation of [`LayoutChildren`] for in-memory owned children.
#[derive(Clone)]
pub(crate) struct OwnedLayoutChildren(Vec<LayoutRef>);

impl OwnedLayoutChildren {
    pub fn layout_children(children: Vec<LayoutRef>) -> Arc<dyn LayoutChildren> {
        Arc::new(Self(children))
    }
}

/// Create an in-memory child adapter from owned layout references.
pub fn layout_children(children: Vec<LayoutRef>) -> Arc<dyn LayoutChildren> {
    OwnedLayoutChildren::layout_children(children)
}

/// In-memory implementation of [`LayoutChildren`].
impl LayoutChildren for OwnedLayoutChildren {
    fn to_arc(&self) -> Arc<dyn LayoutChildren> {
        Arc::new(self.clone())
    }

    fn child(&self, idx: usize, dtype: &DType) -> VortexResult<LayoutRef> {
        if idx >= self.0.len() {
            vortex_bail!("Child index out of bounds: {} of {}", idx, self.0.len());
        }
        let child = &self.0[idx];
        if child.dtype() != dtype {
            vortex_bail!("Child dtype mismatch: {} != {}", child.dtype(), dtype);
        }
        Ok(Arc::clone(child))
    }

    fn child_row_count(&self, idx: usize) -> u64 {
        self.0[idx].row_count()
    }

    fn nchildren(&self) -> usize {
        self.0.len()
    }

    fn child_is_indivisible(&self, idx: usize) -> bool {
        self.0[idx].dyn_is_indivisible()
    }

    fn child_is_pruning_passthrough(&self, idx: usize) -> bool {
        self.0[idx].dyn_is_pruning_passthrough()
    }
}

#[derive(Clone)]
pub(crate) struct ViewedLayoutChildren {
    flatbuffer: FlatBuffer,
    flatbuffer_loc: usize,
    array_read_ctx: ReadContext,
    layout_read_ctx: ReadContext,
    layouts: LayoutRegistry,
    allow_unknown: bool,
    session: VortexSession,
    state: Option<Arc<ViewedChildState>>,
}

/// Shared across adapters cloned during layout deserialization.
struct ViewedChildState {
    len: usize,
    cache: OnceCell<Box<[OnceCell<LayoutRef>]>>,
    /// Classify traits against the registry published when this node opened.
    trait_layouts: Arc<HashMap<LayoutId, LayoutPluginRef>>,
    traits: OnceCell<Box<[u8]>>,
}

/// Bits computed from the flatbuffer encoding tags.
struct ChildTraits;

impl ChildTraits {
    const INDIVISIBLE: u8 = 1;
    const PRUNING_PASSTHROUGH: u8 = 1 << 1;
}

impl ViewedLayoutChildren {
    /// Create a new [`ViewedLayoutChildren`] from the given parameters.
    ///
    /// # Safety
    ///
    /// Assumes the flatbuffer is validated and that the `flatbuffer_loc` is the correct offset
    pub(super) unsafe fn new_unchecked(
        flatbuffer: FlatBuffer,
        flatbuffer_loc: usize,
        array_read_ctx: ReadContext,
        layout_read_ctx: ReadContext,
        layouts: LayoutRegistry,
        allow_unknown: bool,
        session: VortexSession,
    ) -> Self {
        // SAFETY: guaranteed by caller.
        let len = unsafe { fbl::Layout::follow(flatbuffer.as_ref(), flatbuffer_loc) }
            .children()
            .unwrap_or_default()
            .len();
        let state = (len != 0).then(|| {
            Arc::new(ViewedChildState {
                len,
                cache: OnceCell::new(),
                trait_layouts: layouts.snapshot(),
                traits: OnceCell::new(),
            })
        });
        Self {
            flatbuffer,
            flatbuffer_loc,
            array_read_ctx,
            layout_read_ctx,
            layouts,
            allow_unknown,
            session,
            state,
        }
    }

    fn cached_child(&self, idx: usize) -> Option<&LayoutRef> {
        self.state.as_ref()?.cache.get()?[idx].get()
    }

    fn child_has_trait(&self, idx: usize, flag: u8) -> bool {
        let Some(state) = self.state.as_ref().filter(|state| idx < state.len) else {
            return false;
        };
        let traits = state
            .traits
            .get_or_init(|| self.compute_child_traits(state));
        traits[idx] & flag != 0
    }

    fn compute_child_traits(&self, state: &ViewedChildState) -> Box<[u8]> {
        // Unknown encodings have no traits, so callers try to materialize the child.
        // Reuse the last tag's bits: chunked columns usually have a single child encoding.
        let mut last: Option<(u16, u8)> = None;
        self.flatbuffer()
            .children()
            .unwrap_or_default()
            .iter()
            .map(|child| {
                let tag = child.encoding();
                if let Some((seen, bits)) = last
                    && seen == tag
                {
                    return bits;
                }
                let bits = self
                    .layout_read_ctx
                    .resolve(tag)
                    .and_then(|encoding_id| state.trait_layouts.get(&encoding_id))
                    .map_or(0, |encoding| {
                        let mut bits = 0;
                        if encoding.is_indivisible() {
                            bits |= ChildTraits::INDIVISIBLE;
                        }
                        if encoding.is_pruning_passthrough() {
                            bits |= ChildTraits::PRUNING_PASSTHROUGH;
                        }
                        bits
                    });
                last = Some((tag, bits));
                bits
            })
            .collect()
    }

    /// Return the flatbuffer layout message.
    fn flatbuffer(&self) -> fbl::Layout<'_> {
        // SAFETY: flatbuffer_loc is guaranteed to be a valid offset into the flatbuffer
        // as it was constructed from a validated flatbuffer in ViewedLayoutChildren::try_new.
        // The lifetime of the returned Layout is tied to self, ensuring the buffer remains valid.
        unsafe { fbl::Layout::follow(self.flatbuffer.as_ref(), self.flatbuffer_loc) }
    }

    pub(super) fn build_child(&self, idx: usize, dtype: &DType) -> VortexResult<LayoutRef> {
        self.build_layout(
            self.flatbuffer().children().unwrap_or_default().get(idx),
            dtype,
        )
    }

    // Cached, uncached and unmodelled visits all use the original build body.
    pub(super) fn build_layout(
        &self,
        fb_child: fbl::Layout<'_>,
        dtype: &DType,
    ) -> VortexResult<LayoutRef> {
        // SAFETY: same validated flatbuffer; fb_child._tab.loc() is a valid offset
        // We need this to avoid re-initializing cache here
        let viewed_children = unsafe {
            ViewedLayoutChildren::new_unchecked(
                self.flatbuffer.clone(),
                fb_child._tab.loc(),
                self.array_read_ctx.clone(),
                self.layout_read_ctx.clone(),
                self.layouts.clone(),
                self.allow_unknown,
                self.session.clone(),
            )
        };

        let encoding_id = self
            .layout_read_ctx
            .resolve(fb_child.encoding())
            .ok_or_else(|| vortex_err!("Unknown layout encoding index: {}", fb_child.encoding()))?;
        let Some(encoding) = self.layouts.get(&encoding_id) else {
            if self.allow_unknown {
                return viewed_children.foreign_layout_from_fb(fb_child, dtype);
            }
            vortex_bail!("Unknown layout encoding: {encoding_id}");
        };

        let build_ctx = LayoutBuildContext {
            session: &self.session,
            array_read_ctx: &self.array_read_ctx,
        };
        encoding.deserialize(
            LayoutDeserialization {
                serialized_id: encoding_id,
                dtype,
                row_count: fb_child.row_count(),
                metadata: fb_child
                    .metadata()
                    .map(|m| m.bytes())
                    .unwrap_or_else(|| &[]),
                segment_ids: fb_child
                    .segments()
                    .unwrap_or_default()
                    .iter()
                    .map(SegmentId::from)
                    .collect_vec(),
                children: &viewed_children,
            },
            &build_ctx,
        )
    }

    pub(super) fn read_context(&self) -> &ReadContext {
        &self.layout_read_ctx
    }
    pub(super) fn registry(&self) -> &LayoutRegistry {
        &self.layouts
    }

    fn foreign_layout_from_fb(
        &self,
        fb_layout: fbl::Layout<'_>,
        dtype: &DType,
    ) -> VortexResult<LayoutRef> {
        let encoding_id = self
            .layout_read_ctx
            .resolve(fb_layout.encoding())
            .ok_or_else(|| vortex_err!("Encoding not found: {}", fb_layout.encoding()))?;

        let children = fb_layout
            .children()
            .unwrap_or_default()
            .iter()
            .map(|child| self.foreign_layout_from_fb(child, dtype))
            .collect::<VortexResult<Vec<_>>>()?;

        Ok(new_foreign_layout(
            encoding_id,
            dtype.clone(),
            fb_layout.row_count(),
            fb_layout
                .metadata()
                .map(|m| m.bytes().to_vec())
                .unwrap_or_default(),
            fb_layout
                .segments()
                .unwrap_or_default()
                .iter()
                .map(SegmentId::from)
                .collect_vec(),
            children,
        ))
    }
}

impl LayoutChildren for ViewedLayoutChildren {
    fn rebuild_owner(&self, dtype: &DType) -> Option<VortexResult<LayoutRef>> {
        Some(self.build_layout(self.flatbuffer(), dtype))
    }

    fn rebuild_owner_in(
        &self,
        dtype: &DType,
        session: &VortexSession,
    ) -> Option<VortexResult<LayoutRef>> {
        let in_session = Self {
            layouts: session.layouts().registry().clone(),
            session: session.clone(),
            ..self.clone()
        };
        Some(in_session.build_layout(in_session.flatbuffer(), dtype))
    }

    fn to_arc(&self) -> Arc<dyn LayoutChildren> {
        Arc::new(self.clone())
    }

    fn child(&self, idx: usize, dtype: &DType) -> VortexResult<LayoutRef> {
        let Some(state) = self.state.as_ref().filter(|state| idx < state.len) else {
            vortex_bail!("Child index out of bounds: {} of {}", idx, self.nchildren());
        };

        let cache = state
            .cache
            .get_or_init(|| (0..state.len).map(|_| OnceCell::new()).collect());
        let layout_ref = cache[idx].get_or_try_init(|| self.build_child(idx, dtype))?;
        Ok(Arc::clone(layout_ref))
    }

    fn child_uncached(&self, idx: usize, dtype: &DType) -> VortexResult<LayoutRef> {
        if idx >= self.nchildren() {
            vortex_bail!("Child index out of bounds: {} of {}", idx, self.nchildren());
        }
        match self.cached_child(idx) {
            Some(child) => Ok(Arc::clone(child)),
            None => self.build_child(idx, dtype),
        }
    }

    fn visit_child(&self, idx: usize, dtype: &DType, cx: &mut VisitCx<'_>) -> VortexResult<()> {
        if idx >= self.nchildren() {
            vortex_bail!("Child index out of bounds: {} of {}", idx, self.nchildren());
        }
        if let Some(child) = self.cached_child(idx) {
            cx.materialised(child.as_ref())
        } else {
            cx.flatbuffer(
                self,
                self.flatbuffer().children().unwrap_or_default().get(idx),
                dtype,
            )
        }
    }

    fn visit_children(&self, dtype: &DType, cx: &mut VisitCx<'_>) -> VortexResult<()> {
        let children = self.flatbuffer().children().unwrap_or_default();
        let mut offset = 0;
        for (idx, child) in children.iter().enumerate() {
            cx.position = VisitedPosition::Positioned(cx.row_offsets().then_some(offset));
            if let Some(cached) = self.cached_child(idx) {
                cx.materialised(cached.as_ref())?;
            } else {
                cx.stats.batch_children += 1;
                cx.flatbuffer(self, child, dtype)?;
            }
            offset += child.row_count();
        }
        Ok(())
    }

    fn cached_children(&self) -> usize {
        self.state
            .as_ref()
            .and_then(|state| state.cache.get())
            .map_or(0, |cache| {
                cache.iter().filter(|entry| entry.get().is_some()).count()
            })
    }

    fn child_row_count(&self, idx: usize) -> u64 {
        // Efficiently get the row count of the child at the given index, without a full
        // deserialization.
        self.flatbuffer()
            .children()
            .unwrap_or_default()
            .get(idx)
            .row_count()
    }

    fn nchildren(&self) -> usize {
        self.state.as_ref().map_or(0, |state| state.len)
    }

    fn visit_child_row_counts(
        &self,
        visit: &mut dyn FnMut(u64) -> VortexResult<()>,
    ) -> VortexResult<()> {
        self.flatbuffer()
            .children()
            .unwrap_or_default()
            .iter()
            .try_for_each(|child| visit(child.row_count()))
    }

    fn child_is_indivisible(&self, idx: usize) -> bool {
        self.child_has_trait(idx, ChildTraits::INDIVISIBLE)
    }

    fn child_is_pruning_passthrough(&self, idx: usize) -> bool {
        self.child_has_trait(idx, ChildTraits::PRUNING_PASSTHROUGH)
    }
}
