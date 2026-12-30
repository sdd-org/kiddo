use aligned_vec::AVec;
use std::fmt::Debug;
use std::mem::MaybeUninit;
use std::ptr::NonNull;

use crate::kd_tree::query_stack::{ScalarStackContext, StackTrait};
use crate::stem_strategy::donnelly::simd_full::{BacktrackBlock3, BacktrackBlock4};
use crate::{Axis, Content};

const MAX_MUTABLE_STEM_LEVEL_SLACK: usize = 4;

/// Cache-line-aligned, phase-specific SIMD query lanes. Strategies initialize
/// only phases and lanes their traversal can reach.
#[doc(hidden)]
#[repr(C, align(64))]
pub struct PreparedBlockQuery<A, const K: usize>(pub [[MaybeUninit<A>; 16]; K]);

impl<A, const K: usize> std::ops::Index<usize> for PreparedBlockQuery<A, K> {
    type Output = [MaybeUninit<A>; 16];

    #[inline(always)]
    fn index(&self, index: usize) -> &Self::Output {
        &self.0[index]
    }
}

/// Trait that needs to be implemented by any potential stem ordering
/// algorithm used by a KdTree.
///
/// To see which stem strategies are available, see the [`stem_strategies`](`crate::stem_strategy`) module.
pub trait StemStrategy: Clone + Debug + Sync + Send + 'static {
    /// The stem index of the root node of the tree
    const ROOT_IDX: usize = 0;

    /// The block size of this strategy
    ///
    /// The default is 1, which means that the strategy is not block-based.
    const BLOCK_SIZE: usize = 1;

    /// Whether construction must pad the stem height to a whole layout block.
    ///
    /// A strategy can use block-shaped addressing without requiring a complete
    /// final block. Such strategies should override this to `false` so that
    /// queries do not traverse synthetic root levels.
    const REQUIRES_BLOCK_ALIGNED_STEM_HEIGHT: bool = Self::BLOCK_SIZE > 1;

    /// Whether this strategy maintains the arithmetic leaf-path index required
    /// by immutable trees' inline continuation-stack query path.
    ///
    /// Level-at-a-time layouts preserve the historical behavior by default.
    /// Block layouts may opt in when their scalar branching operations maintain
    /// an equivalent arithmetic leaf index.
    const SUPPORTS_ARITHMETIC_LEAF_RESOLUTION: bool = Self::BLOCK_SIZE == 1;

    /// Whether a traversal step descends a whole layout block at once, and so
    /// cannot observe a terminal stem that sits partway through a block.
    ///
    /// Such a strategy requires the arithmetic leaf resolution that immutable
    /// trees use. Against the mapped resolution a mutable tree needs, a block
    /// step can stride past a terminal stem and land on a stem index that has no
    /// mapping, so the pairing is rejected at compile time - see
    /// `assert_stem_leaf_strategies_compatible`.
    ///
    /// Block-shaped *addressing* alone does not imply this: strategies that
    /// branch a level at a time observe every terminal stem and work with either
    /// leaf strategy.
    const TRAVERSES_BLOCK_AT_ONCE: bool = false;

    /// Whether scalar descent has dedicated head/tail operations for complete
    /// block-unrolled bodies.
    const USES_UNROLLED_SCALAR_TRAVERSAL: bool = false;

    /// Whether complete blocks use one SIMD comparison to select the near
    /// root-to-terminal path before replaying that path through the ordinary
    /// scalar continuation machinery.
    const USES_SIMD_BLOCK_DESCENT: bool = false;

    /// Whether the strategy prepares phase-specific SIMD query lanes once per
    /// query and reuses them for every complete block.
    #[doc(hidden)]
    const USES_PREPARED_BLOCK_QUERY: bool = false;

    /// Whether SIMD block selection is also used after entering a deferred far
    /// subtree. Initial descent is always eligible when
    /// `USES_SIMD_BLOCK_DESCENT` is set.
    #[doc(hidden)]
    const SIMD_BLOCK_DESCENT_ON_BACKTRACK: bool = true;

    /// Whether this strategy uses the f64 Donnelly<3> block layout whose
    /// eighth slot can carry embedded minimum-item summaries.
    #[doc(hidden)]
    const SUPPORTS_EMBEDDED_MIN_ITEM_SUMMARY: bool = false;

    /// Compact state persisted on scalar backtracking stacks.
    ///
    /// Scalar strategies can use this to store only the state needed to resume a deferred branch.
    /// SIMD / block strategies may ignore this and continue to use custom stack types.
    type DeferredState: Sized;

    /// Query stack context type for backtracking queries.
    ///
    /// Non-block strategies use simple scalar stack context (QueryStackContext).
    /// Block-based SIMD strategies use SimdQueryStackContext.
    type StackContext<A, const K: usize>: Sized
        + crate::kd_tree::query_stack::ScalarStackContext<A, Self::DeferredState>
    where
        Self: Sized;

    /// Query stack type for backtracking queries.
    ///
    /// Non-block strategies use simple scalar stack (QueryStack).
    /// Block-based SIMD strategies use SimdQueryStack.
    type Stack<A, const K: usize>: Default + crate::kd_tree::query_stack::StackTrait<A, Self, K>
    where
        Self: Sized;

    /// Create a new instance of this strategy at the root.
    fn new(stems_ptr: NonNull<u8>) -> Self;

    /// Create a new instance of this strategy at the root, with a dangling pointer.
    ///
    /// Useful for generating traversal indices without performing prefetches
    #[inline(always)]
    fn new_no_ptr() -> Self {
        Self::new(NonNull::dangling())
    }

    /// Returns the block size of this strategy
    #[inline(always)]
    fn block_size() -> usize {
        Self::BLOCK_SIZE
    }

    /// Get the current stem index this strategy points to.
    fn stem_idx(&self) -> usize;

    /// Snapshot the minimal scalar deferred state needed to resume traversal later.
    fn deferred_state(&self) -> Self::DeferredState;

    /// Restore this strategy from deferred scalar traversal state.
    ///
    /// Implementations may assume `self` already holds a valid `stems_ptr`.
    fn rehydrate_deferred_state(&mut self, state: Self::DeferredState);

    /// Get the current leaf index this strategy points to.
    fn leaf_idx(&self) -> usize;

    /// Get the current dimension (query time)
    fn dim<const K: usize>(&self) -> usize;

    /// Get the current dimension (construction time)
    fn construction_dim<const K: usize>(&self) -> usize {
        self.dim::<K>()
    }

    /// Select the terminal child of the complete block rooted at the current
    /// stem. The returned child index encodes the scalar path bits from most to
    /// least significant.
    ///
    /// # Safety
    /// The strategy-specific block rooted at `self` must be present in
    /// `stems`; `K` must be nonzero and `start_dim` must be less than `K`.
    #[doc(hidden)]
    #[inline(always)]
    unsafe fn select_block_child<A: Axis<Coord = A>, const K: usize>(
        &self,
        _stems: &[A],
        _query: &[A; K],
        _start_dim: usize,
    ) -> u8 {
        unreachable!("strategy does not implement SIMD block descent")
    }

    /// Prepare phase-specific SIMD query lanes once for this query.
    #[doc(hidden)]
    #[inline(always)]
    fn prepare_block_query<A: Axis<Coord = A>, const K: usize>(
        _query: &[A; K],
    ) -> PreparedBlockQuery<A, K> {
        PreparedBlockQuery([[MaybeUninit::uninit(); 16]; K])
    }

    /// Select a terminal block child using a query representation prepared by
    /// [`Self::prepare_block_query`].
    ///
    /// # Safety
    /// The strategy-specific block rooted at `self` must be present in
    /// `stems`; `K` must be nonzero and `start_dim` must be less than `K`.
    /// The implementation's prepared lanes must be initialized wherever read.
    #[doc(hidden)]
    #[inline(always)]
    unsafe fn select_prepared_block_child<A: Axis<Coord = A>, const K: usize>(
        &self,
        stems: &[A],
        query: &[A; K],
        _prepared: &PreparedBlockQuery<A, K>,
        start_dim: usize,
    ) -> u8 {
        unsafe { self.select_block_child(stems, query, start_dim) }
    }

    /// Get the current level
    fn level(&self) -> i32;

    /// Advance `self` down to a child in-place.
    fn traverse<A: Axis<Coord = A>, const K: usize>(&mut self, is_right: bool);

    /// Advance `self` down to a child in-place. Specialized for use as one
    /// of the non-final stages when loop-unrolling to the level of a minor tri height
    #[inline(always)]
    fn traverse_head<A: Axis<Coord = A>, const K: usize>(&mut self, is_right: bool) {
        self.traverse::<A, K>(is_right);
    }

    /// Advance `self` down to a child in-place. Specialized for use as the
    /// last stage when loop-unrolled to the level of a minor tri height
    #[inline(always)]
    fn traverse_tail<A: Axis<Coord = A>, const K: usize>(&mut self, is_right: bool) {
        self.traverse::<A, K>(is_right);
    }

    /// Advance `self` down to one child, returning the other.
    /// - `self` mutates into the left child
    /// - return value is the right child
    fn branch<A: Axis<Coord = A>, const K: usize>(&mut self) -> Self;

    /// Advance `self` to the "closer" child, returning the "further" one.
    #[inline(always)]
    fn branch_relative<A: Axis<Coord = A>, const K: usize>(&mut self, is_right: bool) -> Self {
        if is_right {
            let mut right = self.branch::<A, K>();
            std::mem::swap(self, &mut right);
            right
        } else {
            self.branch::<A, K>()
        }
    }

    /// Branch within a known non-final level of a block-unrolled traversal.
    #[inline(always)]
    fn branch_relative_head<A: Axis<Coord = A>, const K: usize>(&mut self, is_right: bool) -> Self {
        self.branch_relative::<A, K>(is_right)
    }

    /// Branch from a known final level of a block-unrolled traversal.
    #[inline(always)]
    fn branch_relative_tail<A: Axis<Coord = A>, const K: usize>(&mut self, is_right: bool) -> Self {
        self.branch_relative::<A, K>(is_right)
    }

    /// Split `self` into two independent child strategies (left, right).
    fn split<A: Axis<Coord = A>, const K: usize>(mut self) -> (Self, Self)
    where
        Self: Sized,
    {
        let right = self.branch::<A, K>();
        (self, right)
    }

    /// Split `self` into (closer, further) given a direction.
    fn split_relative<A: Axis<Coord = A>, const K: usize>(self, is_right: bool) -> (Self, Self)
    where
        Self: Sized,
    {
        let (l, r) = self.split::<A, K>();
        if is_right {
            (r, l)
        } else {
            (l, r)
        }
    }

    /// Get the stem indices where the left and right children would be located.
    /// Returns (left_child_stem_idx, right_child_stem_idx).
    fn child_indices<A: Axis<Coord = A>>(&self) -> (usize, usize);

    /// Whether a mutable split at the current terminal would make this stem
    /// layout impractically sparse.
    ///
    /// The default bounds path depth relative to a compact tree and can be
    /// overridden by strategies with a more precise layout-specific check.
    #[doc(hidden)]
    fn mutable_split_requires_rebuild(&self, leaf_count_after_split: usize) -> bool {
        let compact_terminal_level = leaf_count_after_split
            .checked_next_power_of_two()
            .map_or(usize::MAX, |count| count.ilog2() as usize);
        let layout_padding = Self::BLOCK_SIZE.saturating_sub(1);
        let maximum_level = compact_terminal_level
            .saturating_add(layout_padding)
            .saturating_add(MAX_MUTABLE_STEM_LEVEL_SLACK);
        let prospective_terminal_level = (self.level().max(0) as usize).saturating_add(1);

        prospective_terminal_level > maximum_level
            || prospective_terminal_level >= u32::BITS as usize
    }

    /// Calculate the stem node count for a given leaf node count.
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn get_stem_node_count_from_leaf_node_count(_leaf_node_count: usize) -> usize {
        unimplemented!()
    }

    /// Factor by which to pad the stem node allocation.
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn stem_node_padding_factor() -> usize {
        1
    }

    /// Trim unneeded stem nodes.
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn trim_unneeded_stems<A: Axis<Coord = A>, const K: usize>(
        _stems: &mut AVec<A>,
        _max_stem_level: usize,
    ) {
        // Default: no-op
    }

    /// Emit cache-simulation events while advancing one level in the stem tree.
    ///
    /// Implementations should mirror `traverse` behavior but also report memory
    /// accesses via `event_tx` for the cache simulator.
    #[cfg(feature = "simulator")]
    fn simulate_traverse<A: Axis<Coord = A>, const K: usize>(
        &mut self,
        _is_right: bool,
        _event_tx: &std::sync::mpsc::Sender<crate::test_utils::cache_simulator::Event>,
    ) {
        unimplemented!();
    }

    /// Get the leaf index for a query point using checked scalar traversal.
    ///
    /// # Panics
    ///
    /// Panics if `K` is zero or traversal accesses a missing stem or query dimension.
    #[inline(always)]
    fn get_leaf_idx<A: Axis<Coord = A>, const K: usize>(
        stems: &[A],
        query: &[A; K],
        max_stem_level: i32,
    ) -> usize
    where
        Self: Sized,
    {
        assert!(K > 0, "leaf traversal requires at least one dimension");
        let stems_ptr = NonNull::new(stems.as_ptr() as *mut u8).unwrap();
        let mut stem_strat = Self::new(stems_ptr);

        while stem_strat.level() <= max_stem_level {
            let pivot = stems[stem_strat.stem_idx()];
            let is_right = query[stem_strat.dim::<K>()] >= pivot;
            stem_strat.traverse::<A, K>(is_right);
        }

        stem_strat.leaf_idx()
    }

    /// Get the leaf index using unchecked traversal.
    ///
    /// # Safety
    ///
    /// `K` must be nonzero. `stems` must use this strategy's layout and pivot
    /// ordering for `A` and `K`, and contain every stem reachable through
    /// `max_stem_level` (inclusive),
    /// including any padding read by SIMD block loads. The depth and all traversal
    /// indices must fit the strategy's index representation. Any strategy-specific
    /// alignment and block-height requirements must also hold.
    ///
    /// The default implementation calls the checked version to prevent a breaking change
    unsafe fn get_leaf_idx_unchecked<A: Axis<Coord = A>, const K: usize>(
        stems: &[A],
        query: &[A; K],
        max_stem_level: i32,
    ) -> usize
    where
        Self: Sized,
    {
        Self::get_leaf_idx(stems, query, max_stem_level)
    }

    /// Single step of backtracking traversal.
    ///
    /// Default implementation handles level-by-level traversal with one pivot per step.
    /// Block-based strategies override to handle multiple levels at once with SIMD.
    ///
    /// Returns true if traversal should continue (more levels to go), false if at leaf.
    #[inline(always)]
    ///
    /// # Safety
    /// The strategy must refer to a valid stem in `stems`, `*dim` must be
    /// less than `K`, and the stack and strategy must represent a valid tree
    /// traversal state with sufficient capacity for its continuations.
    ///
    /// ```compile_fail,E0133
    /// #![forbid(unsafe_code)]
    /// use kiddo::{StemStrategy, SquaredEuclidean, stem_strategies::Eytzinger};
    /// use std::ptr::NonNull;
    /// let mut strategy = Eytzinger::new(NonNull::dangling());
    /// let mut stack = <Eytzinger as StemStrategy>::Stack::<f32, 1>::default();
    /// strategy.backtracking_traverse_step::<f32, f32, SquaredEuclidean<f32>, 1>(
    ///     &[], &[0.0], &[0.0], &mut [0.0], &mut 0, 0.0, 0, 1.0, &mut stack,
    /// );
    /// ```
    unsafe fn backtracking_traverse_step<A, O, D, const K: usize>(
        &mut self,
        stems: &[A],
        query: &[A; K],
        query_wide: &[O; K],
        off: &mut [O; K],
        dim: &mut usize,
        rd: O,
        max_stem_level: i32,
        best_dist: O,
        stack: &mut Self::Stack<O, K>,
    ) -> bool
    where
        Self: Sized,
        A: Axis<Coord = A>,
        O: Axis<Coord = O> + BacktrackBlock3 + BacktrackBlock4,
        D: crate::dist::DistanceMetric<A, Output = O>,
        Self::Stack<O, K>: StackTrait<O, Self, K>,
    {
        // Default implementation for scalar strategies
        // SIMD strategies override this entire method
        if self.level() > max_stem_level {
            return false;
        }

        #[cfg(feature = "result_collection_stats")]
        crate::results::result_collection_stats::record_query_scalar_traverse_step();

        #[cfg(feature = "result_collection_stats")]
        {
            let rd_from_off = D::rect_dist_from_off(off);
            crate::results::result_collection_stats::record_query_scalar_rd_off_check(O::cmp(
                rd_from_off,
                rd,
            ));
        }

        let pivot = *unsafe { stems.get_unchecked(self.stem_idx()) };

        if pivot < A::max_value() {
            let query_elem = *unsafe { query.get_unchecked(*dim) };
            let is_right_child = query_elem >= pivot;

            let old_stem_idx = self.stem_idx();
            let far_ctx = self.branch_relative::<A, K>(is_right_child);

            tracing::trace!(
                %pivot,
                dim = %self.dim::<K>(),
                %query_elem,
                %is_right_child,
                %old_stem_idx,
                new_stem_idx = %self.stem_idx(),
                level = self.level(),
                "Traverse down one level"
            );

            let pivot_wide: O = D::widen_coord(pivot);
            let query_elem_wide = *unsafe { query_wide.get_unchecked(*dim) };

            let new_off = O::saturating_dist(query_elem_wide, pivot_wide);
            #[cfg(feature = "test_utils")]
            let old_off = *unsafe { off.get_unchecked(*dim) };
            let rd_far = D::rect_dist_after_update(rd, off, *dim, new_off);

            #[cfg(feature = "test_utils")]
            {
                if crate::test_utils::exact_query_trace::enabled()
                    && std::any::type_name::<A>() == "f64"
                    && std::any::type_name::<O>() == "f64"
                {
                    let pivot_f = unsafe { *(&pivot as *const A as *const f64) };
                    let query_elem_f = unsafe { *(&query_elem as *const A as *const f64) };
                    let old_off_f = unsafe { *(&old_off as *const O as *const f64) };
                    let new_off_f = unsafe { *(&new_off as *const O as *const f64) };
                    let rd_f = unsafe { *(&rd as *const O as *const f64) };
                    let rd_far_f = unsafe { *(&rd_far as *const O as *const f64) };
                    crate::test_utils::exact_query_trace::push(
                        crate::test_utils::exact_query_trace::ExactQueryTraceEvent::ScalarStep {
                            stem_idx: old_stem_idx,
                            level: self.level() - 1,
                            dim: *dim,
                            pivot: pivot_f,
                            query_elem: query_elem_f,
                            is_right_child,
                            old_off: old_off_f,
                            new_off: new_off_f,
                            rd: rd_f,
                            rd_far: rd_far_f,
                            near_stem_idx: self.stem_idx(),
                            far_stem_idx: far_ctx.stem_idx(),
                        },
                    );
                }
            }

            // Only push if the sibling is worth exploring
            if O::cmp(rd_far, best_dist) != std::cmp::Ordering::Greater {
                stack.push(Self::StackContext::<O, K>::from_parts_with_restore_dim(
                    far_ctx.deferred_state(),
                    *dim,
                    new_off,
                    rd_far,
                ));
                #[cfg(feature = "result_collection_stats")]
                crate::results::result_collection_stats::record_query_scalar_far_child_push();
            } else {
                #[cfg(feature = "result_collection_stats")]
                crate::results::result_collection_stats::record_query_scalar_far_child_reject();
            }
        } else {
            self.traverse::<A, K>(false);
        }

        *dim = self.dim::<K>();
        true
    }

    /// Single step of backtracking traversal for interval-aware SIMD exact paths.
    ///
    /// Default implementation ignores the interval bounds and delegates to
    /// `backtracking_traverse_step`.
    ///
    /// # Safety
    /// The strategy and stack must represent a valid tree traversal state,
    /// with sufficient continuation capacity. `*dim` must be less than `K`,
    /// and `stems` must contain the nodes the strategy may traverse.
    #[inline(always)]
    unsafe fn backtracking_traverse_step_with_bounds<A, O, D, const K: usize>(
        &mut self,
        stems: &[A],
        query: &[A; K],
        query_wide: &[O; K],
        lower: &mut [O; K],
        upper: &mut [O; K],
        off: &mut [O; K],
        dim: &mut usize,
        rd: O,
        max_stem_level: i32,
        best_dist: O,
        stack: &mut Self::Stack<O, K>,
    ) -> bool
    where
        Self: Sized,
        A: Axis<Coord = A>,
        O: Axis<Coord = O>
            + crate::stem_strategy::SimdSelectBestChildBlock3
            + BacktrackBlock3
            + BacktrackBlock4,
        D: crate::dist::DistanceMetric<A, Output = O>,
        Self::Stack<O, K>: StackTrait<O, Self, K>,
    {
        let _ = lower;
        let _ = upper;
        unsafe {
            self.backtracking_traverse_step::<A, O, D, K>(
                stems,
                query,
                query_wide,
                off,
                dim,
                rd,
                max_stem_level,
                best_dist,
                stack,
            )
        }
    }

    /// Execute backtracking query with explicit stack.
    ///
    /// Default implementation delegates to KdTree's backtracking_query_with_scratch_impl.
    /// Block-based SIMD strategies can override to use SIMD stack with block pruning.
    ///
    /// This method exists to allow strategies to customize backtracking behavior at compile time.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn backtracking_query_with_scratch<Tree, A, T, O, D, QC, LS, const K2: usize, const B: usize>(
        tree: &Tree,
        query_ctx: &mut QC,
        stack: &mut Self::Stack<O, K2>,
        process_leaf: impl FnMut(usize, &[O; K2], &mut QC),
    ) where
        Self: Sized,
        Tree: crate::kd_tree::KdTreeAccessor<A, T, Self, LS, K2, B>
            + crate::kd_tree::KdTreeQueryOps<A, T, Self, LS, K2, B>,
        A: Axis<Coord = A>,
        T: Content,
        O: Axis<Coord = O>
            + crate::stem_strategy::SimdPrune
            + crate::stem_strategy::SimdSelectBestChildBlock3
            + BacktrackBlock3
            + BacktrackBlock4,
        D: crate::dist::DistanceMetric<A, Output = O>,
        QC: crate::kd_tree::query_context::QueryContext<A, O, K2>,
        LS: crate::LeafStrategy<A, T, Self, K2, B>,
        Self::Stack<O, K2>: StackTrait<O, Self, K2>,
    {
        tree.backtracking_query_with_scratch_impl::<QC, O, D>(query_ctx, stack, process_leaf);
    }

    /// Execute arithmetic-resolution backtracking query with explicit stack.
    ///
    /// Default implementation delegates to KdTree's scalar arithmetic implementation.
    /// Strategies may override this to provide a more specialized arithmetic walk.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn arithmetic_query_with_scratch<Tree, A, T, O, D, QC, LS, const K2: usize, const B: usize>(
        tree: &Tree,
        query_ctx: &mut QC,
        stack: &mut Self::Stack<O, K2>,
        process_leaf: impl FnMut(usize, &[O; K2], &mut QC),
    ) where
        Self: Sized,
        Tree: crate::kd_tree::KdTreeAccessor<A, T, Self, LS, K2, B>
            + crate::kd_tree::KdTreeQueryOps<A, T, Self, LS, K2, B>,
        A: Axis<Coord = A>,
        T: Content,
        O: Axis<Coord = O>
            + crate::stem_strategy::SimdPrune
            + crate::stem_strategy::SimdSelectBestChildBlock3
            + BacktrackBlock3
            + BacktrackBlock4,
        D: crate::dist::DistanceMetric<A, Output = O>,
        QC: crate::kd_tree::query_context::QueryContext<A, O, K2>,
        LS: crate::LeafStrategy<A, T, Self, K2, B>,
        Self::Stack<O, K2>: StackTrait<O, Self, K2>,
    {
        tree.arithmetic_query_with_scratch_impl::<QC, O, D>(query_ctx, stack, process_leaf);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dist::SquaredEuclidean;
    use crate::kd_tree::query_stack::{QueryStack, QueryStackContext};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct TestStemState {
        stem_idx: usize,
        leaf_idx: usize,
        dim: usize,
        level: i32,
    }

    #[derive(Clone, Debug)]
    struct TestStemStrategy {
        state: TestStemState,
        _stems_ptr: NonNull<u8>,
    }

    unsafe impl Send for TestStemStrategy {}
    unsafe impl Sync for TestStemStrategy {}

    impl StemStrategy for TestStemStrategy {
        type DeferredState = TestStemState;
        type StackContext<A, const K: usize>
            = QueryStackContext<A, Self::DeferredState>
        where
            Self: Sized;
        type Stack<A, const K: usize>
            = QueryStack<A, Self, K>
        where
            Self: Sized;

        fn new(stems_ptr: NonNull<u8>) -> Self {
            Self {
                state: TestStemState {
                    stem_idx: 0,
                    leaf_idx: 0,
                    dim: 0,
                    level: 0,
                },
                _stems_ptr: stems_ptr,
            }
        }

        fn stem_idx(&self) -> usize {
            self.state.stem_idx
        }

        fn deferred_state(&self) -> Self::DeferredState {
            self.state
        }

        fn rehydrate_deferred_state(&mut self, state: Self::DeferredState) {
            self.state = state;
        }

        fn leaf_idx(&self) -> usize {
            self.state.leaf_idx
        }

        fn dim<const K: usize>(&self) -> usize {
            self.state.dim
        }

        fn level(&self) -> i32 {
            self.state.level
        }

        fn traverse<A: Axis<Coord = A>, const K: usize>(&mut self, is_right: bool) {
            self.state.stem_idx = self.state.stem_idx * 2 + 1 + usize::from(is_right);
            self.state.leaf_idx = (self.state.leaf_idx << 1) | usize::from(is_right);
            self.state.dim = (self.state.dim + 1) % 2;
            self.state.level += 1;
        }

        fn branch<A: Axis<Coord = A>, const K: usize>(&mut self) -> Self {
            let mut right = self.clone();
            self.state.stem_idx = self.state.stem_idx * 2 + 1;
            self.state.leaf_idx <<= 1;
            self.state.dim = (self.state.dim + 1) % 2;
            self.state.level += 1;

            right.state.stem_idx = right.state.stem_idx * 2 + 2;
            right.state.leaf_idx = (right.state.leaf_idx << 1) | 1;
            right.state.dim = (right.state.dim + 1) % 2;
            right.state.level += 1;
            right
        }

        fn child_indices<A: Axis<Coord = A>>(&self) -> (usize, usize) {
            (self.state.stem_idx * 2 + 1, self.state.stem_idx * 2 + 2)
        }

        unsafe fn get_leaf_idx_unchecked<A: Axis<Coord = A>, const K: usize>(
            stems: &[A],
            query: &[A; K],
            max_stem_level: i32,
        ) -> usize {
            let mut strat = Self::new_no_ptr();
            while strat.level() <= max_stem_level {
                // SAFETY: The caller guarantees the traversal indices are in bounds.
                let pivot = unsafe { *stems.get_unchecked(strat.stem_idx()) };
                let is_right = unsafe { *query.get_unchecked(strat.dim::<K>()) } >= pivot;
                strat.traverse::<A, K>(is_right);
            }
            strat.leaf_idx()
        }
    }

    #[test]
    fn get_leaf_idx_unchecked_matches_checked_for_test_strategy() {
        let stems = [0.0f32; 8];
        let query = [1.0, -1.0];
        // SAFETY: Two levels of this test strategy fit in the supplied storage.
        let unchecked = unsafe { TestStemStrategy::get_leaf_idx_unchecked(&stems, &query, 1) };
        assert_eq!(unchecked, TestStemStrategy::get_leaf_idx(&stems, &query, 1));
        assert_eq!(unchecked, 2);
    }

    fn check_leaf_routing<S: StemStrategy, A: Axis<Coord = A>, const K: usize>(
        stems: &[A],
        queries: &[[A; K]],
    ) {
        for max_stem_level in -1..=8 {
            for query in queries {
                // SAFETY: The fixtures contain all reachable stems and full block padding.
                let unchecked = unsafe { S::get_leaf_idx_unchecked(stems, query, max_stem_level) };
                assert_eq!(
                    S::get_leaf_idx(stems, query, max_stem_level),
                    unchecked,
                    "{}: K={K}, max_stem_level={max_stem_level}, query={query:?}",
                    std::any::type_name::<S>(),
                );
            }
        }
        assert!(std::panic::catch_unwind(|| S::get_leaf_idx(&[0u8; 4], &[0u8; 4], 2)).is_err());
        assert!(std::panic::catch_unwind(|| S::get_leaf_idx::<u8, 0>(&[], &[], 0)).is_err());
        assert_eq!(S::get_leaf_idx::<u8, 1>(&[], &[0], -1), 0);
    }

    #[test]
    fn get_leaf_idx_checked_matches_unchecked_across_strategies() {
        use crate::stem_strategy::donnelly::core::DonnellyCore;
        use crate::stem_strategy::donnelly::*;
        use crate::stem_strategy::eytzinger::{Eytzinger, EytzingerNoPf};

        macro_rules! check {
            ($($strategy:ty),+ $(,)?) => {$(
                let bh = <$strategy>::BLOCK_SIZE;
                let stems32: Vec<f32> = (0usize..65536).map(|i| {
                    let local = i % (1 << bh);
                    if local == (1 << bh) - 1 {
                        return f32::INFINITY;
                    }
                    let depth = (local + 1).ilog2() as usize;
                    let column = local + 1 - (1 << depth);
                    let rank = (2 * column + 1) << (bh - depth - 1);
                    rank as f32 / (1 << bh) as f32 - 0.5
                }).collect();
                let stems64: Vec<f64> = stems32.iter().map(|&v| v as f64).collect();
                check_leaf_routing::<$strategy, _, 1>(&stems32, &[[-6.0], [0.0], [6.0]]);
                check_leaf_routing::<$strategy, _, 3>(&stems32, &[[-6.0, 0.0, 6.0], [6.0, -6.0, 0.0]]);
                check_leaf_routing::<$strategy, _, 4>(&stems64, &[[-6.0, 0.0, 6.0, 1.0], [6.0, -6.0, 0.0, -1.0]]);
                check_leaf_routing::<$strategy, _, 3>(&stems64, &[[-6.0, 0.0, 6.0], [6.0, -6.0, 0.0]]);
            )+};
        }
        check!(
            Eytzinger,
            EytzingerNoPf,
            DonnellyCore<3>,
            DonnellyCore<4>,
            Donnelly<3>,
            Donnelly<4>,
            Donnelly<5>,
            DonnellyNoPf<3>,
            DonnellyNoPf<4>,
            DonnellyNoPf<5>,
            DonnellyUnrolled<3>,
            DonnellyUnrolled<4>,
            DonnellyUnrolled<5>,
            DonnellyUnrolled<6>,
            DonnellyUnrolled<7>,
            DonnellyUnrolledBlockDim<3>,
            DonnellyUnrolledBlockDim<4>,
            DonnellyUnrolledBlockDim<5>,
            DonnellyUnrolledBlockDim<6>,
            DonnellyUnrolledBlockDim<7>,
            DonnellySimdDescent<3>,
            DonnellySimdDescent<4>,
            DonnellySimdInitialDescent<3>,
            DonnellySimdInitialDescent<4>,
            DonnellySimdFull<3>,
            DonnellySimdFull<4>,
            DonnellyCyclicSimdDescent<3>,
            DonnellyCyclicSimdDescent<4>,
            DonnellyCyclicSimdFull<3>,
            DonnellyCyclicSimdFull<4>,
        );
    }

    #[test]
    fn default_traverse_head_and_split_relative_follow_direction() {
        let mut stems = [0.0f32; 8];
        let stems_ptr = NonNull::new(stems.as_mut_ptr() as *mut u8).unwrap();

        let mut head = TestStemStrategy::new(stems_ptr);
        head.traverse_head::<f32, 2>(true);
        assert_eq!(head.stem_idx(), 2);
        assert_eq!(head.leaf_idx(), 1);
        assert_eq!(head.dim::<2>(), 1);
        assert_eq!(head.level(), 1);

        let left_first = TestStemStrategy::new(stems_ptr).split_relative::<f32, 2>(false);
        assert_eq!(left_first.0.stem_idx(), 1);
        assert_eq!(left_first.1.stem_idx(), 2);
        assert_eq!(left_first.0.leaf_idx(), 0);
        assert_eq!(left_first.1.leaf_idx(), 1);

        let right_first = TestStemStrategy::new(stems_ptr).split_relative::<f32, 2>(true);
        assert_eq!(right_first.0.stem_idx(), 2);
        assert_eq!(right_first.1.stem_idx(), 1);
        assert_eq!(right_first.0.leaf_idx(), 1);
        assert_eq!(right_first.1.leaf_idx(), 0);
    }

    #[test]
    fn default_backtracking_traverse_step_with_bounds_delegates_to_scalar_step() {
        let mut stems = [5.0f32, 0.0, 0.0, 0.0];
        let mut strat = TestStemStrategy::new(NonNull::new(stems.as_mut_ptr() as *mut u8).unwrap());
        let query = [7.0f32, 1.0f32];
        let query_wide = [7.0f32, 1.0f32];
        let mut lower = [f32::NEG_INFINITY; 2];
        let mut upper = [f32::INFINITY; 2];
        let mut off = [0.0f32; 2];
        let mut dim = 0usize;
        let mut stack = QueryStack::<f32, TestStemStrategy, 2>::default();

        let should_continue = unsafe {
            strat.backtracking_traverse_step_with_bounds::<f32, f32, SquaredEuclidean<f32>, 2>(
                &stems,
                &query,
                &query_wide,
                &mut lower,
                &mut upper,
                &mut off,
                &mut dim,
                0.0,
                3,
                100.0,
                &mut stack,
            )
        };

        assert!(should_continue);
        assert_eq!(strat.stem_idx(), 2);
        assert_eq!(strat.leaf_idx(), 1);
        assert_eq!(strat.level(), 1);
        assert_eq!(strat.dim::<2>(), 1);
        assert_eq!(dim, 1);
        assert_eq!(off, [0.0, 0.0]);
        assert_eq!(lower, [f32::NEG_INFINITY, f32::NEG_INFINITY]);
        assert_eq!(upper, [f32::INFINITY, f32::INFINITY]);

        let ctx = stack.pop().expect("far child should be pushed");
        let (stem_state, restore_dim, old_off, rd) = ctx.into_parts_with_restore_dim();
        assert_eq!(stem_state.stem_idx, 1);
        assert_eq!(stem_state.leaf_idx, 0);
        assert_eq!(stem_state.level, 1);
        assert_eq!(stem_state.dim, 1);
        assert_eq!(restore_dim, Some(0));
        assert_eq!(old_off, 2.0);
        assert_eq!(rd, 4.0);
    }

    #[cfg(feature = "test_utils")]
    #[test]
    fn default_backtracking_traverse_step_emits_exact_query_trace_event() {
        let mut stems = [5.0f64, 0.0, 0.0, 0.0];
        let mut strat = TestStemStrategy::new(NonNull::new(stems.as_mut_ptr() as *mut u8).unwrap());
        let query = [7.0f64, 1.0f64];
        let query_wide = [7.0f64, 1.0f64];
        let mut off = [0.0f64; 2];
        let mut dim = 0usize;
        let mut stack = QueryStack::<f64, TestStemStrategy, 2>::default();

        crate::test_utils::exact_query_trace::set_enabled(true);

        let should_continue = unsafe {
            strat.backtracking_traverse_step::<f64, f64, SquaredEuclidean<f64>, 2>(
                &stems,
                &query,
                &query_wide,
                &mut off,
                &mut dim,
                0.0,
                3,
                100.0,
                &mut stack,
            )
        };

        let events = crate::test_utils::exact_query_trace::snapshot();
        crate::test_utils::exact_query_trace::set_enabled(false);

        assert!(should_continue);
        assert_eq!(events.len(), 1);

        match &events[0] {
            crate::test_utils::exact_query_trace::ExactQueryTraceEvent::ScalarStep {
                stem_idx,
                level,
                dim,
                pivot,
                query_elem,
                is_right_child,
                old_off,
                new_off,
                rd,
                rd_far,
                near_stem_idx,
                far_stem_idx,
            } => {
                assert_eq!(*stem_idx, 0);
                assert_eq!(*level, 0);
                assert_eq!(*dim, 0);
                assert_eq!(*pivot, 5.0);
                assert_eq!(*query_elem, 7.0);
                assert!(*is_right_child);
                assert_eq!(*old_off, 0.0);
                assert_eq!(*new_off, 2.0);
                assert_eq!(*rd, 0.0);
                assert_eq!(*rd_far, 4.0);
                assert_eq!(*near_stem_idx, 2);
                assert_eq!(*far_stem_idx, 1);
            }
            other => panic!("expected ScalarStep trace event, got {other:?}"),
        }
    }
}
