#![forbid(unsafe_code)]

#[cfg(test)]
mod safety_tests {
    use kiddo::leaf_strategies::{FlatVec, VecOfArenas, VecOfArrays};
    use kiddo::stem_strategies::EytzingerNoPf;
    use kiddo::traits::{ConstructibleLeafStrategy, LeafStrategy, MutableLeafStrategy};
    use std::panic::{catch_unwind, AssertUnwindSafe};
    type SS = EytzingerNoPf;
    fn panics(f: impl FnOnce()) {
        assert!(catch_unwind(AssertUnwindSafe(f)).is_err());
    }

    fn check_projection_index<L: LeafStrategy<f64, u32, SS, 3, 4>>(leaves: &L, index: usize) {
        use kiddo::traits::leaf_strategy::LeafProjection;
        panics(|| match L::LEAF_PROJECTION {
            LeafProjection::LeafView => {
                leaves.leaf_view(index);
            }
            LeafProjection::LeafArena => {
                leaves.leaf_arena(index);
            }
        });
    }

    #[test]
    #[should_panic]
    fn issue_664_constructor_and_accessor_can_use_different_stem_strategies() {
        use kiddo::stem_strategies::donnelly::DonnellySimdInitialDescent;
        use kiddo::stem_strategies::Donnelly;
        type Leaves = FlatVec<u8, i8, 4, 4>;
        let leaves =
            <Leaves as ConstructibleLeafStrategy<u8, i8, Donnelly<2>, 4, 4>>::new_with_capacity(0);
        <Leaves as LeafStrategy<u8, i8, DonnellySimdInitialDescent<4>, 4, 4>>::leaf_len(&leaves, 0);
    }

    fn check_indices<L: ConstructibleLeafStrategy<f64, u32, SS, 3, 4>>() {
        let mut leaves = L::new_with_capacity(0);
        assert_eq!(leaves.leaf_count(), 0);
        for i in [0, usize::MAX] {
            check_projection_index(&leaves, i);
            panics(|| {
                leaves.leaf_len(i);
            });
            panics(|| {
                leaves.leaf_point_item(i, 0);
            });
            panics(|| {
                leaves.replace_item_in_leaf(i, &[0.0; 3], 0, 1);
            });
        }
        leaves.append_leaf(&[&[1.0], &[2.0], &[3.0]], &[7]);
        assert_eq!(leaves.leaf_point_item(0, 0), ([1.0, 2.0, 3.0], 7));
        for i in [1, usize::MAX] {
            check_projection_index(&leaves, i);
            panics(|| {
                leaves.leaf_len(i);
            });
            panics(|| {
                leaves.leaf_point_item(i, 0);
            });
            panics(|| {
                leaves.leaf_point_item(0, i);
            });
            panics(|| {
                leaves.replace_item_in_leaf(i, &[0.0; 3], 0, 1);
            });
        }
    }
    #[test]
    fn flat_vec_indices() {
        check_indices::<FlatVec<f64, u32, 3, 4>>();
    }
    #[test]
    fn arena_indices() {
        check_indices::<VecOfArenas<f64, u32, 3, 4>>();
    }
    #[test]
    fn arrays_indices() {
        check_indices::<VecOfArrays<f64, u32, 3, 4>>();
    }

    #[test]
    fn mutable_indices_and_preconditions() {
        fn check<L: MutableLeafStrategy<f64, u32, SS, 3, 4>>() {
            let mut leaves = L::new_with_capacity(0);
            for populated in [false, true] {
                if populated {
                    leaves.append_leaf(&[&[0.0; 4]; 3], &[0; 4]);
                }
                for index in [leaves.leaf_count(), usize::MAX] {
                    panics(|| leaves.add_to_leaf(index, &[0.0; 3], 0));
                    panics(|| leaves.remove_from_leaf(index, &[0.0; 3], 0));
                    panics(|| {
                        leaves.is_leaf_full(index);
                    });
                    panics(|| {
                        let _ = leaves.split_leaf(index, 0);
                    });
                }
            }
            panics(|| leaves.add_to_leaf(0, &[0.0; 3], 0));
            for dim in [3, usize::MAX] {
                panics(|| {
                    let _ = leaves.split_leaf(0, dim);
                });
            }
            leaves.append_leaf(&[&[1.0]; 3], &[7]);
            panics(|| {
                let _ = leaves.split_leaf(1, 0);
            });
            assert_eq!(leaves.leaf_len(1), 1);
            assert_eq!(leaves.leaf_point_item(1, 0), ([1.0; 3], 7));
        }
        check::<VecOfArrays<f64, u32, 3, 4>>();
    }

    #[test]
    fn empty_leaf_has_no_valid_position() {
        fn check<L: ConstructibleLeafStrategy<f64, u32, SS, 3, 4>>() {
            let mut leaves = L::new_with_capacity(0);
            leaves.append_leaf(&[&[]; 3], &[]);
            assert_eq!(leaves.leaf_len(0), 0);
            panics(|| {
                leaves.leaf_point_item(0, 0);
            });
            panics(|| {
                leaves.leaf_point_item(0, usize::MAX);
            });
        }
        check::<FlatVec<f64, u32, 3, 4>>();
        check::<VecOfArenas<f64, u32, 3, 4>>();
        check::<VecOfArrays<f64, u32, 3, 4>>();
    }

    #[cfg(feature = "rkyv_08")]
    #[test]
    fn archived_indices() {
        macro_rules! check {
            ($leaf:ty,$arch:ty,$view:ident) => {{
                let mut leaves =
                    <$leaf as ConstructibleLeafStrategy<f64, u32, SS, 3, 4>>::new_with_capacity(0);
                <$leaf as ConstructibleLeafStrategy<f64, u32, SS, 3, 4>>::append_leaf(
                    &mut leaves,
                    &[&[1.0], &[2.0], &[3.0]],
                    &[7],
                );
                let bytes = rkyv_08::api::high::to_bytes_in::<_, rkyv_08::rancor::Error>(
                    &leaves,
                    rkyv_08::util::AlignedVec::<128>::new(),
                )
                .unwrap();
                let a = rkyv_08::access::<$arch, rkyv_08::rancor::Error>(&bytes).unwrap();
                assert_eq!(
                    <$arch as LeafStrategy<f64, u32, SS, 3, 4>>::leaf_point_item(a, 0, 0),
                    ([1.0, 2.0, 3.0], 7)
                );
                for i in [1, usize::MAX] {
                    panics(|| {
                        <$arch as LeafStrategy<f64, u32, SS, 3, 4>>::leaf_len(a, i);
                    });
                    panics(|| {
                        <$arch as LeafStrategy<f64, u32, SS, 3, 4>>::$view(a, i);
                    });
                    panics(|| {
                        <$arch as LeafStrategy<f64, u32, SS, 3, 4>>::leaf_point_item(a, 0, i);
                    });
                }
            }};
        }
        check!(FlatVec<f64,u32,3,4>,kiddo::leaf_strategies::flat_vec::ArchivedFlatVec<f64,u32,3,4>,leaf_view);
        check!(VecOfArrays<f64,u32,3,4>,kiddo::leaf_strategies::vec_of_arrays::ArchivedVecOfArrays<f64,u32,3,4>,leaf_view);
        check!(VecOfArenas<f64,u32,3,4>,kiddo::leaf_strategies::vec_of_arenas::ArchivedVecOfArenas<f64,u32,3,4>,leaf_arena);
    }

    #[test]
    fn failed_append_preserves_storage() {
        fn check<L: ConstructibleLeafStrategy<f64, u32, SS, 3, 4>>() {
            let mut leaves = L::new_with_capacity(0);
            for points in [
                [&[1.0][..], &[][..], &[3.0][..]],
                [&[1.0, 2.0][..], &[2.0][..], &[3.0][..]],
            ] {
                panics(|| leaves.append_leaf(&points, &[7]));
                assert_eq!(leaves.leaf_count(), 0);
            }
            leaves.append_leaf(&[&[1.0], &[2.0], &[3.0]], &[7]);
            assert_eq!(leaves.leaf_point_item(0, 0), ([1.0, 2.0, 3.0], 7));
        }
        check::<FlatVec<f64, u32, 3, 4>>();
        check::<VecOfArenas<f64, u32, 3, 4>>();
        check::<VecOfArrays<f64, u32, 3, 4>>();
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn flat_vec_rejects_extent_truncation_before_mutation() {
        type Leaves = FlatVec<f64, (), 0, 4>;
        let mut leaves =
            <Leaves as ConstructibleLeafStrategy<f64, (), SS, 0, 4>>::new_with_capacity(0);
        let items = vec![(); u32::MAX as usize + 1];
        panics(|| {
            <Leaves as ConstructibleLeafStrategy<f64, (), SS, 0, 4>>::append_leaf(
                &mut leaves,
                &[],
                &items,
            )
        });
        assert_eq!(
            <Leaves as LeafStrategy<f64, (), SS, 0, 4>>::leaf_count(&leaves),
            0
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn checked_access_rejects_invalid_serialized_extents() {
        type F = FlatVec<f64, u32, 3, 4>;
        type A = VecOfArenas<f64, u32, 3, 4>;
        let mut flat = <F as ConstructibleLeafStrategy<f64, u32, SS, 3, 4>>::new_with_capacity(0);
        let mut arena = <A as ConstructibleLeafStrategy<f64, u32, SS, 3, 4>>::new_with_capacity(0);
        <F as ConstructibleLeafStrategy<f64, u32, SS, 3, 4>>::append_leaf(
            &mut flat,
            &[&[1.0], &[2.0], &[3.0]],
            &[7],
        );
        <A as ConstructibleLeafStrategy<f64, u32, SS, 3, 4>>::append_leaf(
            &mut arena,
            &[&[1.0], &[2.0], &[3.0]],
            &[7],
        );
        for extent in [[0u32, 2], [2, 1]] {
            let mut value = serde_json::to_value(&flat).unwrap();
            value["leaf_extents"] = serde_json::json!([extent]);
            let mut leaves: F = serde_json::from_value(value).unwrap();
            panics(|| {
                <F as LeafStrategy<f64, u32, SS, 3, 4>>::leaf_view(&leaves, 0);
            });
            panics(|| {
                <F as LeafStrategy<f64, u32, SS, 3, 4>>::replace_item_in_leaf(
                    &mut leaves,
                    0,
                    &[1.0, 2.0, 3.0],
                    7,
                    8,
                );
            });
        }
        for extent in [[0usize, 2], [usize::MAX, 1], [0, usize::MAX]] {
            let mut value = serde_json::to_value(&arena).unwrap();
            value["leaf_extents"] = serde_json::json!([extent]);
            let mut leaves: A = serde_json::from_value(value).unwrap();
            panics(|| {
                <A as LeafStrategy<f64, u32, SS, 3, 4>>::leaf_arena(&leaves, 0);
            });
            panics(|| {
                <A as LeafStrategy<f64, u32, SS, 3, 4>>::leaf_point_item(&leaves, 0, 0);
            });
            panics(|| {
                <A as LeafStrategy<f64, u32, SS, 3, 4>>::replace_item_in_leaf(
                    &mut leaves,
                    0,
                    &[1.0, 2.0, 3.0],
                    7,
                    8,
                );
            });
            #[cfg(feature = "rkyv_08")]
            {
                type Archived =
                    kiddo::leaf_strategies::vec_of_arenas::ArchivedVecOfArenas<f64, u32, 3, 4>;
                let bytes = rkyv_08::api::high::to_bytes_in::<_, rkyv_08::rancor::Error>(
                    &leaves,
                    rkyv_08::util::AlignedVec::<128>::new(),
                )
                .unwrap();
                let archived = rkyv_08::access::<Archived, rkyv_08::rancor::Error>(&bytes).unwrap();
                panics(|| {
                    archived.leaf_arena(0);
                });
                panics(|| {
                    <Archived as LeafStrategy<f64, u32, SS, 3, 4>>::leaf_point_item(archived, 0, 0);
                });
            }
        }
    }
}
