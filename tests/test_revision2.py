"""Second-round revision scripts (BSPC-D-26-16296, Reviewer 6)."""
import numpy as np
import pytest

import scripts.anatomy_baseline as ab
import scripts.linear_probe as lp
import scripts.revision2_analysis as r2


# --- point 1: volume-level paired bootstrap ------------------------------------

def _recs(vals):
    return [{"volume": v, "slice": s, "class": 0, "iou": x, "dice": x}
            for (v, s), x in vals.items()]


def test_identical_methods_have_zero_difference_and_degenerate_ci():
    vals = {("s1", 0): 0.5, ("s1", 1): 0.7, ("s2", 0): 0.2, ("s3", 0): 0.9}
    out = r2.volume_paired_bootstrap(_recs(vals), _recs(vals), n_boot=200)
    assert out["diff"] == 0.0 and out["ci_diff"] == [0.0, 0.0]
    assert out["n_volumes"] == 3 and out["n_items"] == 4


def test_constant_shift_gives_that_shift_in_every_draw():
    a = {("s1", 0): 0.6, ("s2", 0): 0.4, ("s3", 0): 0.8}
    b = {k: v - 0.1 for k, v in a.items()}
    out = r2.volume_paired_bootstrap(_recs(a), _recs(b), n_boot=200)
    assert out["diff"] == pytest.approx(0.1)
    assert out["ci_diff"] == pytest.approx([0.1, 0.1])
    assert out["frac_draws_a_better"] == 1.0


def test_pooled_mean_weights_items_not_volumes():
    """The headline mIoU pools all items, so a 3-item volume outweighs a 1-item one."""
    a = {("s1", 0): 1.0, ("s1", 1): 1.0, ("s1", 2): 1.0, ("s2", 0): 0.0}
    out = r2.volume_paired_bootstrap(_recs(a), _recs(a), n_boot=10)
    assert out["mean_a"] == pytest.approx(0.75)


def test_mismatched_item_sets_are_refused():
    with pytest.raises(ValueError):
        r2.volume_paired_bootstrap(_recs({("s1", 0): 0.5}), _recs({("s2", 0): 0.5}))


# --- point 4: absent-slice sampling and rates ----------------------------------

def test_absent_slices_never_include_organ_slices():
    cov = np.array([0, 0, 5, 9, 4, 0, 0, 0])
    stratum, zs = lp.sample_absent_slices(cov, 3, np.random.default_rng(0))
    assert stratum == "slice_absent" and len(zs) == 3
    assert all(cov[z] == 0 for z in zs) and zs == sorted(zs)


def test_organ_missing_from_whole_scan_is_scan_absent():
    stratum, zs = lp.sample_absent_slices(np.zeros(10, int), 5, np.random.default_rng(0))
    assert stratum == "scan_absent" and len(zs) == 5


def test_sampling_is_deterministic_and_capped_by_the_pool():
    cov = np.array([1, 1, 0, 1])
    s1 = lp.sample_absent_slices(cov, 5, np.random.default_rng([1, 2, 3]))
    s2 = lp.sample_absent_slices(cov, 5, np.random.default_rng([1, 2, 3]))
    assert s1 == s2 == ("slice_absent", [2])
    assert lp.sample_absent_slices(np.ones(4), 5, np.random.default_rng(0))[1] == []


def test_slices_to_organ():
    cov = np.array([0, 0, 0, 3, 3, 0])
    assert lp.slices_to_organ(0, cov) == 3 and lp.slices_to_organ(5, cov) == 1
    assert lp.slices_to_organ(2, np.zeros(4)) is None


def test_as_eval_map_matches_the_float16_storage_of_collect():
    m = np.array([0.1234567, -0.0532], dtype=np.float32)
    assert np.array_equal(lp._as_eval_map(m), m.astype(np.float16).astype(np.float32))


def test_absent_rates_split_near_far_and_count_scans_once():
    recs = [
        {"class": 0, "volume": "s1", "stratum": "slice_absent", "positive": True,
         "area_frac": 0.02, "mm_to_organ": 5.0},
        {"class": 0, "volume": "s1", "stratum": "slice_absent", "positive": False,
         "area_frac": 0.0, "mm_to_organ": 80.0},
        {"class": 0, "volume": "s2", "stratum": "scan_absent", "positive": True,
         "area_frac": 0.04, "mm_to_organ": None},
        {"class": 0, "volume": "s2", "stratum": "scan_absent", "positive": True,
         "area_frac": 0.06, "mm_to_organ": None},
        {"class": 0, "volume": "s3", "stratum": "scan_absent", "positive": False,
         "area_frac": 0.0, "mm_to_organ": None},
    ]
    v = r2.absent_rates(recs)[0]
    assert v["slice_fp"] == 0.5 and v["near_fp"] == 1.0 and v["far_fp"] == 0.0
    assert v["scan_n"] == 2 and v["scan_fp"] == 0.5
    assert v["median_area_frac_if_positive"] == pytest.approx(0.04)


def test_downstream_class_table():
    per = {
        "a:L2": {"expected": ["kidney-left"], "ranking": ["bladder", "kidney-left"],
                 "distances_mm": {"bladder": 10.0, "kidney-left": 20.0}},
        "b:L5": {"expected": ["bladder"], "ranking": ["bladder"],
                 "distances_mm": {"bladder": 5.0}},
        "c:T2": {"expected": ["lung-left"], "ranking": [], "distances_mm": {}},
    }
    t = r2.downstream_class_table(per)["by_class"]
    assert t["bladder"] == {"returned": 2, "top1": 2, "top1_correct": 1,
                            "top1_unexpected_near": 1}
    assert t["kidney-left"]["returned"] == 1 and t["kidney-left"]["top1"] == 0


# --- point 2: anatomy-only comparator -----------------------------------------

def test_min_distance_uses_physical_spacing():
    a = np.zeros((10, 10, 10), bool)
    b = np.zeros((10, 10, 10), bool)
    a[2:4, 2:4, 1:3] = True
    b[2:4, 2:4, 6:8] = True                 # 3 empty slices between -> 4 voxel steps in z
    d = ab.min_distance_mm(ab.surface_points_mm(a, (1, 1, 2.5)),
                           ab.surface_points_mm(b, (1, 1, 2.5)))
    assert d == pytest.approx(4 * 2.5)


def test_surface_only_distance_equals_full_voxel_distance():
    rng = np.random.default_rng(0)
    a = np.zeros((12, 12, 12), bool)
    b = np.zeros((12, 12, 12), bool)
    a[1:6, 1:6, 1:6] = True
    b[7:11, 3:10, 6:11] = True
    zooms = (0.8, 1.1, 2.0)
    full = ab.min_distance_mm(np.argwhere(a) * np.array(zooms), np.argwhere(b) * np.array(zooms))
    surf = ab.min_distance_mm(ab.surface_points_mm(a, zooms), ab.surface_points_mm(b, zooms))
    assert surf == pytest.approx(full)


def test_truncated_vertebra_is_not_usable():
    m = np.zeros((4, 4, 6), bool)
    m[1:3, 1:3, 2:4] = True
    assert ab.vertebra_usable(m)
    m[1:3, 1:3, 0] = True
    assert not ab.vertebra_usable(m)
    assert not ab.vertebra_usable(np.zeros((4, 4, 6), bool))


def test_fixed_ranking_orders_by_median_and_demotes_rare_pairs():
    organs = ["a", "b", "c", "d"]
    dist = {"T5": {"a": [30.0] * 12, "b": [10.0] * 12, "c": [1.0] * 3}}
    r = ab.fixed_rankings(dist, organs, min_n=10)["T5"]
    assert r == ["b", "a", "c", "d"]        # c is near but seen in 3 volumes; d never


def test_score_lesions_primary_and_restricted():
    rankings = {"L2": ["bladder", "kidney-left", "pancreas", "liver"]}
    per = {"x:L2": {"case": "x", "level": "L2", "rank": 2,
                    "expected": ["kidney-left", "pancreas"],
                    "ranking": ["liver", "kidney-left"]}}
    row = ab.score_lesions(per, rankings)["x:L2"]
    assert row == {"case": "x", "level": "L2", "model": 2,
                   "anatomy": 2, "anatomy_restricted": 1}


def test_paired_difference_is_model_minus_comparator():
    rows = {"1": {"case": "p", "model": 3, "anatomy": 1},
            "2": {"case": "p", "model": 1, "anatomy": 1},
            "3": {"case": "q", "model": None, "anatomy": 1}}
    out = ab.paired(rows, "anatomy")
    assert out["n_pairs"] == 2 and out["mean_diff"] == pytest.approx(1.0)


def test_summarize_counts_unranked_as_misses_in_top_k():
    rows = {"1": {"case": "p", "model": 1}, "2": {"case": "q", "model": None}}
    s = ab.summarize(rows, "model")
    assert s["n_ranked"] == 1 and s["top1"] == 0.5 and s["mean_rank"] == 1.0
