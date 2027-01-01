# -*- coding: utf-8 -*-
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pytest

from shm_detect_tool.net.multiscale import (
    MULTISCALE_SIZES,
    build_multiscale_fold_buckets,
    generate_canonical_anchors,
    resize_grid_nearest,
)


def _hole_components(grid):
    """Return 4-connected zero components not touching left/bottom borders."""
    grid = np.asarray(grid)
    h, w = grid.shape
    visited = np.zeros_like(grid, dtype=bool)
    comps = []
    for r in range(h):
        for c in range(w):
            if grid[r, c] != 0 or visited[r, c]:
                continue
            queue = deque([(r, c)])
            visited[r, c] = True
            comp = []
            while queue:
                rr, cc = queue.popleft()
                comp.append((rr, cc))
                for nr, nc in ((rr - 1, cc), (rr + 1, cc),
                               (rr, cc - 1), (rr, cc + 1)):
                    if (0 <= nr < h and 0 <= nc < w
                            and grid[nr, nc] == 0 and not visited[nr, nc]):
                        visited[nr, nc] = True
                        queue.append((nr, nc))
            if not any(cc == 0 or rr == h - 1 for rr, cc in comp):
                comps.append(comp)
    return comps


def test_resize_preserves_nominal_and_hole_when_downsampling():
    grid = np.ones((11, 11), dtype=np.uint8)
    grid[3, 3] = 0  # nearest 11->5 samples rows/cols [0, 2, 5, 8, 10]
    nominal = (5, 5)
    plain, plain_nom = resize_grid_nearest(grid, nominal, 5, 5)
    assert plain.shape == (5, 5)
    assert plain_nom == (2, 2)
    assert plain[plain_nom] == grid[nominal]
    assert plain.min() == 1  # the 1x1 hole is skipped by nearest sampling

    preserved, preserved_nom = resize_grid_nearest(
        grid, nominal, 5, 5, preserve_holes=True)
    assert preserved_nom == (2, 2)
    assert preserved_nom == plain_nom
    assert preserved[preserved_nom] == 1
    assert preserved[1, 1] == 0
    assert preserved.sum() == 24


def test_multiscale_rescaler_zero_label_collision_and_preserves_holes():
    base = np.ones((11, 11), dtype=np.uint8)
    base[5, 2] = 0  # sampled at 5x5 -> cell (2, 1) fail, so not all-pass
    # These two grids differ only at unsampled sources but carry different labels
    # and therefore collide at 5x5.
    grid_a = base.copy()
    grid_a[1, 1] = 0
    grid_b = base.copy()
    grid_b[3, 3] = 0
    y_a = np.array([1, 0, 1, 0, 0, 0], dtype=np.float32)  # Fail-Vol
    y_b = np.array([1, 0, 0, 1, 0, 0], dtype=np.float32)  # Fail-Freq
    # A unique Pass anchor-like real grid for the same call.
    grid_pass = np.ones((11, 11), dtype=np.uint8)
    y_pass = np.array([0, 1, 0, 0, 0, 0], dtype=np.float32)

    buckets = build_multiscale_fold_buckets(
        [grid_a, grid_b, grid_pass],
        [(5, 5), (5, 5), (5, 5)],
        np.stack([y_a, y_b, y_pass]),
        sizes=[(5, 5), (7, 7), (21, 21)],
        rng=np.random.default_rng(0),
    )

    assert set(buckets.keys()) == {(5, 5), (7, 7), (21, 21)}
    # The colliding key is removed entirely from the 5x5 bucket.
    grid_a_5, nom_a_5 = resize_grid_nearest(grid_a, (5, 5), 5, 5)
    key_a = (grid_a_5.tobytes(), nom_a_5)
    for grid, nom, y in buckets[(5, 5)]:
        assert (grid.tobytes(), nom) != key_a
        assert grid[nom] == 1
    for size, entries in buckets.items():
        labels_by_key = defaultdict(set)
        for grid, nom, y in entries:
            assert grid.shape == size
            if y[0] == 1:
                assert not bool(grid.all()), "Fail sample degraded to All-Pass"
            labels_by_key[(grid.tobytes(), nom)].add(tuple(y.tolist()))
        assert all(len(labels) == 1 for labels in labels_by_key.values())

    # A 1x1 hole in a Hole-labelled sample survives downsampling to 5x5 and
    # produces both nearest-upscaled and single-pixel hole variants at 21x21.
    hole_grid_5 = np.ones((11, 11), dtype=np.uint8)
    hole_grid_5[3, 3] = 0
    hole_y = np.array([1, 0, 0, 0, 0, 1], dtype=np.float32)
    hole_buckets_5 = build_multiscale_fold_buckets(
        [hole_grid_5], [(5, 5)], hole_y[None, :],
        sizes=[(5, 5)], rng=np.random.default_rng(1),
    )
    assert any(
        grid.shape == (5, 5) and grid.min() == 0
        for grid, _, _ in hole_buckets_5[(5, 5)]
    )

    hole_grid_21 = np.ones((11, 11), dtype=np.uint8)
    hole_grid_21[4, 4] = 0  # even index -> 3x3 under 11->21 nearest mapping
    hole_buckets = build_multiscale_fold_buckets(
        [hole_grid_21], [(5, 5)], hole_y[None, :],
        sizes=[(21, 21)], rng=np.random.default_rng(1),
    )
    comp_sizes = []
    for grid, nom, _ in hole_buckets[(21, 21)]:
        comps = _hole_components(grid)
        comp_sizes.append(sum(len(c) for c in comps))
    assert len(hole_buckets[(21, 21)]) >= 2
    assert min(comp_sizes) == 1
    assert max(comp_sizes) > 1


def test_multiscale_drops_pure_pass_whose_margins_degrade():
    grid = np.ones((11, 11), dtype=np.uint8)
    grid[5, 0:3] = 0     # left margin on nominal row is 2 cells
    grid[8:11, 5] = 0    # downward margin on nominal col is 2 cells
    y_pass = np.array([0, 1, 0, 0, 0, 0], dtype=np.float32)

    buckets = build_multiscale_fold_buckets(
        [grid], [(5, 5)], y_pass[None, :],
        sizes=[(5, 5), (15, 15)], rng=np.random.default_rng(0),
    )

    assert buckets[(5, 5)] == []
    assert len(buckets[(15, 15)]) == 1


def test_single_axis_narrow_pass_margin_filtered_at_5x5():
    from shm_detect_tool.net.multiscale import _passes_scaling_filters

    orig = np.zeros((7, 7), dtype=np.uint8)
    orig[3, 0:4] = 1  # left margin = 3 from nominal (3, 3)
    orig[4, 3] = 1    # downward margin = 1
    new = np.zeros((5, 5), dtype=np.uint8)
    new[2, 0:3] = 1   # left margin = 2, downward margin collapses to 0
    y_pass = np.array([0, 1, 0, 0, 0, 0], dtype=np.float32)

    assert _passes_scaling_filters(
        orig, (3, 3), new, (2, 2), y_pass) is False


def test_multiscale_buckets_drop_pure_pass_with_collapsed_single_axis_margin():
    grid = np.zeros((11, 11), dtype=np.uint8)
    grid[5, 2:6] = 1  # nominal (5, 5), left margin 3
    grid[6, 5] = 1    # downward margin 1
    y_pass = np.array([0, 1, 0, 0, 0, 0], dtype=np.float32)

    buckets = build_multiscale_fold_buckets(
        [grid], [(5, 5)], y_pass[None, :],
        sizes=[(5, 5)], rng=np.random.default_rng(0),
    )

    assert buckets[(5, 5)] == []


def test_filter_eval_collisions_drops_same_and_conflicting_label_keys():
    from shm_detect_tool.net.train_v2 import _filter_eval_collisions

    size = (3, 3)
    g_same = np.ones((3, 3), dtype=np.uint8)
    g_diff = np.zeros((3, 3), dtype=np.uint8)
    g_new = np.array([[1, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=np.uint8)
    y_pass = np.array([0, 1, 0, 0, 0, 0], dtype=np.float32)
    y_fail = np.array([1, 0, 0, 0, 0, 0], dtype=np.float32)
    y_other = np.array([1, 0, 1, 0, 0, 0], dtype=np.float32)
    train_map = {
        size: {
            (g_same.tobytes(), (1, 1)): {tuple(int(v) for v in y_pass)},
            (g_diff.tobytes(), (1, 1)): {tuple(int(v) for v in y_fail)},
        }
    }
    eval_buckets = {
        size: [
            (g_same.copy(), (1, 1), y_pass.copy()),
            (g_diff.copy(), (1, 1), y_other.copy()),
            (g_new.copy(), (1, 1), y_fail.copy()),
        ]
    }

    filtered, excluded = _filter_eval_collisions(eval_buckets, train_map)

    assert [grid.tobytes() for grid, _, _ in filtered[size]] == [
        g_new.tobytes()
    ]
    assert excluded["3x3"] == 2


def test_canonical_anchors_three_unambiguous_types():
    sizes = [(5, 5), (7, 7)]
    anchors = generate_canonical_anchors(
        sizes, per_type=4, rng=np.random.default_rng(42))

    assert set(anchors.keys()) == set(sizes)
    for size in sizes:
        entries = anchors[size]
        assert len(entries) == 12
        labels = [tuple(y.tolist()) for _, _, y in entries]
        assert labels.count((0.0, 1.0, 0.0, 0.0, 0.0, 0.0)) == 4
        assert labels.count((1.0, 0.0, 0.0, 0.0, 0.0, 0.0)) == 4
        assert labels.count((1.0, 0.0, 0.0, 0.0, 0.0, 1.0)) == 4

        nom_positions = set()
        for grid, nom, y in entries:
            assert grid.shape == size
            nom_positions.add(nom)
            assert 0 < nom[0] < size[0] - 1
            assert 0 < nom[1] < size[1] - 1
            if tuple(y.tolist()) == (0.0, 1.0, 0.0, 0.0, 0.0, 0.0):
                assert grid.all()
                assert grid[nom] == 1
            elif tuple(y.tolist()) == (1.0, 0.0, 0.0, 0.0, 0.0, 0.0):
                assert not grid.any()
                assert grid[nom] == 0
            else:
                comps = _hole_components(grid)
                assert 1 <= len(comps) <= 2
                assert all(len(c) == 1 for c in comps)
                hole_cells = {cell for comp in comps for cell in comp}
                assert 1 <= len(hole_cells) <= 2
                assert nom not in hole_cells
                assert all(
                    r > 0 and c > 0 and r < size[0] - 1 and c < size[1] - 1
                    for r, c in hole_cells
                )
                assert grid[nom] == 1
                for r, c in hole_cells:
                    assert grid[r, c] == 0
                assert grid.sum() == size[0] * size[1] - len(hole_cells)
        # At least one centered and one safe-offset nominal for per_type=4.
        assert (size[0] // 2, size[1] // 2) in nom_positions
        assert len(nom_positions) > 1


def test_multiscale_sizes_constant_matches_plan():
    assert MULTISCALE_SIZES == [
        (5, 5), (7, 7), (9, 9), (15, 15), (21, 21),
        (11, 15), (15, 11), (11, 21),
    ]


def _write_shmoo_csv(path, samples):
    """samples: list of (label, 11x11 grid of symbols)."""
    with open(path, "w", encoding="utf-8") as f:
        for label, grid in samples:
            f.write(label + "," * 10 + "\n")
            for row in grid:
                f.write(",".join(row) + "\n")


def _unique_random_grids(n, seed=0):
    rng = np.random.default_rng(seed)
    grids = []
    for _ in range(n):
        grid = [["P" if value else "." for value in rng.integers(0, 2, size=11)]
                for _ in range(11)]
        grids.append(grid)
    return grids


def test_load_real_shmoo_raw_dedup_markers_noise_and_stats(tmp_path):
    from shm_detect_tool.net.train_v2 import load_real_shmoo_raw

    grid_pass = [["P"] * 11 for _ in range(11)]
    grid_pass[5][5] = "*"
    grid_fail_marker = [["P"] * 11 for _ in range(11)]
    grid_fail_marker[5][4] = "#"
    noise = _unique_random_grids(1, seed=7)[0]
    path = tmp_path / "data.csv"
    _write_shmoo_csv(path, [
        ("Pass", grid_pass),
        ("Pass", grid_pass),          # duplicate binary grid
        ("Fail-Hole", grid_fail_marker),
        ("Fail-Hole", noise),         # markerless random noise
    ])

    grids, noms, Y, stats = load_real_shmoo_raw(str(path))
    assert len(grids) == 3
    assert noms == [(5, 5), (5, 4), (5, 5)]
    assert grids[0].dtype == np.uint8
    assert grids[0].shape == (11, 11)
    assert grids[0][5, 5] == 1
    assert grids[1][5, 4] == 0  # '#' marker is a fail nominal cell
    assert Y.shape == (3, 6)
    assert Y[0].tolist() == [0, 1, 0, 0, 0, 0]
    assert Y[1].tolist() == [1, 0, 0, 0, 0, 1]
    assert stats["raw_count"] == 4
    assert stats["deduplicated_count"] == 3
    assert stats["duplicate_count"] == 1
    assert stats["markerless_count"] == 1
    assert stats["random_noise_count"] == 0
    assert stats["kept_count"] == 3
    assert stats["label_counts"] == {"Pass": 1, "Fail-Hole": 2}

    grids_f, noms_f, Y_f, stats_f = load_real_shmoo_raw(
        str(path), filter_random_noise=True)
    assert len(grids_f) == 2
    assert stats_f["random_noise_count"] == 1
    assert stats_f["kept_count"] == 2
    assert stats_f["markerless_count"] == 1

    grids_all, _, _, stats_all = load_real_shmoo_raw(
        str(path), deduplicate=False, filter_random_noise=False)
    assert len(grids_all) == 4
    assert stats_all["duplicate_count"] == 0
    assert stats_all["deduplicated_count"] == 4


def test_stratified_kfold_indices_disjoint_deterministic_and_complete():
    from shm_detect_tool.net.train_v2 import stratified_kfold_indices

    groups = [
        ([0, 1, 0, 0, 0, 0], 10),
        ([1, 0, 0, 0, 0, 0], 8),
        ([1, 0, 0, 0, 0, 1], 3),
        ([1, 0, 1, 0, 0, 0], 1),
    ]
    Y = np.array(
        [row for row, count in groups for _ in range(count)],
        dtype=np.float32,
    )
    folds = stratified_kfold_indices(Y, n_splits=5, seed=42)
    folds_again = stratified_kfold_indices(Y, n_splits=5, seed=42)

    assert len(folds) == 5
    all_val = []
    for (train_idx, val_idx), (train2, val2) in zip(folds, folds_again):
        np.testing.assert_array_equal(train_idx, train2)
        np.testing.assert_array_equal(val_idx, val2)
        assert len(val_idx) > 0
        assert len(train_idx) > 0
        assert not set(train_idx.tolist()) & set(val_idx.tolist())
        assert sorted(train_idx.tolist() + val_idx.tolist()) == list(range(len(Y)))
        all_val.extend(val_idx.tolist())
    assert sorted(all_val) == list(range(len(Y)))
    # The singleton label's only sample must not leak into multiple val folds.
    singleton_idx = len(Y) - 1
    assert sum(singleton_idx in set(v.tolist()) for _, v in folds) == 1
    assert sum(singleton_idx in set(t.tolist()) for t, _ in folds) == 4


def test_train_v2_model_small_dataset_smoke(tmp_path):
    import torch
    from shm_detect_tool.net.features import ARCH_V2
    from shm_detect_tool.net.shmoo_strip_net import ShmooStripNet, load_model_auto
    from shm_detect_tool.net.train_v2 import train_v2_model

    grids = _unique_random_grids(16, seed=3)
    labels = ["Pass" if i % 2 == 0 else "Fail-Hole" for i in range(16)]
    dataset_path = tmp_path / "small.csv"
    output_path = tmp_path / "small_v2.pth"
    _write_shmoo_csv(dataset_path, list(zip(labels, grids)))

    net, metrics = train_v2_model(
        str(dataset_path),
        str(output_path),
        epochs=2,
        batch_size=8,
        val_ratio=0.25,
        anchor_per_type=1,
        logger=lambda *a, **k: None,
    )

    assert isinstance(net, ShmooStripNet)
    assert output_path.exists()
    for key in ("val_exact", "val_pf", "val_multiscale_exact",
                "val_multiscale_pf", "best_epoch"):
        assert key in metrics
    payload = torch.load(output_path, map_location="cpu", weights_only=True)
    assert payload["arch"] == ARCH_V2
    assert payload["in_channels"] == 4
    loaded, arch = load_model_auto(str(output_path), torch.device("cpu"))
    assert arch == ARCH_V2
    assert isinstance(loaded, ShmooStripNet)


def test_train_v2_small_dataset_smoke(tmp_path):
    import time
    import torch
    from shm_detect_tool import backend
    from shm_detect_tool.net.features import ARCH_V2
    from shm_detect_tool.net.shmoo_strip_net import ShmooStripNet, load_model_auto

    grids = _unique_random_grids(16, seed=5)
    labels = ["Pass" if i % 2 == 0 else "Fail-Hole" for i in range(16)]
    dataset_path = tmp_path / "small.csv"
    output_path = tmp_path / "small_backend_v2.pth"
    _write_shmoo_csv(dataset_path, list(zip(labels, grids)))

    started = time.perf_counter()
    net, val_loader = backend.train_model(
        dataset_path=str(dataset_path),
        output_path=str(output_path),
        epochs=2,
        batch_size=8,
        arch="v2",
        anchor_per_type=2,
        logger=lambda *a, **k: None,
    )
    elapsed = time.perf_counter() - started

    assert elapsed < 2.5
    assert isinstance(net, ShmooStripNet)
    assert hasattr(val_loader, "__iter__")
    X_val, y_val = next(iter(val_loader))
    assert X_val.ndim == 4
    assert X_val.shape[1] == 4
    assert X_val.shape[2:] == (11, 11)
    assert y_val.shape[1] == 6
    payload = torch.load(output_path, map_location="cpu", weights_only=True)
    assert payload["arch"] == ARCH_V2
    loaded, arch = load_model_auto(str(output_path), torch.device("cpu"))
    assert arch == ARCH_V2
    assert isinstance(loaded, ShmooStripNet)


def test_bundled_v2_checkpoint_cross_size_ate_sanity():
    import torch
    from shm_detect_tool import backend
    from shm_detect_tool.net.features import ARCH_V2
    from shm_detect_tool.models import ShmooPlot

    ckpt = Path(__file__).resolve().parents[1] / "shm_detect_tool" / "state_dict_v2.pth"
    assert ckpt.exists(), "bundled V2 checkpoint is missing"
    net, arch = backend._load_model(str(ckpt), torch.device("cpu"))
    assert arch == ARCH_V2

    specs = [
        ("5x5 All-Pass", 5, 5, "pass"),
        ("21x21 All-Pass", 21, 21, "pass"),
        ("5x5 1-Hole", 5, 5, "hole"),
        ("11x11 1-Hole", 11, 11, "hole"),
        ("21x21 1-Hole", 21, 21, "hole"),
        ("11x11 All-Fail", 11, 11, "fail"),
    ]
    plots = []
    expected = []
    for name, height, width, kind in specs:
        nom = (height // 2, width // 2)
        if kind == "pass":
            grid = np.ones((height, width), dtype=int)
            y = [0, 1, 0, 0, 0, 0]
        elif kind == "fail":
            grid = np.zeros((height, width), dtype=int)
            y = [1, 0, 0, 0, 0, 0]
        else:
            grid = np.ones((height, width), dtype=int)
            grid[height // 2 - 1, width // 2 - 1] = 0
            y = [1, 0, 0, 0, 0, 1]
        plots.append(ShmooPlot(
            instance=name, site="0", binary_grid=grid.tolist(),
            nominal_pos=nom,
        ))
        expected.append(y)

    results = backend.run_batched_inference(
        plots, {"x_pass_dir": "high", "y_pass_dir": "high"}, net)
    assert len(results) == 6
    for res, y in zip(results, expected):
        assert res.cnn_preds == y
