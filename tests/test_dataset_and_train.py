# -*- coding: utf-8 -*-
import numpy as np
import torch

from shm_detect_tool import backend
from shm_detect_tool.Source import src_pytorch_public as src


def _write_training_csv(path, labels, grids):
    with open(path, "w", encoding="utf-8") as f:
        for label, grid in zip(labels, grids):
            f.write(label + "," * 10 + "\n")
            for row in grid:
                f.write(",".join(row) + "\n")


def _unique_grids(n, seed=0):
    rng = np.random.default_rng(seed)
    grids = []
    for _ in range(n):
        grid = [["P" if value else "." for value in rng.integers(0, 2, size=11)]
                for _ in range(11)]
        grids.append(grid)
    return grids


def test_csv_dataset_deduplication(tmp_path):
    csv_path = tmp_path / "train.csv"
    grids = _unique_grids(3, seed=1)
    labels = ["Pass", "Fail", "Pass-Marginal", "Pass", "Fail", "Pass"]
    sample_grids = [
        grids[0], grids[1], grids[2], grids[0], grids[1], grids[0],
    ]
    _write_training_csv(csv_path, labels, sample_grids)

    ds = src.CsvDataset(str(csv_path), deduplicate=True)
    assert len(ds) == 3
    assert ds.data_count == 3
    assert ds.duplicate_count == 3

    ds_all = src.CsvDataset(str(csv_path), deduplicate=False)
    assert len(ds_all) == 6
    assert ds_all.data_count == 6
    assert ds_all.duplicate_count == 0


def test_stratified_split_deterministic_and_no_leakage(tmp_path):
    csv_path = tmp_path / "train.csv"
    grids = _unique_grids(24, seed=2)
    labels = [
        "Pass" if i % 3 == 0 else ("Fail" if i % 3 == 1 else "Fail-Hole")
        for i in range(24)
    ]
    # One singleton label combination must stay in the training set.
    labels[0] = "Fail-Vol-Freq-Hole"
    _write_training_csv(csv_path, labels, grids)

    train_iter1, val_iter1 = src.load_custom_shm_data(
        4, root=str(csv_path), seed=42)
    train_iter2, val_iter2 = src.load_custom_shm_data(
        4, root=str(csv_path), seed=42)

    train_idx1 = list(train_iter1.dataset.indices)
    val_idx1 = list(val_iter1.dataset.indices)
    assert train_idx1 == list(train_iter2.dataset.indices)
    assert val_idx1 == list(val_iter2.dataset.indices)
    assert len(val_idx1) > 0
    assert not set(train_idx1) & set(val_idx1)
    assert sorted(train_idx1 + val_idx1) == list(range(24))
    assert 0 in train_idx1

    base_dataset = train_iter1.dataset.dataset
    train_grids = {
        base_dataset.X_train[i].numpy().tobytes() for i in train_idx1
    }
    val_grids = {
        base_dataset.X_train[i].numpy().tobytes() for i in val_idx1
    }
    assert not (train_grids & val_grids)


def test_small_dataset_batch_size_no_crash(tmp_path):
    csv_path = tmp_path / "small.csv"
    grids = _unique_grids(16, seed=3)
    labels = ["Pass" if i % 2 == 0 else "Fail" for i in range(16)]
    _write_training_csv(csv_path, labels, grids)
    output_path = tmp_path / "small.pth"

    backend.train_model(
        dataset_path=str(csv_path),
        output_path=str(output_path),
        epochs=2,
        batch_size=100,
        plot=False,
        logger=lambda *args, **kwargs: None,
    )

    state_dict = torch.load(
        output_path, map_location="cpu", weights_only=True)
    assert isinstance(state_dict, dict)
    assert all(v.device.type == "cpu" for v in state_dict.values())


def test_evaluate_accuracy_uses_model_device():
    # Model and inputs both stay on CPU even when the module default device
    # is MPS/CUDA, so evaluation must not hit a device mismatch error.
    net = src.AlexNet()
    X = torch.randn(4, 1, 11, 11)
    y = torch.zeros(4, 6)
    y[:, 0] = 1.0
    val_iter = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X, y), batch_size=2, shuffle=False)

    acc, acc_pf = src.evaluate_accuracy(val_iter, net)

    assert isinstance(acc, float)
    assert isinstance(acc_pf, float)
