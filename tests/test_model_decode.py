# -*- coding: utf-8 -*-
from pathlib import Path

import torch

from shm_detect_tool.Source import src_pytorch_public as src

REPO_ROOT = Path(__file__).resolve().parents[1]
STATE_DICT_PATH = REPO_ROOT / "shm_detect_tool" / "state_dict.pth"


def test_reformat_output_both_negative_pf_logits():
    logits = torch.tensor([[-0.148, -0.031, -3.41, -2.243, 0.659, -2.167]])
    original = logits.clone()

    preds = src.reformat_output(logits)

    assert preds[0, 0].item() == 0
    assert preds[0, 1].item() == 1
    assert preds[0, 4].item() == 1
    assert torch.equal(logits, original)


def test_reformat_output_sigmoid_threshold_vs_raw_logit():
    logits = torch.tensor([[0.0, 0.0, 0.1, -0.1, 0.1, -0.1]])

    preds = src.reformat_output(logits)

    # sigmoid(0.1) ~= 0.525 -> 1, sigmoid(-0.1) ~= 0.475 -> 0
    assert preds[0, 2].item() == 1
    assert preds[0, 3].item() == 0
    assert preds[0, 4].item() == 1
    assert preds[0, 5].item() == 0


def test_decode_predictions_probabilities_range():
    logits = torch.tensor([
        [-0.148, -0.031, -3.41, -2.243, 0.659, -2.167],
        [1.2, -0.7, 0.1, -0.1, 2.0, -3.0],
        [-0.2, 0.3, 0.0, 0.0, -1.0, 1.0],
    ])

    preds, probs = src.decode_predictions(logits)

    assert preds.shape == logits.shape
    assert probs.shape == logits.shape
    assert torch.all((probs > 0) & (probs < 1))
    # Fail and Pass predictions are mutually exclusive and exhaustive.
    assert torch.all(preds[:, 0] + preds[:, 1] == 1)


def test_bundled_state_dict_loads_on_cpu():
    state_dict = torch.load(
        STATE_DICT_PATH, map_location="cpu", weights_only=True)
    net = src.AlexNet()
    net.load_state_dict(state_dict)
    net.eval()
    with torch.no_grad():
        out = net(torch.randn(2, 1, 11, 11))

    assert out.shape == (2, 6)
    assert not torch.isnan(out).any()
