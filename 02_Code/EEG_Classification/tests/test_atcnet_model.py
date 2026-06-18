from pathlib import Path
import sys

import pytest
import torch


MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from ATCNet_model import ATCNet


def test_atcnet_forward_returns_window_features_and_logits_for_physionet_shape():
    torch.manual_seed(7)
    model = ATCNet(
        n_channels=64,
        n_classes=4,
        n_times=1000,
        f1=8,
        D=2,
        kernel_size=32,
        pool_size=8,
        n_windows=4,
        att_heads=2,
        tcn_filters=16,
        tcn_depth=2,
        dropout=0.1,
    )
    model.eval()

    x = torch.randn(2, 1, 64, 1000)
    features, logits = model(x)

    assert features.shape == (2, 4, 16)
    assert logits.shape == (2, 4)
    assert torch.isfinite(features).all()
    assert torch.isfinite(logits).all()


def test_full_atcnet_uses_two_stage_embedding_and_independent_window_branches():
    model = ATCNet(
        n_channels=22,
        n_classes=4,
        n_times=1125,
        f1=16,
        D=2,
        kernel_size=64,
        pool_size1=8,
        pool_size=7,
        n_windows=5,
        attention="mha",
        att_heads=2,
        tcn_filters=32,
        tcn_depth=2,
        dropout=0.3,
    )

    assert model.conv_num_tokens(1125) == 20
    assert model.window_length(1125) == 16
    assert len(model.window_branches) == 5

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable_params > 100_000


def test_atcnet_supports_official_attention_and_fusion_options():
    for attention in ["mha", "mhla", "se", "cbam", None]:
        model = ATCNet(
            n_channels=8,
            n_classes=4,
            n_times=256,
            f1=8,
            D=2,
            kernel_size=16,
            pool_size1=4,
            pool_size=4,
            n_windows=2,
            attention=attention,
            fuse="concat",
            att_heads=2,
            tcn_filters=16,
            tcn_depth=1,
            dropout=0.1,
        )
        model.eval()

        features, logits = model(torch.randn(2, 1, 8, 256))

        assert features.shape == (2, 2, 16)
        assert logits.shape == (2, 4)


def test_atcnet_supports_low_channel_short_window_input():
    model = ATCNet(
        n_channels=8,
        n_classes=4,
        n_times=500,
        f1=8,
        D=2,
        kernel_size=32,
        pool_size=8,
        n_windows=3,
        att_heads=2,
        tcn_filters=16,
        tcn_depth=1,
        dropout=0.1,
    )
    model.eval()

    x = torch.randn(3, 1, 8, 500)
    features, logits = model(x)

    assert features.shape == (3, 3, 16)
    assert logits.shape == (3, 4)


def test_atcnet_rejects_more_attention_windows_than_available_tokens():
    model = ATCNet(
        n_channels=8,
        n_classes=4,
        n_times=64,
        f1=8,
        D=2,
        kernel_size=16,
        pool_size=16,
        n_windows=8,
        att_heads=2,
        tcn_filters=16,
        tcn_depth=1,
        dropout=0.1,
    )
    model.eval()

    with pytest.raises(ValueError, match="n_windows"):
        model(torch.randn(1, 1, 8, 64))
