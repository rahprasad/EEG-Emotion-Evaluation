"""The neural network baseline and the tools that measure its training."""
import numpy as np
import pytest

pytest.importorskip("braindecode")

from eegeval.bench import learning_curve, training_cost  # noqa: E402
from eegeval.data import load_synthetic  # noqa: E402
from eegeval.models import EEGNetClassifier  # noqa: E402


@pytest.fixture(scope="module")
def small():
    return load_synthetic(n_subjects=4, n_sessions=1, n_blocks_per_session=3, trials_per_block=4, n_channels=8, seed=0)


def fit(ds, **kwargs):
    return EEGNetClassifier(n_epochs=3, device="cpu", **kwargs)


def test_history_has_one_row_per_pass(small):
    model = fit(small).fit(small.X, small.y)
    assert [row["epoch"] for row in model.history_] == [1, 2, 3]
    assert all(np.isfinite(row["loss"]) and row["seconds"] > 0 for row in model.history_)
    assert "val_acc" not in model.history_[0]


def test_validation_is_measured_and_never_trained_on(small):
    """Watching held-out accuracy during training must not change what the model learns."""
    subject = small.meta["subject"].to_numpy()
    train, held = subject != 0, subject == 0
    plain = fit(small).fit(small.X[train], small.y[train])
    watched = fit(small).fit(small.X[train], small.y[train], validation=(small.X[held], small.y[held]))
    assert all(0.0 <= row["val_acc"] <= 1.0 for row in watched.history_)
    np.testing.assert_allclose(plain.predict_proba(small.X[held]), watched.predict_proba(small.X[held]), atol=1e-6)
    np.testing.assert_allclose(watched.mu_, small.X[train].mean(axis=(0, 2), keepdims=True))


def test_training_cost_reports_each_device(small):
    rows = training_cost(small.X, small.y, devices=["cpu"], n_epochs=2)
    assert [row["device"] for row in rows] == ["cpu"]
    assert rows[0]["seconds_per_epoch"] > 0 and rows[0]["trials_per_second"] > 0 and rows[0]["predict_ms_per_trial"] > 0
    assert rows[0]["raw_gap"] == rows[0]["gap"] == 0.0 and rows[0]["trained_on"] == "cpu"


def test_learning_curve_holds_out_whole_people(small):
    curve = learning_curve(small, n_epochs=2, held_out_fraction=0.25, device="cpu")
    (held,) = curve["held_out_subjects"]                      # a quarter of four people
    assert curve["n_held_out"] == int((small.meta["subject"] == held).sum())
    assert curve["n_train"] + curve["n_held_out"] == small.n_trials
    assert len(curve["history"]) == 2 and "val_acc" in curve["history"][0]
    assert 0 < curve["chance"] < 1


# --- the device guard -------------------------------------------------------------------------------------------

def test_matrix_form_of_the_spatial_layer_is_the_same_function():
    """On braindecode's own layer: same output, weight limit still applied, gradient reaches the same parameter."""
    import torch

    from eegeval.device import SpatialAsMatmul
    from eegeval.models import build_eegnet

    torch.manual_seed(0)
    conv = build_eegnet(n_chans=12, n_outputs=2, n_times=64).conv_spatial
    x = torch.randn(5, conv.in_channels, 12, 40)
    with torch.no_grad():
        conv.parametrizations.weight.original.mul_(50)                     # far past the max-norm limit
    assert torch.allclose(SpatialAsMatmul(conv)(x), conv(x), atol=1e-5)
    (direct,) = torch.autograd.grad(conv(x).square().sum(), conv.parametrizations.weight.original)
    (wrapped,) = torch.autograd.grad(SpatialAsMatmul(conv)(x).square().sum(), conv.parametrizations.weight.original)
    assert torch.allclose(direct, wrapped, rtol=1e-4, atol=1e-6)


def test_a_device_that_disagrees_with_the_cpu_is_not_used(small, monkeypatch):
    """Regression seed: torch 2.14 on Apple's GPU returned wrong values for this layer and raised nothing."""
    import torch

    from eegeval import device

    model = EEGNetClassifier(n_epochs=1, device="cpu").fit(small.X, small.y).model_
    probe = [torch.tensor(small.X[:8])]
    assert device.device_gap(model, probe, "cpu") == 0.0
    assert device.place(model, probe, "cpu") == "cpu"

    monkeypatch.setattr(device, "device_gap", lambda *args: 1.0)          # a device that is always wrong
    with pytest.warns(RuntimeWarning, match="does not reproduce"):
        assert device.place(model, probe, "mps") == "cpu"
    assert isinstance(model.conv_spatial, device.SpatialAsMatmul)          # the repair was tried first


def test_the_accelerator_reproduces_the_cpu_at_the_shape_that_failed():
    """64 channels and a batch of 64 is where the fault showed. Skipped where there is no accelerator."""
    import torch

    from eegeval import device
    from eegeval.models import build_eegnet

    fast = device.default_device()
    if fast == "cpu":
        pytest.skip("no accelerator on this machine")
    torch.manual_seed(0)
    model, probe = build_eegnet(n_chans=64, n_outputs=2, n_times=257), [torch.randn(64, 64, 257)]
    assert device.place(model, probe, fast) == fast
    assert device.device_gap(model, probe, fast) < device.TOLERANCE          # outputs and gradients
