import numpy as np

from maxwell.data import sample_shots
from maxwell.model import ModelConfig, build_model
from maxwell.train import overfit_one_batch

import mlx.core as mx


def test_forward_shapes():
    for arch in ("mlp", "transformer"):
        config = ModelConfig(
            arch=arch, num_detectors=24, d_model=32, num_heads=2, num_layers=1
        )
        model = build_model(config)
        x = mx.array(
            np.random.default_rng(0).integers(0, 2, size=(16, 24), dtype=np.uint8)
        )
        logits = model(x)
        assert logits.shape == (16,)


def test_transformer_overfits_one_batch():
    """A healthy architecture must be able to learn a simple, consistent rule.

    The label is a fixed function of two detector bits, so the map from
    syndrome to label is deterministic and reliably learnable. Memorizing
    *random* labels would be a knife-edge optimization target whose final
    accuracy drifts with platform numerics; a learnable rule converges to
    near-perfect accuracy on any backend, so this exercises the full
    forward/backward path and the token->CLS pooling without being fragile.

    Runs on the CPU stream: GPU reduction order is nondeterministic, and MLX
    CPU and Metal numerics differ across machines, so pinning the CPU keeps the
    check stable in CI.
    """
    previous_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(3)
        det = rng.integers(0, 2, size=(64, 24), dtype=np.uint8)
        obs = (det[:, 0] ^ det[:, 3]).astype(np.uint8)
        config = ModelConfig(
            arch="transformer", num_detectors=24, d_model=64, num_heads=2, num_layers=2
        )
        accuracy = overfit_one_batch(config, det, obs, steps=2000, lr=1e-3)
        assert accuracy > 0.95
    finally:
        mx.set_default_device(previous_device)
