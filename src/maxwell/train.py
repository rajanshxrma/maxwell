"""Training loop for neural syndrome decoders."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from .data import Dataset
from .model import ModelConfig, build_model


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 10
    batch_size: int = 512
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    val_fraction: float = 0.1
    seed: int = 0


def split_dataset(dataset: Dataset, val_fraction: float, seed: int):
    n = len(dataset)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_val = int(n * val_fraction)
    val_idx, train_idx = order[:n_val], order[n_val:]
    return (
        (dataset.detection_events[train_idx], dataset.observable_flips[train_idx]),
        (dataset.detection_events[val_idx], dataset.observable_flips[val_idx]),
    )


def iterate_batches(
    det: np.ndarray, obs: np.ndarray, batch_size: int, rng: np.random.Generator
):
    order = rng.permutation(len(obs))
    for start in range(0, len(order) - batch_size + 1, batch_size):
        idx = order[start : start + batch_size]
        yield mx.array(det[idx]), mx.array(obs[idx].astype(np.float32))


def loss_fn(model: nn.Module, x: mx.array, y: mx.array) -> mx.array:
    logits = model(x)
    return mx.mean(nn.losses.binary_cross_entropy(logits, y, with_logits=True))


def evaluate_accuracy(
    model: nn.Module, det: np.ndarray, obs: np.ndarray, batch_size: int = 8192
) -> float:
    model.eval()
    correct = 0
    for start in range(0, len(obs), batch_size):
        x = mx.array(det[start : start + batch_size])
        pred = (model(x) > 0).astype(mx.uint8)
        correct += int(mx.sum(pred == mx.array(obs[start : start + batch_size])))
    return correct / len(obs)


def _save_checkpoint(
    checkpoint_dir: Path, model: nn.Module, model_config: ModelConfig
) -> None:
    # Write to a temp file and atomically replace so an interrupted save
    # (OOM, crash, power loss) never corrupts the previous checkpoint.
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    weights_tmp = checkpoint_dir / "weights.safetensors.tmp"
    model.save_weights(str(weights_tmp))
    os.replace(weights_tmp, checkpoint_dir / "weights.safetensors")
    config_tmp = checkpoint_dir / "config.json.tmp"
    model_config.save(config_tmp)
    os.replace(config_tmp, checkpoint_dir / "config.json")


def train(
    dataset: Dataset,
    model_config: ModelConfig,
    train_config: TrainConfig,
    checkpoint_dir: Path | None = None,
    init_from: Path | None = None,
    log=print,
) -> tuple[nn.Module, dict]:
    # Cap MLX's Metal allocator so long runs do not grow into swap under
    # system memory pressure.
    mx.set_memory_limit(4 * 1024**3)  # 4GB working-set ceiling
    mx.set_cache_limit(512 * 1024**2)  # 512MB reusable-buffer cache ceiling

    (train_det, train_obs), (val_det, val_obs) = split_dataset(
        dataset, train_config.val_fraction, train_config.seed
    )
    mx.random.seed(train_config.seed)
    model = build_model(model_config)
    # Warm-start from an existing checkpoint to continue an interrupted or paused
    # run instead of retraining from scratch. The caller picks --epochs and --lr
    # for the continuation (a lower LR that keeps annealing toward zero), so this
    # just loads the weights; the fresh cosine schedule below covers the tail.
    if init_from is not None:
        model.load_weights(str(init_from / "weights.safetensors"))
        log(f"warm-started from {init_from}")

    steps_per_epoch = max(1, len(train_obs) // train_config.batch_size)
    schedule = optim.cosine_decay(
        train_config.learning_rate, train_config.epochs * steps_per_epoch
    )
    optimizer = optim.AdamW(
        learning_rate=schedule, weight_decay=train_config.weight_decay
    )
    value_and_grad = nn.value_and_grad(model, loss_fn)

    # Compiled step: fuses the forward/backward/update graph and removes
    # per-step Python dispatch overhead. model.state + optimizer.state are
    # threaded through as explicit compile inputs/outputs (MLX's documented
    # pattern for stateful compiled functions) so parameter and optimizer
    # mutations across calls are tracked correctly rather than silently
    # captured as compile-time constants on the first call.
    state = [model.state, optimizer.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def train_step(x: mx.array, y: mx.array) -> mx.array:
        loss, grads = value_and_grad(model, x, y)
        optimizer.update(model, grads)
        return loss

    rng = np.random.default_rng(train_config.seed)
    history = {"train_loss": [], "val_accuracy": [], "val_logical_error_rate": []}

    for epoch in range(train_config.epochs):
        model.train()
        epoch_losses = []
        start_time = time.perf_counter()
        for step, (x, y) in enumerate(
            iterate_batches(train_det, train_obs, train_config.batch_size, rng), start=1
        ):
            loss = train_step(x, y)
            mx.eval(state)
            epoch_losses.append(float(loss))
            # Mid-epoch heartbeat: an epoch summary alone gives no signal for a
            # long-running detached job whether it's progressing or hung, so log
            # every 25 steps regardless (cheap; step count matters more than
            # perfectly-round intervals for gauging a still-running job).
            if step % 25 == 0:
                elapsed = time.perf_counter() - start_time
                log(
                    f"  epoch {epoch + 1}/{train_config.epochs}  "
                    f"step {step}/{steps_per_epoch}  "
                    f"loss {epoch_losses[-1]:.4f}  ({elapsed:.0f}s elapsed)"
                )
            # Mid-epoch checkpoint: an end-of-epoch-only save means an unexpected
            # process death (OOM, system instability, anything outside our
            # control on a long unattended run) can cost up to a full epoch's
            # compute. Saving every 250 steps caps that loss to minutes, not
            # hours, at negligible cost (this model's weights are ~25MB).
            if checkpoint_dir is not None and step % 250 == 0:
                _save_checkpoint(checkpoint_dir, model, model_config)
        val_acc = evaluate_accuracy(model, val_det, val_obs)
        elapsed = time.perf_counter() - start_time
        mean_loss = float(np.mean(epoch_losses))
        history["train_loss"].append(mean_loss)
        history["val_accuracy"].append(val_acc)
        history["val_logical_error_rate"].append(1.0 - val_acc)
        log(
            f"epoch {epoch + 1:>3}/{train_config.epochs}  "
            f"loss {mean_loss:.4f}  val_acc {val_acc:.4%}  "
            f"val_LER {1.0 - val_acc:.4%}  ({elapsed:.1f}s)"
        )
        # Checkpoint after every epoch so a long run survives an interruption
        # (sleep, OOM, lost session) with the latest completed epoch on disk,
        # instead of losing everything when only the final save exists.
        if checkpoint_dir is not None:
            _save_checkpoint(checkpoint_dir, model, model_config)

    if checkpoint_dir is not None:
        log(f"saved checkpoint to {checkpoint_dir}")

    return model, history


def overfit_one_batch(
    model_config: ModelConfig,
    det: np.ndarray,
    obs: np.ndarray,
    steps: int = 200,
    lr: float = 1e-3,
) -> float:
    """Sanity check: a healthy model must drive accuracy near 1.0 on one batch."""
    mx.random.seed(0)
    model = build_model(model_config)
    optimizer = optim.AdamW(learning_rate=lr)
    value_and_grad = nn.value_and_grad(model, loss_fn)
    x, y = mx.array(det), mx.array(obs.astype(np.float32))
    for _ in range(steps):
        _, grads = value_and_grad(model, x, y)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state)
    pred = (model(x) > 0).astype(mx.uint8)
    return float(mx.mean(pred == mx.array(obs)))
