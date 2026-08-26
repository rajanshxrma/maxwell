"""Head-to-head evaluation: neural decoder vs MWPM across noise rates."""

from __future__ import annotations

import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .baseline import mwpm_decode
from .data import make_circuit, sample_shots


def neural_decode_batch(
    model: nn.Module, detection_events: np.ndarray, batch_size: int = 8192
) -> tuple[np.ndarray, float]:
    """Predict logical flips for all shots; returns (predictions, shots_per_second)."""
    model.eval()
    predictions = []
    start = time.perf_counter()
    for begin in range(0, len(detection_events), batch_size):
        x = mx.array(detection_events[begin : begin + batch_size])
        pred = (model(x) > 0).astype(mx.uint8)
        mx.eval(pred)
        predictions.append(np.array(pred))
    elapsed = time.perf_counter() - start
    return (
        np.concatenate(predictions),
        len(detection_events) / elapsed if elapsed > 0 else float("inf"),
    )


def compare_sweep(
    model: nn.Module,
    distance: int,
    rounds: int,
    noise_rates: list[float],
    shots: int,
    seed: int,
) -> dict:
    """Evaluate both decoders on identical fresh shots at each noise rate.

    The evaluation seed space is offset far from the training seed space so
    test shots are never the shots the model trained on.
    """
    # Cap MLX allocator cache during batched eval loops so repeated mx.eval()
    # calls stay bounded in physical memory instead of paging to swap.
    mx.set_memory_limit(4 * 1024**3)
    mx.set_cache_limit(512 * 1024**2)

    rows = []
    for i, p in enumerate(noise_rates):
        circuit = make_circuit(distance, rounds, p)
        det, obs = sample_shots(distance, rounds, p, shots, seed + 1000 + i)

        mwpm = mwpm_decode(circuit, det, obs)
        neural_pred, neural_sps = neural_decode_batch(model, det)
        neural_errors = int(np.sum(neural_pred != obs))

        rows.append(
            {
                "physical_error_rate": p,
                "shots": shots,
                "mwpm_logical_error_rate": mwpm.logical_error_rate,
                "mwpm_errors": mwpm.errors,
                "mwpm_shots_per_second": mwpm.shots_per_second,
                "neural_logical_error_rate": neural_errors / shots,
                "neural_errors": neural_errors,
                "neural_shots_per_second": neural_sps,
            }
        )
    return {"distance": distance, "rounds": rounds, "results": rows}


def latency_benchmark(
    model: nn.Module,
    distance: int,
    rounds: int,
    p: float,
    trials: int = 200,
    seed: int = 7,
) -> dict:
    """Single-shot decode latency for both decoders.

    Superconducting processors emit a syndrome round roughly every microsecond,
    so streaming single-shot latency matters alongside batched throughput.
    """
    from .baseline import build_matcher

    circuit = make_circuit(distance, rounds, p)
    det, _ = sample_shots(distance, rounds, p, trials, seed)
    matcher = build_matcher(circuit)

    mwpm_times = []
    for i in range(trials):
        start = time.perf_counter()
        matcher.decode(det[i])
        mwpm_times.append(time.perf_counter() - start)

    # warm up the neural graph once so compilation cost isn't measured
    _ = model(mx.array(det[:1]))
    mx.eval(_)
    neural_times = []
    for i in range(trials):
        x = mx.array(det[i : i + 1])
        start = time.perf_counter()
        out = model(x)
        mx.eval(out)
        neural_times.append(time.perf_counter() - start)

    def stats(times: list[float]) -> dict:
        arr = np.array(times)
        return {
            "median_us": float(np.median(arr) * 1e6),
            "p90_us": float(np.percentile(arr, 90) * 1e6),
        }

    return {
        "physical_error_rate": p,
        "trials": trials,
        "mwpm": stats(mwpm_times),
        "neural": stats(neural_times),
    }


def save_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
