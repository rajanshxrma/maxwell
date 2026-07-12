"""Minimum-weight perfect matching baseline via pymatching.

MWPM is the industry-standard surface-code decoder and the benchmark every
neural decoder must be measured against. It is provably good but not optimal:
it decomposes correlated (Y-type) errors into independent X and Z components,
discarding correlation information a learned decoder can exploit.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pymatching
import stim

from .data import make_circuit


def build_matcher(circuit: stim.Circuit) -> pymatching.Matching:
    dem = circuit.detector_error_model(decompose_errors=True)
    return pymatching.Matching.from_detector_error_model(dem)


@dataclass(frozen=True)
class DecodeResult:
    logical_error_rate: float
    shots: int
    errors: int
    shots_per_second: float


def mwpm_decode(
    circuit: stim.Circuit, detection_events: np.ndarray, observable_flips: np.ndarray
) -> DecodeResult:
    """Decode sampled shots with MWPM and score against the true flips."""
    matcher = build_matcher(circuit)
    start = time.perf_counter()
    predictions = matcher.decode_batch(detection_events)
    elapsed = time.perf_counter() - start
    errors = int(np.sum(predictions[:, 0] != observable_flips))
    shots = len(observable_flips)
    return DecodeResult(
        logical_error_rate=errors / shots,
        shots=shots,
        errors=errors,
        shots_per_second=shots / elapsed if elapsed > 0 else float("inf"),
    )


def mwpm_sweep(
    distance: int,
    rounds: int,
    noise_rates: list[float],
    shots: int,
    seed: int,
) -> dict[float, DecodeResult]:
    """Logical error rate vs physical error rate for one code distance."""
    from .data import sample_shots

    results: dict[float, DecodeResult] = {}
    for i, p in enumerate(noise_rates):
        circuit = make_circuit(distance, rounds, p)
        det, obs = sample_shots(distance, rounds, p, shots, seed + i)
        results[p] = mwpm_decode(circuit, det, obs)
    return results
