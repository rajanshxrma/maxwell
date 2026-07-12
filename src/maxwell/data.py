"""Surface-code experiment generation and sampling via stim.

A dataset is a set of (detection_events, observable_flip) pairs sampled from
a rotated surface-code memory experiment. Detection events are the decoder's
only input; the observable flip is the label it must predict.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import stim

TASK = "surface_code:rotated_memory_z"


def make_circuit(distance: int, rounds: int, p: float) -> stim.Circuit:
    """Rotated surface-code memory circuit under uniform circuit-level noise.

    The same physical error rate ``p`` is applied to all four standard noise
    channels, matching the convention used in the stim documentation and the
    surface-code literature.
    """
    return stim.Circuit.generated(
        TASK,
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        after_reset_flip_probability=p,
        before_measure_flip_probability=p,
        before_round_data_depolarization=p,
    )


@dataclass(frozen=True)
class Dataset:
    """Sampled shots for a single (distance, rounds) circuit family."""

    detection_events: np.ndarray  # (shots, num_detectors) uint8
    observable_flips: np.ndarray  # (shots,) uint8
    distance: int
    rounds: int
    # per-shot noise rate the shot was sampled at (useful for mixed-p training)
    noise_rates: np.ndarray  # (shots,) float32

    @property
    def num_detectors(self) -> int:
        return self.detection_events.shape[1]

    def __len__(self) -> int:
        return len(self.observable_flips)


def sample_shots(
    distance: int, rounds: int, p: float, shots: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Sample (detection_events, observable_flips) for one noise rate."""
    circuit = make_circuit(distance, rounds, p)
    sampler = circuit.compile_detector_sampler(seed=seed)
    det, obs = sampler.sample(shots, separate_observables=True)
    return det.astype(np.uint8), obs[:, 0].astype(np.uint8)


def sample_dataset(
    distance: int,
    rounds: int,
    noise_rates: list[float],
    shots_per_rate: int,
    seed: int,
    shuffle: bool = True,
) -> Dataset:
    """Sample a dataset mixing several noise rates.

    Mixing rates gives the model exposure to both dense and sparse syndrome
    patterns and keeps enough positive labels (logical flips) in the training
    distribution at low physical error rates.
    """
    dets, obss, ps = [], [], []
    for i, p in enumerate(noise_rates):
        det, obs = sample_shots(distance, rounds, p, shots_per_rate, seed + i)
        dets.append(det)
        obss.append(obs)
        ps.append(np.full(shots_per_rate, p, dtype=np.float32))
    det = np.concatenate(dets)
    obs = np.concatenate(obss)
    pv = np.concatenate(ps)
    if shuffle:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(obs))
        det, obs, pv = det[order], obs[order], pv[order]
    return Dataset(det, obs, distance, rounds, pv)


def save_dataset(dataset: Dataset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        detection_events=dataset.detection_events,
        observable_flips=dataset.observable_flips,
        noise_rates=dataset.noise_rates,
        distance=dataset.distance,
        rounds=dataset.rounds,
    )


def load_dataset(path: Path) -> Dataset:
    with np.load(path) as z:
        return Dataset(
            detection_events=z["detection_events"],
            observable_flips=z["observable_flips"],
            noise_rates=z["noise_rates"],
            distance=int(z["distance"]),
            rounds=int(z["rounds"]),
        )
