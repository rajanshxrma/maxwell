import numpy as np

from maxwell.data import make_circuit, sample_dataset, sample_shots


def test_circuit_has_expected_structure():
    circuit = make_circuit(distance=3, rounds=3, p=0.005)
    assert circuit.num_detectors == 24
    assert circuit.num_observables == 1


def test_sampling_shapes_and_dtypes():
    det, obs = sample_shots(distance=3, rounds=3, p=0.005, shots=1000, seed=7)
    assert det.shape == (1000, 24)
    assert obs.shape == (1000,)
    assert det.dtype == np.uint8
    assert obs.dtype == np.uint8
    assert set(np.unique(det)) <= {0, 1}


def test_sampling_is_deterministic_per_seed():
    a_det, a_obs = sample_shots(3, 3, 0.005, 500, seed=42)
    b_det, b_obs = sample_shots(3, 3, 0.005, 500, seed=42)
    c_det, _ = sample_shots(3, 3, 0.005, 500, seed=43)
    np.testing.assert_array_equal(a_det, b_det)
    np.testing.assert_array_equal(a_obs, b_obs)
    assert not np.array_equal(a_det, c_det)


def test_mixed_rate_dataset():
    ds = sample_dataset(3, 3, [0.003, 0.01], shots_per_rate=1000, seed=0)
    assert len(ds) == 2000
    assert ds.num_detectors == 24
    assert set(np.unique(ds.noise_rates)) == {np.float32(0.003), np.float32(0.01)}
    # higher noise must produce denser syndromes
    dense = ds.detection_events[ds.noise_rates == np.float32(0.01)].mean()
    sparse = ds.detection_events[ds.noise_rates == np.float32(0.003)].mean()
    assert dense > sparse
