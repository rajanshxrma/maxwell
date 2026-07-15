from maxwell.baseline import mwpm_decode
from maxwell.data import make_circuit, sample_shots


def test_mwpm_beats_raw_flip_rate():
    p = 0.005
    circuit = make_circuit(3, 3, p)
    det, obs = sample_shots(3, 3, p, 20_000, seed=1)
    result = mwpm_decode(circuit, det, obs)
    assert result.logical_error_rate < obs.mean()  # decoding must help
    assert 0 < result.logical_error_rate < 0.05


def test_larger_distance_suppresses_logical_errors_below_threshold():
    """The defining property of a working code: below threshold, more distance
    means fewer logical errors."""
    p = 0.004
    lers = {}
    for d in (3, 5):
        circuit = make_circuit(d, d, p)
        det, obs = sample_shots(d, d, p, 30_000, seed=2)
        lers[d] = mwpm_decode(circuit, det, obs).logical_error_rate
    assert lers[5] < lers[3]
