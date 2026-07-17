# maxwell

[![ci](https://github.com/rajanshxrma/maxwell/actions/workflows/ci.yml/badge.svg)](https://github.com/rajanshxrma/maxwell/actions/workflows/ci.yml)

A neural quantum error decoder for the rotated surface code, trained and benchmarked on Apple Silicon with [MLX](https://github.com/ml-explore/mlx). Given the space-time detector syndrome emitted by a noisy surface-code memory circuit, `maxwell` predicts whether the logical observable flipped and benchmarks logical error rate and single-shot latency head-to-head against minimum-weight perfect matching (MWPM).

## Background

Superconducting quantum processors emit syndrome measurements roughly once per microsecond, and the classical decoder must keep up so the syndrome backlog does not grow unbounded. MWPM via [PyMatching](https://github.com/oscarhiggott/PyMatching) is the standard production baseline because its C++ graph matcher runs in microseconds, but decomposing correlated circuit-level errors (such as `Y` faults and two-qubit gate hook errors) into independent graph edges discards correlation structure that a sequence model can learn. DeepMind's AlphaQubit ([Nature, Nov 2024](https://www.nature.com/articles/s41586-024-08148-8)) demonstrated transformer decoders outperforming matching on GPU/TPU clusters.

`maxwell` explores the local-compute end of that design space: how well a sub-1M-parameter pre-norm transformer trained natively on Apple Silicon (`mlx`) decodes circuit-level depolarizing noise from [Stim](https://github.com/quantumlib/Stim), and where accuracy and single-shot latency trade off against C++ MWPM.

## Quickstart

Requires Python 3.12+, [`uv`](https://docs.astral.sh/uv/), and an Apple Silicon Mac.

```bash
git clone https://github.com/rajanshxrma/maxwell.git
cd maxwell
uv sync

# 1. Sample 1M circuit-level depolarizing shots across 5 physical error rates (200k each)
uv run maxwell generate --distance 3 --rounds 3 \
    --rates 0.002,0.003,0.005,0.008,0.01 --shots-per-rate 200000 \
    --out data/d3_train.npz

# 2. Train the sub-1M-parameter transformer decoder (~1 hour for 12 epochs on M1)
uv run maxwell train --data data/d3_train.npz --arch transformer \
    --epochs 12 --batch-size 512 --lr 3e-4 --out checkpoints/d3_transformer

# 3. Evaluate on 200k fresh disjoint-seed shots per error rate + single-shot latency
uv run maxwell eval --checkpoint checkpoints/d3_transformer \
    --shots 200000 --json-out results/d3_report.json

# 4. Plot logical error rate vs MWPM
uv run maxwell plot --json results/d3_report.json --out results/d3_comparison.png
```

## Distance-3 Results (`d = 3`, 24 Detectors)

A single sub-1M-parameter transformer trained once across the mixed noise range (`p in [0.002, 0.010]`) outperforms MWPM on logical error rate at every physical error rate tested (`200,000` fresh evaluation shots per rate from a disjoint seed space; raw output in `results/d3_report.json`):

| Physical error rate (`p`) | Fresh eval shots | MWPM LER | `maxwell` LER | Relative LER reduction |
|---|---|---|---|---|
| 0.002 | 200,000 | 0.307% | 0.266% | 13.4% |
| 0.003 | 200,000 | 0.662% | 0.601% | 9.2% |
| 0.005 | 200,000 | 1.694% | 1.575% | 7.0% |
| 0.008 | 200,000 | 4.022% | 3.837% | 4.6% |
| 0.010 | 200,000 | 5.854% | 5.656% | 3.4% |

![Logical error rate: neural decoder vs MWPM at distance 3](results/d3_comparison.png)

The relative gain peaks in the low-noise regime (`13.4%` at `p = 0.002`), where correlated multi-detector faults represent a larger fraction of residual MWPM decoding failures.

### Single-Shot Latency vs. Accuracy Trade-Off

Batch throughput hides streaming overhead, so `maxwell eval` also benchmarks single-shot `batch_size = 1` decode latency (`200` warm trials at `p = 0.005` on Apple M1):

- PyMatching MWPM (compiled C++ graph matcher): `5.1 us` median (`6.3 us` p90), `~4.5M` shots/s batched
- `maxwell` Transformer (Python + MLX Metal dispatch): `1,017.0 us` median (`1,104.0 us` p90), `~14.6k` shots/s batched

At `batch_size = 1`, Python-to-Metal command buffer submission dominates runtime compared to PyMatching's in-process C++ call. Closing that gap for real-time hardware budgets requires compiled C++/Metal inference or dedicated FPGA/ASIC execution rather than eager Python dispatch.

## Testing

```bash
uv run pytest -q
```

## License

MIT. See [LICENSE](LICENSE).
