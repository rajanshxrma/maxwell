"""Command-line interface: maxwell generate | baseline | train | eval | plot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_RATES = [0.002, 0.003, 0.005, 0.008, 0.01]


def _rates(value: str) -> list[float]:
    return [float(r) for r in value.split(",")]


def cmd_generate(args: argparse.Namespace) -> None:
    from .data import sample_dataset, save_dataset

    dataset = sample_dataset(
        args.distance, args.rounds, args.rates, args.shots_per_rate, args.seed
    )
    save_dataset(dataset, args.out)
    print(
        f"saved {len(dataset)} shots ({dataset.num_detectors} detectors, "
        f"flip rate {dataset.observable_flips.mean():.4f}) to {args.out}"
    )


def cmd_baseline(args: argparse.Namespace) -> None:
    from .baseline import mwpm_sweep

    results = mwpm_sweep(args.distance, args.rounds, args.rates, args.shots, args.seed)
    print(f"MWPM baseline  d={args.distance} rounds={args.rounds} shots={args.shots}")
    for p, r in results.items():
        print(
            f"  p={p:<7g} LER={r.logical_error_rate:.5f} "
            f"({r.errors} errors, {r.shots_per_second:,.0f} shots/s)"
        )


def cmd_train(args: argparse.Namespace) -> None:
    from .data import load_dataset
    from .model import ModelConfig
    from .train import TrainConfig, train

    dataset = load_dataset(args.data)
    model_config = ModelConfig(
        arch=args.arch,
        num_detectors=dataset.num_detectors,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        mlp_hidden=args.mlp_hidden,
    )
    train_config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
    )
    train(
        dataset,
        model_config,
        train_config,
        checkpoint_dir=args.out,
        init_from=args.init_from,
    )


def cmd_eval(args: argparse.Namespace) -> None:
    from .evaluate import compare_sweep, latency_benchmark, save_report
    from .model import load_model

    model, config = load_model(args.checkpoint)
    report = compare_sweep(
        model, args.distance, args.rounds, args.rates, args.shots, args.seed
    )
    report["model"] = {"arch": config.arch, "checkpoint": str(args.checkpoint)}
    report["latency"] = latency_benchmark(
        model, args.distance, args.rounds, p=0.005, seed=args.seed
    )
    if args.json_out:
        save_report(report, args.json_out)
        print(f"wrote {args.json_out}")
    print(f"d={args.distance} rounds={args.rounds} shots={args.shots}")
    header = f"  {'p':<8} {'MWPM LER':<10} {'neural LER':<11} winner"
    print(header)
    for row in report["results"]:
        mwpm, neural = row["mwpm_logical_error_rate"], row["neural_logical_error_rate"]
        winner = "neural" if neural < mwpm else ("tie" if neural == mwpm else "mwpm")
        print(
            f"  {row['physical_error_rate']:<8g} {mwpm:<10.5f} {neural:<11.5f} {winner}"
        )
    lat = report["latency"]
    print(
        f"  single-shot latency (p={lat['physical_error_rate']}): "
        f"mwpm {lat['mwpm']['median_us']:.0f}us  "
        f"neural {lat['neural']['median_us']:.0f}us (median)"
    )


def cmd_plot(args: argparse.Namespace) -> None:
    from .plots import plot_comparison

    report = json.loads(args.json.read_text())
    plot_comparison(report, args.out)
    print(f"wrote {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="maxwell", description="Neural surface-code decoding on MLX"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate", help="sample a training dataset with stim")
    p.add_argument("--distance", type=int, default=3)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--rates", type=_rates, default=DEFAULT_RATES)
    p.add_argument("--shots-per-rate", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("baseline", help="MWPM logical error rate sweep")
    p.add_argument("--distance", type=int, default=3)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--rates", type=_rates, default=DEFAULT_RATES)
    p.add_argument("--shots", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_baseline)

    p = sub.add_parser("train", help="train a neural decoder")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--arch", choices=["mlp", "transformer"], default="transformer")
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--mlp-hidden", type=int, default=512)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="warm-start from an existing checkpoint dir (continue a paused run)",
    )
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval", help="compare neural decoder against MWPM")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--distance", type=int, default=3)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--rates", type=_rates, default=DEFAULT_RATES)
    p.add_argument("--shots", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json-out", type=Path, default=None)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("plot", help="render an eval report as a comparison chart")
    p.add_argument("--json", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_plot)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
