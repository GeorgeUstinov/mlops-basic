import argparse
import json
import time
from pathlib import Path

import psutil
import torch
from torch import Tensor, nn
from torch.profiler import ProfilerActivity, profile, record_function

from mlops_basic.docking.data import load_dataset, prepare_data
from mlops_basic.docking.model import DockingMLP

MIB = 1024**2


def train_step(
    model: DockingMLP,
    optimizer: torch.optim.Optimizer,
    features: Tensor,
    targets: Tensor,
) -> None:
    with record_function("train_step"):
        optimizer.zero_grad()

        with record_function("forward_pass"):
            predictions = model(features)
            loss = nn.functional.mse_loss(predictions, targets)

        with record_function("backward_pass"):
            loss.backward()

        with record_function("optimizer_step"):
            optimizer.step()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Profile docking MLP training performance"
    )

    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(2)
    torch.manual_seed(42)

    process = psutil.Process()
    initial_rss = process.memory_info().rss / MIB

    dataset = load_dataset(Path("data/docking/molecules.csv"))
    data = prepare_data(dataset, seed=42)

    features = torch.from_numpy(data.train.features)
    targets = torch.from_numpy(data.train.targets)

    data_rss = process.memory_info().rss / MIB

    model = DockingMLP(
        hidden_dim=args.hidden_dim,
        dropout=0.2,
    )

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-4,
    )

    n_parameters = sum(parameter.numel() for parameter in model.parameters())

    # Warmup epoch
    for start in range(0, len(features), args.batch_size):
        end = start + args.batch_size

        train_step(
            model,
            optimizer,
            features[start:end],
            targets[start:end],
        )

    warmup_rss = process.memory_info().rss / MIB
    peak_rss = warmup_rss

    # Measure training without active profiler
    epoch_times = []

    for epoch in range(args.epochs):
        started = time.perf_counter()

        for start in range(0, len(features), args.batch_size):
            end = start + args.batch_size

            train_step(
                model,
                optimizer,
                features[start:end],
                targets[start:end],
            )

            rss = process.memory_info().rss / MIB
            peak_rss = max(peak_rss, rss)

        elapsed = time.perf_counter() - started
        epoch_times.append(elapsed)

        print(f"Benchmark epoch {epoch + 1}: {elapsed:.4f} s")

    mean_epoch_time = sum(epoch_times) / len(epoch_times)

    report = {
        "hidden_dim": args.hidden_dim,
        "n_parameters": n_parameters,
        "batch_size": args.batch_size,
        "cpu_threads": torch.get_num_threads(),
        "n_train": len(features),
        "epoch_times_seconds": epoch_times,
        "mean_epoch_time_seconds": mean_epoch_time,
        "molecules_per_second": len(features) / mean_epoch_time,
        "initial_rss_mib": initial_rss,
        "data_rss_mib": data_rss,
        "warmup_rss_mib": warmup_rss,
        "sampled_peak_rss_mib": peak_rss,
    }

    # Profile 10 representative training batches
    with profile(
        activities=[ProfilerActivity.CPU],
        record_shapes=True,
        profile_memory=True,
    ) as profiler:
        for index in range(10):
            start = index * args.batch_size
            end = start + args.batch_size

            train_step(
                model,
                optimizer,
                features[start:end],
                targets[start:end],
            )

    table = profiler.key_averages().table(
        sort_by="self_cpu_time_total",
        row_limit=15,
    )

    print("\nCPU operations:")
    print(table)

    profiler.export_chrome_trace(str(args.output / "trace.json"))

    (args.output / "cpu_operations.txt").write_text(
        table,
        encoding="utf-8",
    )

    (args.output / "profile.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nPerformance summary:")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
