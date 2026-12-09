"""Train the 0–2.5 s Beltrami PINN."""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from config import (
    DEFAULT_OUTPUT,
    DT,
    EPOCHS,
    FIELDS,
    LEARNING_RATE,
    LR_DECAY,
    METHOD_LABELS,
    METHOD_TO_MODE,
    MODES,
    OBSERVATION_GRID_SIZE,
    PDE_BATCH,
    SEED,
)
from exact import TIMES, beltrami_grid
from pinn_model import PINN, equation_loss
from soap import SOAP
from utilities import preprocessing, training_data
from validation_func import evaluate


ROOT = Path(__file__).resolve().parent


def write_csv(path, columns, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)
    temporary.replace(path)


def export_run(run, state):
    write_csv(run / "loss.csv", ("epoch", "loss", "loss_data", "loss_pde", "lr"), state["loss"])
    write_csv(run / "RL2.csv", ("epoch", *FIELDS, "L2_sum"), state["validation"])
    frame_l2 = state["per_time_l2"].numpy()
    write_csv(
        run / "per_time_L2.csv",
        ("epoch", "t", *FIELDS, "L2_sum"),
        (
            (state["epoch"], *row)
            for row in zip(np.arange(len(TIMES)) * DT, *frame_l2.T, frame_l2.sum(axis=1))
        ),
    )


def train(mode, output, epochs, resume, device):
    method = METHOD_LABELS.get(mode, mode)
    run = output / mode
    checkpoint = run / "last.pt"
    if resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state.get("pde_sampling") != "lhs" or state["mode"] != mode or state["epoch"] > epochs:
            raise ValueError(
                f"Checkpoint does not match LHS sampling, mode or target epoch: {checkpoint}"
            )
    else:
        run.mkdir(parents=True, exist_ok=False)
        state = {"mode": mode, "pde_sampling": "lhs", "epoch": 0, "loss": [], "validation": []}

    torch.manual_seed(SEED)
    probes = beltrami_grid(OBSERVATION_GRID_SIZE, TIMES)
    mean, scale, dmean, dscale = preprocessing(probes, mode)
    data, points, frames = training_data(probes, mean, scale, mode)
    model = PINN().to(device)
    optimizer = SOAP(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=LR_DECAY)
    if resume:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        export_run(run, state)

    data, points, frames = (tensor.to(device) for tensor in (data, points, frames))
    stats = tuple(torch.from_numpy(array).to(device) for array in (mean, scale, dmean, dscale))
    batches = tuple(zip(points.split(PDE_BATCH), frames.split(PDE_BATCH)))
    print(
        f"{method}: {device}, {len(data)} observations, {len(points)} PDE points, "
        f"{len(batches)} steps/epoch, epochs {state['epoch'] + 1}–{epochs}",
        flush=True,
    )

    for epoch in range(state["epoch"] + 1, epochs + 1):
        model.train()
        totals = torch.zeros(3, device=device)
        lr = optimizer.param_groups[0]["lr"]
        for coordinates, frame in batches:
            optimizer.zero_grad(set_to_none=True)
            observation_loss = (model(data[:, :4]) - data[:, 4:]).square().mean(dim=0).sum()
            pde_loss = equation_loss(model, coordinates, *(values[frame] for values in stats))
            loss = observation_loss + pde_loss
            loss.backward()
            optimizer.step()
            totals += torch.stack((loss.detach(), observation_loss.detach(), pde_loss.detach()))
        scheduler.step()

        averages = (totals / len(batches)).tolist()
        if not np.isfinite(averages).all():
            raise FloatingPointError(f"{method} epoch {epoch}: non-finite loss {averages}")
        state["loss"].append((epoch, *averages, lr))
        print(
            f"{method} epoch {epoch:04d}: loss={averages[0]:.6e} "
            f"data={averages[1]:.6e} pde={averages[2]:.6e}",
            flush=True,
        )
        save = epoch == 1 or epoch % 100 == 0 or epoch == epochs
        if save or epoch % 50 == 0:
            per_time, global_l2 = evaluate(model, mean, scale, device)
            state["validation"].append((epoch, *global_l2.tolist(), float(global_l2.sum())))
            print(f"  global L2 sum={global_l2.sum():.6e}", flush=True)
        if save:
            state.update(
                epoch=epoch,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                per_time_l2=torch.from_numpy(per_time),
            )
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(state, temporary)
            temporary.replace(checkpoint)
            export_run(run, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--method", choices=tuple(METHOD_TO_MODE), help="Paper comparison method")
    method.add_argument("--preprocess", choices=("all", *MODES), default="all", help=argparse.SUPPRESS)
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Target epoch")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true", help="Resume the selected method from last.pt")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    selected_mode = METHOD_TO_MODE[args.method] if args.method else args.preprocess
    if args.resume and selected_mode == "all":
        parser.error("--resume requires a single --method")

    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    modes = MODES if selected_mode == "all" else (selected_mode,)
    if not args.resume:
        existing = [args.output / mode for mode in modes if (args.output / mode).exists()]
        if existing:
            parser.error(
                f"Run directory already exists: {existing[0]}. "
                "Use --resume or choose a new --output."
            )
    for mode in modes:
        train(mode, args.output, args.epochs, args.resume, device)
    if selected_mode == "all":
        # Keep PyTorch and Matplotlib in separate processes on Windows.
        subprocess.run(
            [sys.executable, str(ROOT / "plot.py"), "--output", str(args.output)], check=True
        )


if __name__ == "__main__":
    main()
