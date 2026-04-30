from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt


def write_csv_rows(file_path: str | Path, fieldnames: list[str], rows: list[dict]) -> None:
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json_file(file_path: str | Path, payload: dict) -> None:
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def save_training_plot(file_path: str | Path, rows: list[dict]) -> None:
    if not rows:
        return

    episodes = [row["episode"] for row in rows]
    scores = [row["score"] for row in rows]
    best_scores = [row["best_score"] for row in rows]
    mean_ten = [row["mean_10"] for row in rows]
    short_losses = [row["short_loss"] for row in rows]
    long_losses = [row["long_loss"] for row in rows]

    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-darkgrid")
    figure, (scores_ax, loss_ax) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    figure.suptitle("Snake RL Training Metrics")

    scores_ax.plot(episodes, scores, label="Score", color="#2E86AB", linewidth=2)
    scores_ax.plot(episodes, best_scores, label="Best Score", color="#F18F01", linewidth=2)
    scores_ax.plot(episodes, mean_ten, label="Mean 10", color="#C73E1D", linewidth=2)
    scores_ax.set_ylabel("Score")
    scores_ax.legend()

    loss_ax.plot(episodes, short_losses, label="Short Loss", color="#6A4C93", linewidth=1.8)
    loss_ax.plot(episodes, long_losses, label="Long Loss", color="#54A24B", linewidth=1.8)
    loss_ax.set_xlabel("Episode")
    loss_ax.set_ylabel("Loss")
    loss_ax.legend()

    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def save_inference_plot(file_path: str | Path, rows: list[dict]) -> None:
    if not rows:
        return

    games = [row["game"] for row in rows]
    scores = [row["score"] for row in rows]
    records = [row["record"] for row in rows]
    mean_scores = [row["mean_score"] for row in rows]

    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-darkgrid")
    figure, axis = plt.subplots(figsize=(11, 5.5))
    figure.suptitle("Snake RL Inference Metrics")
    axis.plot(games, scores, label="Score", color="#2E86AB", linewidth=2)
    axis.plot(games, records, label="Running Record", color="#F18F01", linewidth=2)
    axis.plot(games, mean_scores, label="Mean Score", color="#C73E1D", linewidth=2)
    axis.set_xlabel("Game")
    axis.set_ylabel("Score")
    axis.legend()

    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)