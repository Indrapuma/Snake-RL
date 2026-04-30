from __future__ import annotations

import argparse
from pathlib import Path

from snake_rl.agent import Agent
from snake_rl.game import GameConfig, SnakeGameAI
from snake_rl.reporting import save_inference_plot, write_csv_rows, write_json_file


def play(args: argparse.Namespace) -> None:
    config = GameConfig(demo_fps=args.demo_fps)
    game = SnakeGameAI(config=config, render=True, caption="Snake RL Demo")
    game.set_mode("demo")
    agent = Agent(checkpoint_path=args.checkpoint)
    agent.load()

    recent_scores: list[int] = []
    inference_rows: list[dict[str, float | int]] = []

    try:
        for generation in range(1, args.games + 1):
            game.set_generation(generation)
            game.reset()
            done = False
            while not done:
                state = agent.get_state(game)
                move = agent.get_action(state, explore=False)
                result = game.play_step(move)
                done = result.done

            recent_scores.append(result.score)
            game.set_history(recent_scores)
            inference_rows.append(
                {
                    "game": generation,
                    "score": result.score,
                    "record": game.stats.best_record,
                    "mean_score": round(sum(recent_scores) / len(recent_scores), 4),
                }
            )
            print(f"Demo game {generation:03d} | Score {result.score:03d} | Record {game.stats.best_record:03d}")
    finally:
        if inference_rows:
            metrics_path = Path(args.metrics_file)
            summary_path = Path(args.summary_file)
            plot_path = Path(args.plot_file)
            write_csv_rows(metrics_path, ["game", "score", "record", "mean_score"], inference_rows)
            save_inference_plot(plot_path, inference_rows)
            write_json_file(
                summary_path,
                {
                    "games_completed": len(inference_rows),
                    "best_score": max(row["score"] for row in inference_rows),
                    "mean_score": round(sum(row["score"] for row in inference_rows) / len(inference_rows), 4),
                    "checkpoint_path": args.checkpoint,
                    "metrics_path": str(metrics_path),
                    "plot_path": str(plot_path),
                },
            )
        game.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a trained Snake RL agent in demo mode.")
    parser.add_argument("--games", type=int, default=5, help="Number of demo runs to play.")
    parser.add_argument("--demo-fps", type=int, default=12, help="Playback FPS for demo mode.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/best_model.pth",
        help="Path to a trained model checkpoint.",
    )
    parser.add_argument(
        "--metrics-file",
        type=str,
        default="artifacts/inference_metrics.csv",
        help="Path to save per-game inference metrics.",
    )
    parser.add_argument(
        "--summary-file",
        type=str,
        default="artifacts/inference_summary.json",
        help="Path to save the inference run summary.",
    )
    parser.add_argument(
        "--plot-file",
        type=str,
        default="artifacts/inference_metrics.png",
        help="Path to save the inference metrics plot.",
    )
    return parser


if __name__ == "__main__":
    play(build_parser().parse_args())
