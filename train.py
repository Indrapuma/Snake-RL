from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean

from snake_rl.agent import Agent
from snake_rl.game import GameConfig, SnakeGameAI
from snake_rl.reporting import save_training_plot, write_csv_rows, write_json_file


def train(args: argparse.Namespace) -> None:
    config = GameConfig(
        training_fps=args.training_fps,
        demo_fps=args.demo_fps,
        step_penalty=args.step_penalty,
    )
    game = SnakeGameAI(config=config, render=args.render, caption="Snake RL Training")
    game.set_mode("training")
    agent = Agent(
        gamma=args.gamma,
        learning_rate=args.learning_rate,
        max_memory=args.memory_size,
        batch_size=args.batch_size,
        checkpoint_path=args.checkpoint,
    )
    final_model_path = Path(args.final_model)
    metrics_path = Path(args.metrics_file)
    summary_path = Path(args.summary_file)
    plot_path = Path(args.plot_file)

    total_score = 0
    best_score = 0
    score_history: list[int] = []
    training_rows: list[dict[str, float | int]] = []
    episodes_completed = 0

    try:
        for episode in range(1, args.episodes + 1):
            game.set_generation(episode)
            game.reset()
            done = False
            short_loss = 0.0

            while not done:
                state_old = agent.get_state(game)
                final_move = agent.get_action(state_old, explore=True)
                result = game.play_step(final_move)
                state_new = agent.get_state(game)
                short_loss = agent.train_short_memory(
                    state_old,
                    final_move,
                    result.reward,
                    state_new,
                    result.done,
                )
                agent.remember(state_old, final_move, result.reward, state_new, result.done)
                done = result.done

            agent.n_games += 1
            long_loss = agent.train_long_memory()
            total_score += result.score
            best_score = max(best_score, result.score)
            score_history.append(result.score)

            rolling_mean = mean(score_history[-10:])
            overall_mean = total_score / agent.n_games
            game.set_history(score_history)

            if result.score >= best_score:
                agent.save()

            training_rows.append(
                {
                    "episode": episode,
                    "score": result.score,
                    "best_score": best_score,
                    "mean_10": round(rolling_mean, 4),
                    "mean_all": round(overall_mean, 4),
                    "short_loss": round(short_loss, 6),
                    "long_loss": round(long_loss, 6),
                }
            )
            episodes_completed = episode

            print(
                f"Episode {episode:04d} | Score {result.score:03d} | Best {best_score:03d} | "
                f"Mean10 {rolling_mean:05.2f} | MeanAll {overall_mean:05.2f} | "
                f"LossS {short_loss:07.4f} | LossL {long_loss:07.4f}"
            )
    finally:
        agent.save(final_model_path)
        if training_rows:
            write_csv_rows(
                metrics_path,
                ["episode", "score", "best_score", "mean_10", "mean_all", "short_loss", "long_loss"],
                training_rows,
            )
            save_training_plot(plot_path, training_rows)
            write_json_file(
                summary_path,
                {
                    "episodes_completed": episodes_completed,
                    "best_score": best_score,
                    "mean_score": total_score / max(episodes_completed, 1),
                    "training_fps": args.training_fps,
                    "demo_fps": args.demo_fps,
                    "step_penalty": args.step_penalty,
                    "gamma": args.gamma,
                    "learning_rate": args.learning_rate,
                    "memory_size": args.memory_size,
                    "batch_size": args.batch_size,
                    "best_model_path": str(Path(args.checkpoint)),
                    "final_model_path": str(final_model_path),
                    "metrics_path": str(metrics_path),
                    "plot_path": str(plot_path),
                },
            )
        game.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the Snake RL DQN agent.")
    parser.add_argument("--episodes", type=int, default=200, help="Number of training games.")
    parser.add_argument("--render", action="store_true", help="Render training instead of headless mode.")
    parser.add_argument("--training-fps", type=int, default=240, help="FPS for training visuals.")
    parser.add_argument("--demo-fps", type=int, default=12, help="FPS for demo visuals.")
    parser.add_argument("--step-penalty", type=float, default=-0.05, help="Reward for empty moves.")
    parser.add_argument("--gamma", type=float, default=0.9, help="Discount factor for future rewards.")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Adam learning rate.")
    parser.add_argument("--memory-size", type=int, default=100_000, help="Replay buffer size.")
    parser.add_argument("--batch-size", type=int, default=1_000, help="Replay batch size.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/best_model.pth",
        help="Path to save the best model checkpoint.",
    )
    parser.add_argument(
        "--final-model",
        type=str,
        default="artifacts/final_model.pth",
        help="Path to save the last model state after training ends.",
    )
    parser.add_argument(
        "--metrics-file",
        type=str,
        default="artifacts/training_metrics.csv",
        help="Path to save per-episode training metrics.",
    )
    parser.add_argument(
        "--summary-file",
        type=str,
        default="artifacts/training_summary.json",
        help="Path to save the training run summary.",
    )
    parser.add_argument(
        "--plot-file",
        type=str,
        default="artifacts/training_metrics.png",
        help="Path to save the training metrics plot.",
    )
    return parser


if __name__ == "__main__":
    train(build_parser().parse_args())
