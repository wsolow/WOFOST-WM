"""Plot one policy on three crop-parameter configurations for one year.

Example:
    python3 -m rl.eval.plot_new_domain \
      --log_dir _experiments/daily_old_params/default/idaho_lag0/base/nitro/20261103_162732 \
      --crop_dir _config/_crop_config/mod_1 \
      --year 2011 \
      --checkpoint model_980.pt

The three configurations are:

* base: parameters saved with the training run
* mparams: modified ``wheat.yaml`` MParams
* both: modified MParams and the matching modified FParams

The resulting interactive Plotly figure contains one subplot for every
observation, reward, and applied action variable.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import plotly.graph_objects as go
from omegaconf import OmegaConf
from plotly.subplots import make_subplots
from wf_gym.policies.policy import create_policy
from wf_gym.util import load_env

from rl.eval.eval_new_domain import EVALUATIONS, STFM, domain_overrides
from rl.eval.eval_util import best_checkpoint
from rl.util import load_policy, load_runner, run_episode_with_years

ACTION_NAMES = ("N applied", "P applied", "K applied", "water applied")
COLORS = {"base": "#1f77b4", "mparams": "#ff7f0e", "both": "#2ca02c"}
LINE_STYLES = {"base": "solid", "mparams": "dash", "both": "dot"}
FORECAST_LINE_STYLES = ("dashdot", "longdash", "dot", "dash", "longdashdot")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot one policy across base, MParams, and MParams+FParams for one year."
    )
    parser.add_argument("--log_dir", required=True, help="Saved training run directory")
    parser.add_argument("--crop_dir", required=True, help="Directory containing wheat and forecast YAML files")
    parser.add_argument("--year", required=True, type=int, help="Single weather year to evaluate")
    parser.add_argument("--checkpoint", help="Checkpoint filename relative to --log_dir")
    parser.add_argument("--output", help="HTML output path")
    parser.add_argument("--fname", default="domain_plot", help="Output filename prefix")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_steps", type=int, default=250)
    parser.add_argument("--rl", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sp", default="reactive_nitrogen", help="Standard-practice policy when --no-rl is used")
    return parser.parse_args()


def _infer_stfm(log_dir: Path) -> str:
    stfm = log_dir.parent.name
    if stfm not in STFM:
        raise ValueError(
            f"Could not infer STFM from {log_dir}; expected the parent directory to be one of {tuple(STFM)}"
        )
    return stfm


def _run_configuration(
    log_dir: Path,
    crop_dir: Path,
    evaluation: str,
    stfm: str,
    args: argparse.Namespace,
    checkpoint: str | None,
) -> tuple[list[str], object, object, object, list[str], object]:
    override = domain_overrides(crop_dir, stfm, evaluation)
    # One environment gives one unaveraged trajectory for the requested year.
    override = OmegaConf.merge(override, OmegaConf.create({"EnvConfig": {"device": args.device}}))
    env, env_cfg = load_env(str(log_dir), 1, override)
    try:
        if args.rl:
            if checkpoint is None:
                raise RuntimeError("An RL checkpoint is required unless --no-rl is specified")
            runner = load_runner(env, str(log_dir / "configs" / "rl_config.yaml"), device=args.device)
            policy = load_policy(runner, str(log_dir / checkpoint), device=args.device)
        else:
            policy = create_policy(args.sp, env, env_cfg)

        if hasattr(policy, "reset"):
            policy.reset()
        rewards, _, actions, observations = run_episode_with_years(
            env, policy, (args.year, args.year), max_steps=args.max_steps
        )
        observation_names = list(env_cfg.WConfig.crop_output) + list(env_cfg.WConfig.weather_output)
        observations = observations[:, 0]
        forecast_values = None
        forecast_names = []
        forecast_cfgs = list((env_cfg.FConfig or {}).values())
        if len(forecast_cfgs) > 1:
            raise NotImplementedError("Plotting supports at most one forecasting model in FConfig")
        if forecast_cfgs:
            fcfg = forecast_cfgs[0]
            forecast_mode = fcfg.obs
            forecast_names = list(fcfg.output_vars)
            forecast_len = int(fcfg.len)
            forecast_start = len(observation_names)
            future_weather = env_cfg.EnvConfig.future_weather
            if future_weather not in (None, "None"):
                forecast_start += (
                    len(env_cfg.WConfig.weather_output) * int(env_cfg.EnvConfig.future_weather_len)
                    if future_weather == "all"
                    else len(env_cfg.WConfig.weather_output)
                )
            forecast_flat = observations[:, forecast_start:]
            if forecast_mode == "all":
                forecast_values = forecast_flat.reshape(len(observations), forecast_len, len(forecast_names))
            elif forecast_mode == "avg":
                forecast_values = forecast_flat.reshape(len(observations), 1, len(forecast_names))
        return (
            observation_names,
            rewards[:, 0],
            actions[:, 0],
            observations[:, : len(observation_names)],
            forecast_names,
            forecast_values,
        )
    finally:
        if hasattr(env, "close"):
            env.close()


def _add_trace(fig, row: int, col: int, name: str, values, steps, showlegend: bool) -> None:
    fig.add_trace(
        go.Scatter(
            x=steps[: len(values)],
            y=values,
            mode="lines",
            name=name,
            legendgroup=name,
            showlegend=showlegend,
            opacity=0.65,
            line={"color": COLORS[name], "dash": LINE_STYLES[name]},
        ),
        row=row,
        col=col,
    )


def _add_forecast_trace(
    fig,
    row: int,
    col: int,
    evaluation: str,
    horizon: int,
    values,
    steps,
) -> None:
    fig.add_trace(
        go.Scatter(
            x=[step + horizon for step in steps],
            y=values,
            mode="lines",
            name=f"{evaluation} STFM +{horizon}d",
            legendgroup=f"{evaluation}-forecast",
            showlegend=True,
            opacity=0.4,
            line={
                "color": COLORS[evaluation],
                "dash": FORECAST_LINE_STYLES[(horizon - 1) % len(FORECAST_LINE_STYLES)],
                "width": 1.5,
            },
        ),
        row=row,
        col=col,
    )


def main() -> None:
    args = parse_args()
    log_dir = Path(args.log_dir)
    crop_dir = Path(args.crop_dir)
    if not log_dir.is_dir():
        raise SystemExit(f"Not a directory: {log_dir}")
    if not crop_dir.is_dir():
        raise SystemExit(f"Not a directory: {crop_dir}")
    missing = [name for name in ("wheat.yaml", *STFM.values()) if not (crop_dir / name).is_file()]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)} in {crop_dir}")

    stfm = _infer_stfm(log_dir)
    checkpoint = None
    if args.rl:
        checkpoint = args.checkpoint or best_checkpoint(str(log_dir))[0]
        print(f"[INFO] Using checkpoint {checkpoint}")

    trajectories = {}
    observation_names = None
    for evaluation in EVALUATIONS:
        print(f"[INFO] Evaluating {evaluation}")
        names, rewards, actions, observations, forecast_names, forecast_values = _run_configuration(
            log_dir, crop_dir, evaluation, stfm, args, checkpoint
        )
        observation_names = names
        trajectories[evaluation] = {
            "reward": rewards,
            "actions": actions,
            "observations": observations,
            "forecast_names": forecast_names,
            "forecast_values": forecast_values,
        }

    wso_index = observation_names.index("WSO")
    print(f"\n=== Year {args.year} statistics ===")
    print("configuration        yield      reward   n_applied   w_applied")
    for evaluation in EVALUATIONS:
        trajectory = trajectories[evaluation]
        max_yield = trajectory["observations"][:, wso_index].max()
        reward = trajectory["reward"].sum()
        n_applied = trajectory["actions"][:, 0].sum()
        w_applied = trajectory["actions"][:, 3].sum()
        print(f"{evaluation:<14} {max_yield:10.2f} {reward:10.2f} {n_applied:11.2f} {w_applied:11.2f}")

    # The left panel uses two columns: reward across the top and a 2x2
    # action grid below it. The right panel is a 4x4 observation grid.
    observation_slots = list(observation_names) + [""] * (12 - len(observation_names))
    forecast_names = next(
        (
            trajectories[evaluation]["forecast_names"]
            for evaluation in EVALUATIONS
            if trajectories[evaluation]["forecast_values"] is not None
        ),
        [],
    )
    forecast_title = f"STFM ROLLOUT ({'/'.join(forecast_names)})" if forecast_names else ""
    specs = [
        [{"type": "xy", "colspan": 2}, None, *([{"type": "xy"}] * 4)],
        [{"type": "xy"}, {"type": "xy"}, *([{"type": "xy"}] * 4)],
        [{"type": "xy"}, {"type": "xy"}, *([{"type": "xy"}] * 4)],
        [None, None, {"type": "xy", "colspan": 4}, None, None, None],
    ]
    subplot_titles = [
        "reward",
        *observation_slots[0:4],
        "N applied",
        "P applied",
        *observation_slots[4:8],
        "K applied",
        "water applied",
        *observation_slots[8:12],
        forecast_title,
    ]
    fig = make_subplots(
        rows=4,
        cols=6,
        specs=specs,
        column_widths=[0.12, 0.12, 0.19, 0.19, 0.19, 0.19],
        shared_xaxes=True,
        horizontal_spacing=0.035,
        vertical_spacing=0.06,
        subplot_titles=subplot_titles,
    )

    # Reward occupies the top-left panel.
    for evaluation in EVALUATIONS:
        values = trajectories[evaluation]["reward"]
        _add_trace(
            fig,
            1,
            1,
            evaluation,
            values,
            list(range(1, len(values) + 1)),
            showlegend=True,
        )

    # Actions occupy the lower-left 2x2 panel.
    for action_index, action_name in enumerate(ACTION_NAMES):
        row = 2 + action_index // 2
        col = 1 + action_index % 2
        for evaluation in EVALUATIONS:
            action_values = trajectories[evaluation]["actions"][:, action_index]
            _add_trace(
                fig,
                row,
                col,
                evaluation,
                action_values,
                list(range(1, len(action_values) + 1)),
                showlegend=False,
            )

    # Observations occupy the right-hand 4x4 panel.
    for observation_index, variable in enumerate(observation_names):
        row = 1 + observation_index // 4
        col = 3 + observation_index % 4
        for evaluation in EVALUATIONS:
            values = trajectories[evaluation]["observations"][:, observation_index]
            _add_trace(
                fig,
                row,
                col,
                evaluation,
                values,
                list(range(1, len(values) + 1)),
                showlegend=False,
            )

    # Forecasts get their own bottom-right panel rather than overlaying the
    # corresponding true observation subplot.
    if forecast_names:
        rollout_row, rollout_col = 4, 3
        for evaluation in EVALUATIONS:
            trajectory = trajectories[evaluation]
            forecast_values = trajectory["forecast_values"]
            steps = list(range(1, len(trajectory["observations"]) + 1))
            for forecast_index, variable in enumerate(forecast_names):
                if variable in observation_names:
                    observation_index = observation_names.index(variable)
                    true_values = trajectory["observations"][:, observation_index]
                    _add_trace(
                        fig,
                        rollout_row,
                        rollout_col,
                        evaluation,
                        true_values,
                        steps,
                        showlegend=True,
                    )
                for horizon_index in range(forecast_values.shape[1]):
                    _add_forecast_trace(
                        fig,
                        rollout_row,
                        rollout_col,
                        evaluation,
                        horizon_index + 1,
                        forecast_values[:, horizon_index, forecast_index],
                        steps,
                    )

    fig.update_layout(
        template="plotly_white",
        height=1100,
        width=1800,
        title=f"Policy evaluation: {log_dir.name}, year {args.year}",
        hovermode="x unified",
    )
    fig.update_xaxes(title_text="growing season day", row=3, col=1)
    fig.update_xaxes(title_text="growing season day", row=4, col=3)
    destination = Path(args.output) if args.output else log_dir / f"{args.fname}_{args.year}.html"
    fig.write_html(destination)
    print(f"[INFO] Wrote {destination}")
    fig.show()


if __name__ == "__main__":
    main()
