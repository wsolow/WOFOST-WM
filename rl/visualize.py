import argparse
import math

import numpy as np
import plotly.graph_objects as go
import tyro
from omegaconf import OmegaConf
from plotly.subplots import make_subplots
from wf_gym.util import Config, load_env

from rl.util import load_policy, load_runner, run_episode

ACTION_LABELS = ["Nitrogen (N)", "Phosphorus (P)", "Potassium (K)", "Water"]

# Common rsl_rl scalar tags from tensorboard
DEFAULT_TB_TAGS = [
    "Train/mean_reward",
    "Train/mean_episode_length",
    "Loss/value_function",
    "Loss/surrogate",
    "Loss/learning_rate",
    "Perf/collection time",
    "Perf/learning_time",
    "Perf/total_fps",
]

_COLOR_CYCLE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]


def _moving_average(values, window: int):
    """
    Simple trailing moving average with min_periods=1 (so the smoothed line is
    defined from the first point, using whatever history is available at the
    start rather than being NaN for the first `window` steps).
    """
    values = np.asarray(values, dtype=float)
    if window <= 1 or len(values) == 0:
        return values.copy()

    cumsum = np.cumsum(np.insert(values, 0, 0.0))
    result = np.empty_like(values)
    for i in range(len(values)):
        start = max(0, i - window + 1)
        result[i] = (cumsum[i + 1] - cumsum[start]) / (i + 1 - start)
    return result


def _nanmean_per_step(all_episode_series):
    """
    Stack a list of 1D per-episode arrays (possibly different lengths) into a
    (n_episodes, max_len) array padded with NaN, and return (mean, std, max_len).
    """
    n_episodes = len(all_episode_series)
    max_len = max((len(s) for s in all_episode_series), default=0)
    padded = np.full((n_episodes, max_len), np.nan)
    for i, s in enumerate(all_episode_series):
        s = np.asarray(s, dtype=float)
        padded[i, : len(s)] = s
    mean = np.nanmean(padded, axis=0)
    std = np.nanstd(padded, axis=0)
    return mean, std, max_len


def plot_rewards(all_episode_rewards, show: bool = True):
    """
    Plot per-step reward, cumulative reward, and per-episode totals using Plotly.

    Uses subplots so a single call to fig.show() pops up one interactive window
    (opens in your default browser, or inline if run in a notebook).
    """
    from plotly.subplots import make_subplots

    totals = [rewards.sum(axis=0).mean(axis=-1) if len(rewards) else 0.0 for rewards in all_episode_rewards]
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            "Per-step reward",
            "Cumulative reward",
            "Total reward per episode",
        ),
    )

    for i, rewards in enumerate(all_episode_rewards):
        steps = np.arange(len(rewards))
        fig.add_trace(
            go.Scatter(x=steps, y=rewards.mean(axis=1), mode="lines", name=f"episode {i}", legendgroup=f"ep{i}"),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=np.cumsum(rewards.mean(axis=1)),
                mode="lines",
                name=f"episode {i}",
                legendgroup=f"ep{i}",
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    fig.add_trace(
        go.Bar(x=[f"ep {i}" for i in range(len(totals))], y=totals, showlegend=False),
        row=1,
        col=3,
    )

    fig.update_xaxes(title_text="Step", row=1, col=1)
    fig.update_yaxes(title_text="Reward", row=1, col=1)
    fig.update_xaxes(title_text="Step", row=1, col=2)
    fig.update_yaxes(title_text="Cumulative reward", row=1, col=2)
    fig.update_xaxes(title_text="Episode", row=1, col=3)
    fig.update_yaxes(title_text="Total reward", row=1, col=3)

    fig.update_layout(
        title="Evaluation rewards",
        template="plotly_white",
        legend_title="Episode",
    )

    if show:
        fig.show()  # opens an interactive window (browser tab, or inline in notebooks)

    for i, t in enumerate(totals):
        print(f"Episode {i}: total reward = {float(t.sum()):.2f}, length = {len(all_episode_rewards[i])}")


def plot_actions(all_episode_actions, show: bool = True):
    """
    Plot N/P/K/water application amounts (kg/ha) across evaluation episodes.

    all_episode_actions: list of np.ndarray, each of shape (T_i, 4), one per episode.

    Produces two subplots:
      1. Average amount of each input applied at each time step (averaged across
         episodes; episodes shorter than the max length are excluded from the
         average at the steps beyond their length).
      2. Average amount of each input applied per episode (i.e. each episode's
         mean applied per time step), shown as a grouped bar chart.
    """
    from plotly.subplots import make_subplots

    n_episodes = len(all_episode_actions)
    max_len = max((a.shape[0] for a in all_episode_actions), default=0)

    padded = np.full((n_episodes, max_len, 4), np.nan)
    for i, a in enumerate(all_episode_actions):
        padded[i, : a.shape[0], :] = a.mean(axis=1)
    per_step_avg = np.nanmean(padded, axis=0)

    # Per-episode average applied (mean over time steps within each episode)
    per_episode_avg = np.array([a.mean(axis=1).sum(axis=0) if len(a) else np.zeros(4) for a in all_episode_actions])

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Average amount applied per time step (across episodes)",
            "Average amount applied per episode",
        ),
    )

    steps = np.arange(max_len)
    episode_labels = [f"ep {i}" for i in range(n_episodes)]

    for j, label in enumerate(ACTION_LABELS):
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=per_step_avg[:, j],
                mode="lines",
                name=label,
                legendgroup=label,
                line={"color": _COLOR_CYCLE[j]},
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=episode_labels,
                y=per_episode_avg[:, j],
                name=label,
                legendgroup=label,
                showlegend=False,
                marker={"color": _COLOR_CYCLE[j]},
            ),
            row=1,
            col=2,
        )

    fig.update_xaxes(title_text="Step", row=1, col=1)
    fig.update_yaxes(title_text="Avg amount applied (kg/ha)", row=1, col=1)
    fig.update_xaxes(title_text="Episode", row=1, col=2)
    fig.update_yaxes(title_text="Avg amount applied (kg/ha)", row=1, col=2)

    fig.update_layout(
        title="Evaluation actions (N, P, K, water)",
        template="plotly_white",
        legend_title="Input",
        barmode="group",
    )

    if show:
        fig.show()


def plot_observations(all_episode_observations, labels, show: bool = True, n_cols: int = 2):
    """
    Plot WSO observations, one subplot per observation variable.
    """
    n_episodes = len(all_episode_observations)
    max_len = max((a.shape[0] for a in all_episode_observations), default=0)
    max_obs = max((a.shape[-1] for a in all_episode_observations), default=0)

    padded = np.full((n_episodes, max_len, max_obs), np.nan)
    for i, a in enumerate(all_episode_observations):
        padded[i, : a.shape[0], :] = a.mean(axis=1)
    per_step_avg = np.nanmean(padded, axis=0)

    n_plots = len(labels)
    n_cols = max(1, min(n_cols, n_plots))
    n_rows = math.ceil(n_plots / n_cols)

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=list(labels),
        shared_xaxes=False,
    )

    steps = np.arange(max_len)
    for j, label in enumerate(labels):
        row, col = divmod(j, n_cols)
        row, col = row + 1, col + 1  # plotly subplots are 1-indexed

        fig.add_trace(
            go.Scatter(x=steps, y=per_step_avg[:, j], mode="lines", name=label),
            row=row,
            col=col,
        )
        fig.update_xaxes(title_text="Step", row=row, col=col)
        fig.update_yaxes(title_text="Avg value", row=row, col=col)

    fig.update_layout(
        title="Average observations across all episodes",
        template="plotly_white",
        showlegend=False,  # each subplot is already titled with its label
        height=300 * n_rows,
    )

    if show:
        fig.show()

    return fig


def plot_tensorboard_logs(
    log_dir: str,
    tags: list | None = None,
    smoothing_window: int = 10,
    show: bool = True,
):
    """
    Open a tensorboard event log directory (as written by OnPolicyRunner during
    training) and plot the scalar metrics it contains (episode reward, losses,
    learning rate, etc.) with Plotly, one subplot per tag. Each subplot overlays
    the raw curve with a smoothed (trailing moving-average) curve over
    `smoothing_window` iterations.

    log_dir: directory passed as `log_dir` to OnPolicyRunner during training
             (e.g. "test" in your training script) - this is where the
             tensorboard event files live.
    tags: list of scalar tag names to plot. If None, tries DEFAULT_TB_TAGS
          first and falls back to every scalar tag found in the log if none
          of those are present.
    smoothing_window: number of iterations to average over for the smoothed line.
    """
    from plotly.subplots import make_subplots
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(log_dir)
    ea.Reload()
    available_tags = ea.Tags().get("scalars", [])

    if not available_tags:
        raise ValueError(f"No scalar tags found under log_dir={log_dir!r}. Is this a valid tensorboard log dir?")

    if tags is None:
        tags = [t for t in DEFAULT_TB_TAGS if t in available_tags]
        if not tags:
            tags = available_tags
    else:
        missing = [t for t in tags if t not in available_tags]
        if missing:
            print(f"Warning: requested tags not found in log: {missing}")
        tags = [t for t in tags if t in available_tags]

    if not tags:
        raise ValueError(f"None of the requested tags were found. Available tags: {available_tags}")

    n = len(tags)
    cols = min(3, n)
    rows = math.ceil(n / cols)
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=tags)

    for i, tag in enumerate(tags):
        events = ea.Scalars(tag)
        steps = [e.step for e in events]
        values = [e.value for e in events]
        smoothed = _moving_average(values, smoothing_window)
        row, col = i // cols + 1, i % cols + 1

        fig.add_trace(
            go.Scatter(
                x=steps,
                y=values,
                mode="lines",
                name=f"{tag} (raw)",
                line={"width": 1},
                opacity=0.35,
                legendgroup=tag,
            ),
            row=row,
            col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=smoothed,
                mode="lines",
                name=f"{tag} (smoothed, k={smoothing_window})",
                line={"width": 2.5},
                legendgroup=tag,
            ),
            row=row,
            col=col,
        )
        fig.update_xaxes(title_text="Iteration", row=row, col=col)
        fig.update_yaxes(title_text="Value", row=row, col=col)

    fig.update_layout(
        title=f"Training metrics: {log_dir} (raw + smoothed, window={smoothing_window})",
        template="plotly_white",
        height=350 * rows,
    )

    if show:
        fig.show()


def plot_fertigation_actions(
    all_episode_actions,
    action_labels=ACTION_LABELS,
    show_episode_std: bool = True,
    show: bool = True,
):
    """
    Plot N, P, K, and Water application amounts (kg/ha) at each time step, all
    on a single Plotly figure (one line per input), averaged across episodes.

    all_episode_actions: list of np.ndarray, each of shape (T_i, 4) — same
        format as in plot_actions(). If an episode's actions have an extra
        sub-step axis (T_i, n_substeps, 4), it is averaged over that axis first.
    action_labels: names for the 4 action channels, in column order.
    show_episode_std: if True, draw a shaded band of +/-1 std across episodes
        around each mean line.
    """
    # Reduce (T, n_substeps, 4) -> (T, 4) if a sub-step axis is present.
    cleaned = []
    for a in all_episode_actions:
        a = np.asarray(a, dtype=float)
        if a.ndim == 3:
            a = a.mean(axis=1)
        cleaned.append(a)

    n_channels = cleaned[0].shape[-1] if cleaned and cleaned[0].size else len(action_labels)

    fig = go.Figure()
    for j in range(n_channels):
        label = action_labels[j] if j < len(action_labels) else f"action_{j}"
        per_episode_channel = [a[:, j] for a in cleaned if len(a)]
        mean, std, max_len = _nanmean_per_step(per_episode_channel)
        steps = np.arange(max_len)
        color = _COLOR_CYCLE[j % len(_COLOR_CYCLE)]

        if show_episode_std:
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([steps, steps[::-1]]),
                    y=np.concatenate([mean + std, (mean - std)[::-1]]),
                    fill="toself",
                    fillcolor=color,
                    opacity=0.15,
                    line={"width": 0},
                    hoverinfo="skip",
                    showlegend=False,
                    legendgroup=label,
                )
            )
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=mean,
                mode="lines",
                name=label,
                line={"color": color, "width": 2},
                legendgroup=label,
            )
        )

    fig.update_layout(
        title="Fertilization & irrigation actions per step (mean across episodes)",
        template="plotly_white",
        xaxis_title="Step",
        yaxis_title="Amount applied (kg/ha, or mm for water)",
        legend_title="Input",
    )

    if show:
        fig.show()
    return fig


def plot_outputs(
    all_episode_outputs,
    show_episode_std: bool = False,
    show: bool = True,
):
    """
    Plot several crop-model output/observation variables (e.g. WSO, TOTN, TEMP,
    ...) over time steps, each variable in its own subplot (stacked vertically,
    shared x-axis) so variables with very different units/scales stay readable.

    all_episode_outputs: dict mapping variable name -> list of per-episode 1D
        arrays, e.g.:
            {
              "WSO":  [ep0_wso, ep1_wso, ...],   # storage organ weight (kg/ha)
              "TOTN": [ep0_totn, ep1_totn, ...], # total N uptake (kg/ha)
              "TEMP": [ep0_temp, ep1_temp, ...], # temperature (deg C)
              ...
            }
        Episodes may have different lengths; shorter ones are NaN-padded when
        averaging so they don't drag down the mean at later steps.
    show_episode_std: if True, draw a +/-1 std band (in that variable's own
        color) around each mean line.
    """
    var_names = list(all_episode_outputs.keys())
    if not var_names:
        raise ValueError("all_episode_outputs is empty — nothing to plot.")

    n_vars = len(var_names)

    fig = make_subplots(
        rows=n_vars,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=min(0.08, 0.6 / n_vars),
        subplot_titles=var_names,
    )

    for idx, name in enumerate(var_names):
        row = idx + 1
        mean, std, max_len = _nanmean_per_step(all_episode_outputs[name])
        steps = np.arange(max_len)
        color = _COLOR_CYCLE[idx % len(_COLOR_CYCLE)]

        if show_episode_std:
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([steps, steps[::-1]]),
                    y=np.concatenate([mean + std, (mean - std)[::-1]]),
                    fill="toself",
                    fillcolor=color,
                    opacity=0.12,
                    line={"width": 0},
                    hoverinfo="skip",
                    showlegend=False,
                    legendgroup=name,
                ),
                row=row,
                col=1,
            )

        fig.add_trace(
            go.Scatter(
                x=steps,
                y=mean,
                mode="lines",
                name=name,
                line={"color": color, "width": 2},
                legendgroup=name,
                showlegend=False,
            ),
            row=row,
            col=1,
        )

        fig.update_yaxes(
            title={"text": name, "font": {"color": color}},
            tickfont={"color": color},
            row=row,
            col=1,
        )

    fig.update_xaxes(title_text="Step", row=n_vars, col=1)

    fig.update_layout(
        title="Crop model outputs per step (mean across episodes)",
        template="plotly_white",
        height=max(250, 220 * n_vars),
        showlegend=False,
    )

    if show:
        fig.show()
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained RSL-RL agent.")
    parser.add_argument("--env_config", type=str, default="env_config.yaml", help="Path to the env OmegaConf config")
    parser.add_argument("--rl_config", type=str, default="rl_config.yaml", help="Path to the rsl_rl train_cfg yaml.")
    parser.add_argument("--log_dir", type=str, required=True, help="Path to the log directory")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to the trained model checkpoint")
    parser.add_argument("--num_episodes", type=int, default=5)
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--device", type=str, default="cuda")
    args, remaining = parser.parse_known_args()
    override_config = OmegaConf.create(tyro.cli(Config, args=remaining))
    env, cfg = load_env(args.log_dir, 1, override_config)

    runner = load_runner(env, f"{args.log_dir}/configs/{args.rl_config}", device=args.device)
    policy = load_policy(runner, f"{args.log_dir}/{args.checkpoint}", device=args.device)

    rewards, length, actions, observations = run_episode(env, policy, args.device, max_steps=args.max_steps)
    plot_fertigation_actions([actions], show=True)

    all_outputs = {
        "WSO": [observations[:, :, 0].mean(axis=1)],
        "NAVAIL": [observations[:, :, 1].mean(axis=1)],
        "DVS": [observations[:, :, 3].mean(axis=1)],
    }
    plot_outputs(all_outputs, show=True)
