"""A coding agent (Claude Code) decides when to sample, through the file bridge.

Two modes (``sampler.claude_mode``):

* ``window``: every ``sampler.claude_window`` days the agent sees the recent days (weather,
  the true model's STFM inputs, the policy STFM's predictions, the configured score,
  earlier samples) and commits to which days of the coming window to sample.
* ``rule``: before each season the agent writes a Python rule ``decide(f, state) -> bool``
  (``claude_bridge.rules``), which then runs causally every day with no agent calls. The
  agent sees last season's rule, its samples, the refit results, and can backtest a new
  rule on last season's recorded days.

The configured ``sampler.score`` is computed every day and shown to the agent (window)
or passed to the rule (``f["score"]``). The budget is enforced as for every sampler.
Without an answer (``agent.sample_timeout_s``) a window falls back to random allocation;
a missing rule keeps last season's rule, or random allocation in the first season.
Randomness uses private generators, so the global RNG stream is untouched.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from wf_stfm_optim.claude_bridge import bridge_root, get_bridge
from wf_stfm_optim.claude_bridge.bridge import CLI
from wf_stfm_optim.claude_bridge.rules import FEATURE_DOC, load_rule, run_day, season_features
from wf_stfm_optim.samplers.allocators import RandomAllocator
from wf_stfm_optim.samplers.base import Allocator, DayContext, Sampler, Score, SeasonContext
from wf_stfm_optim.samplers.claude import context

_HERE = Path(__file__).parent
_PROMPT_WINDOW = (_HERE / "prompt_window.md").read_text()
_PROMPT_RULE = (_HERE / "prompt_rule.md").read_text()


class ClaudeAllocator(Allocator):
    """Placeholder: ``ClaudeSampler.decide`` makes the decisions (it needs the day context)."""

    def decide(self, day, score, budget_left, days_left):
        raise RuntimeError("ClaudeAllocator is driven by ClaudeSampler")


class ClaudeSampler(Sampler):
    def __init__(self, score: Score, cfg):
        super().__init__(score, ClaudeAllocator(), cfg.budget)
        if cfg.claude_mode not in ("window", "rule"):
            raise ValueError(f"Unknown sampler.claude_mode {cfg.claude_mode!r}; choose window | rule")
        self.cfg = cfg
        self.mode = cfg.claude_mode
        self.window = max(1, int(cfg.claude_window))
        self.score_name = cfg.score
        self.fallback = RandomAllocator(cfg.seed)
        self.bridge = None
        self.loop = None
        self.episode = 0
        self.rule_source = None
        self.prev_records = None
        self.episodes: list[dict] = []  # per-season summary shown in later briefs

    def attach(self, loop) -> None:
        self.loop = loop
        self.agent = loop.cfg.agent
        self.bridge = get_bridge(bridge_root(loop), loop.cfg.agent)
        self.weather_vars = list(loop.online.weather_vars)

    # -- season -------------------------------------------------------------------------
    def reset(self, season: SeasonContext) -> None:
        if self.bridge is None:
            raise RuntimeError("ClaudeSampler needs a StfmLoop (it calls attach) to know the bridge directory")
        super().reset(season)
        self.fallback.reset(season, self.budget)
        if self.episode > 0:
            self._close_season()
        self.episode += 1
        E = season.num_envs
        self.records = [[] for _ in range(E)]
        self.samples = [[] for _ in range(E)]
        self.planned = [set() for _ in range(E)]
        self.window_fallback = False
        self.season_fallback = False
        self.stats = {"requests": 0, "fallbacks": 0, "rule_errors": 0}
        self.rule_states = [{} for _ in range(E)]
        self.decide_fn = None
        if self.mode == "rule":
            self._request_rule()

    def _close_season(self) -> None:
        """Summarize the season that just ended (its trajectory is the dataset's last batch)."""
        if not self.records or not self.records[0]:
            return
        truth = None
        ds = self.loop.dataset if self.loop is not None else None
        if ds is not None and len(ds) and ds.trajs[-1].num_days == len(self.records[0]):
            truth = ds.trajs[-1].truth()  # (D, E, V)
        if truth is not None:
            V = self.season.output_vars
            for e, recs in enumerate(self.records):
                for d, r in enumerate(recs):
                    r["truth"] = {k: float(f"{truth[d, e, i]:.5g}") for i, k in enumerate(V)}
        info = self.loop.optimizer.last_info if self.loop is not None else {}
        self.episodes.append(
            {
                "season": self.episode,
                "years": [r[0]["date"][:4] for r in self.records],
                "sample_days": [[s["day"] for s in ss] for ss in self.samples],
                "refit_loss": info.get("loss"),
                "refit_loss_before": info.get("loss_before"),
                **self.stats,
            }
        )
        self.prev_records = self.records
        with open(self.bridge.root / "sampler_log.jsonl", "a") as f:
            f.write(json.dumps(self.episodes[-1]) + "\n")

    def history_lines(self) -> list[str]:
        if not self.episodes:
            return ["- earlier seasons: none (this is the first)"]
        out = ["- earlier seasons (sample days per env; refit loss on all data after that season):"]
        for h in self.episodes[-6:]:
            loss = h["refit_loss"]
            before = h.get("refit_loss_before")
            fit = (
                f"{before:.4g} -> {loss:.4g}"
                if before is not None and loss is not None
                else (f"{loss:.4g}" if loss is not None else "n/a")
            )
            out.append(f"  - season {h['season']} {h['years']}: days {h['sample_days']}; refit loss {fit}")
        return out

    # -- daily ----------------------------------------------------------------------------
    def decide(self, day: DayContext) -> torch.Tensor:
        score = self.score(day)
        base = self.season.base_env
        pred = base.forecast_models[self.season.forecast_name].get_output(self.season.output_vars)
        recs = context.day_records(
            day, score, self.weather_vars, self.season.input_vars, self.season.output_vars, pred, self.season.num_days
        )
        for e, r in enumerate(recs):
            self.records[e].append(r)
        days_left = max(self.season.num_days - day.day, 1)
        has_budget = self.budget_left > 0
        E = self.season.num_envs

        if self.mode == "window":
            if (day.day % self.window == 0 or not self.records[0][:-1]) and bool(has_budget.any()):
                self._request_window(day)  # no request once every env's budget is spent
            if self.window_fallback:
                want = self.fallback.decide(day.day, score, self.budget_left, days_left).cpu().numpy()
            else:
                want = np.array([day.day in self.planned[e] for e in range(E)])
        elif self.season_fallback or self.decide_fn is None:
            want = self.fallback.decide(day.day, score, self.budget_left, days_left).cpu().numpy()
        else:
            want = np.zeros(E, dtype=bool)
            for e in range(E):
                if not bool(has_budget[e]):
                    continue
                f = season_features(recs[e], self.budget, int(self.budget_left[e]), self.samples[e])
                want[e], err = run_day(self.decide_fn, f, self.rule_states[e])
                if err:
                    self.stats["rule_errors"] += 1
                    if self.stats["rule_errors"] == 1 or self.stats["rule_errors"] == self.cfg.claude_max_rule_errors:
                        print(f"[AGENT][WARN] Rule error on day {day.day}: {err}", flush=True)
            if self.stats["rule_errors"] >= self.cfg.claude_max_rule_errors:
                print("[AGENT][WARN] Too many rule errors; random sampling for the rest of the season", flush=True)
                self.season_fallback = True
                self.stats["fallbacks"] += 1

        mask = torch.as_tensor(want, dtype=torch.bool, device=self.budget_left.device) & has_budget
        self.budget_left = self.budget_left - mask.to(self.budget_left.dtype)
        return mask

    def observe(self, day: DayContext, mask: torch.Tensor, values: torch.Tensor) -> None:
        super().observe(day, mask, values)
        vals = values.detach().cpu().numpy()
        V = self.season.output_vars
        for e in torch.nonzero(mask).flatten().tolist():
            rec = self.records[e][-1]
            obs = {k: float(f"{vals[e, i]:.5g}") for i, k in enumerate(V)}
            rec["observed"] = obs
            self.samples[e].append({"day": rec["day"], "observed": obs, "predicted": dict(rec["stfm"])})

    # -- agent requests -----------------------------------------------------------------
    def _request_window(self, day: DayContext) -> None:
        self.stats["requests"] += 1
        brief = context.window_brief(
            _PROMPT_WINDOW,
            self,
            day,
            self.records,
            self.samples,
            self.budget_left.cpu().numpy(),
            self.window,
            CLI,
            self.bridge.root,
        )
        resp = self.bridge.request(
            "sample_window",
            brief,
            payload={"season": self.episode, "day": int(day.day), "window": self.window},
            timeout_s=self.agent.sample_timeout_s,
        )
        E = self.season.num_envs
        self.planned = [set() for _ in range(E)]
        self.window_fallback = resp is None
        if resp is None:
            self.stats["fallbacks"] += 1
            self.bridge.journal(f"- season {self.episode} day {day.day}: no answer, random sampling this window")
            return
        days = resp.get("days") or []
        per_env = {str(e): days for e in range(E)} if isinstance(days, list) else days
        for e in range(E):
            for off in per_env.get(str(e), []) or []:
                off = int(off)
                if 0 <= off < self.window:
                    self.planned[e].add(int(day.day) + off)
        chosen = {e: sorted(self.planned[e]) for e in range(E)}
        why = str(resp.get("rationale", ""))[:300]
        self.bridge.journal(
            f"- season {self.episode} day {day.day}: sample days {chosen}" + (f"; {why}" if why else "")
        )

    def _request_rule(self) -> None:
        self.stats["requests"] += 1
        files = {}
        if self.prev_records:
            files["features.json"] = {"budget": self.budget, "envs": self.prev_records}
        brief = context.rule_brief(_PROMPT_RULE, FEATURE_DOC, self, CLI, self.bridge.root, bool(files))
        t0 = time.time()
        resp = self.bridge.request(
            "sample_rule", brief, payload={"season": self.episode}, timeout_s=self.agent.sample_timeout_s, files=files
        )
        source = resp.get("source") if resp else None
        if source:
            try:
                self.decide_fn = load_rule(source)
                self.rule_source = source
                why = str(resp.get("rationale", ""))[:500]
                self.bridge.journal(
                    f"## season {self.episode} rule ({len(source.splitlines())} lines, {time.time() - t0:.0f}s)\n"
                    + (f"- rationale: {why}\n" if why else "")
                    + "```python\n"
                    + source.rstrip()
                    + "\n```"
                )
                (self.bridge.root / f"rule_used_s{self.episode}.py").write_text(source)
                return
            except ValueError as exc:
                print(f"[AGENT][WARN] Submitted rule rejected: {exc}", flush=True)
        if self.rule_source:  # keep last season's rule
            self.decide_fn = load_rule(self.rule_source)
            self.bridge.journal(f"- season {self.episode}: no valid rule submitted; reusing last season's rule")
        else:
            self.season_fallback = True
            self.bridge.journal(f"- season {self.episode}: no valid rule submitted; random sampling this season")
        self.stats["fallbacks"] += 1
