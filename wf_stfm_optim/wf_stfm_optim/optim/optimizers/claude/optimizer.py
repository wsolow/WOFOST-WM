"""Weight-space programming: a coding agent (Claude Code) edits the STFM parameters directly.

At each refit the optimizer writes a brief (model source path, parameter table with
bounds and gradients, residual diagnostics, history of earlier refits) to the agent
bridge and blocks. While it waits it scores the agent's candidate edits with the same
objective every optimizer uses (up to ``optim.claude_eval_budget`` candidates). The
agent answers with parameter edits and a rationale.

* ``optim.claude_accept_worse`` (default true): the submission is used even if its loss
  is higher than the incumbent's; false keeps the incumbent in that case. A submission
  whose loss is not finite is never used.
* No answer within ``agent.timeout_s`` (or a failed headless call): ``agent.fallback``
  (``cmaes`` runs CMA-ES from the incumbent; ``none`` keeps the incumbent).

Particles for the particle scores come from the candidates scored during the refit
(``TopKParticles``), padded with jitter around the incumbent when there are too few.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from wf_stfm_optim.claude_bridge import bridge_root, get_bridge
from wf_stfm_optim.claude_bridge.bridge import CLI
from wf_stfm_optim.optim.optimizers.base import Objective, StfmOptimizer, TopKParticles
from wf_stfm_optim.optim.optimizers.claude import diagnostics as dx

_PROMPT = (Path(__file__).parent / "prompt.md").read_text()


class ClaudeWSP(TopKParticles, StfmOptimizer):
    def __init__(self, dim: int, cfg):
        super().__init__(dim, cfg)
        self._evaluated = []
        self.bridge = None
        self.loop = None
        self.theta0 = None
        self.history: list[dict] = []
        self.n_refits = 0
        self._fallback = None
        self._info: dict = {}

    # -- wiring -------------------------------------------------------------------------
    def attach(self, loop) -> None:
        """Called by ``StfmLoop``: bridge directory, agent config, parameter space, dataset."""
        self.loop = loop
        self.space = loop.space
        self.agent = loop.cfg.agent
        self.bridge = get_bridge(bridge_root(loop), loop.cfg.agent)

    def initialize(self, theta0: np.ndarray) -> None:
        super().initialize(theta0)
        self.theta0 = self.theta.copy()

    def fit(self, sim, dataset, init=None):
        self._info = {}
        theta = super().fit(sim, dataset, init)
        self.last_info |= self._info
        return theta

    # -- one refit ----------------------------------------------------------------------
    def _fit(self, objective: Objective, init: np.ndarray):
        if self.bridge is None:
            raise RuntimeError("ClaudeWSP needs a StfmLoop (it calls attach) to know the bridge directory")
        self.n_refits += 1
        self._evaluated = []
        u0 = np.clip(np.asarray(init, dtype=np.float64), 0.0, 1.0)
        cur = dx.detailed(objective, u0[None])
        loss0 = float(cur["loss"][0])
        self._record(u0[None], cur["loss"])
        stale = dx.detailed(objective, self.theta0[None]) if self.theta0 is not None else None
        grad = None
        if self.cfg.claude_gradients:
            try:
                _, g = objective.value_and_grad(u0[None])
                grad = np.nan_to_num(g[0])
            except Exception as exc:  # models without a differentiable replay
                print(f"[AGENT][WARN] No gradients for the brief: {exc}", flush=True)

        brief = self._brief(objective, u0, cur, stale, grad)
        budget = int(self.cfg.claude_eval_budget)
        response = self.bridge.request(
            "refit",
            brief,
            payload={
                "refit": self.n_refits,
                "loss": loss0,
                "current": dict(zip(self.space.labels, dx.raw_values(self.space, u0).tolist())),
                "bounds": {c.label: [c.lo, c.hi] for c in self.space.coords},
            },
            eval_fn=lambda spec: self._eval(objective, u0, loss0, spec),
            eval_budget=budget,
            timeout_s=self.agent.timeout_s,
        )
        outcome = self.bridge.last_outcome
        info = {
            "agent_responded": int(response is not None),
            "agent_evals": int(outcome["evals_used"]),
            "agent_seconds": float(outcome["seconds"]),
            "agent_fallback": 0,
            "agent_accepted": 0,
            "loss_before": loss0,
        }
        edits, notes, rationale = {}, [], ""
        if response is not None:
            edits = {k: float(v) for k, v in (response.get("set") or {}).items()}
            rationale = str(response.get("rationale", ""))
            try:
                u, notes = dx.edits_to_unit(self.space, u0, edits)
            except ValueError as exc:
                print(f"[AGENT][WARN] Invalid submission ({exc}); keeping the current parameters", flush=True)
                notes, u = [f"invalid submission: {exc}"], u0
            sub = dx.detailed(objective, u[None])
            loss = float(sub["loss"][0])
            self._record(u[None], sub["loss"])
            use = np.isfinite(loss) and (self.cfg.claude_accept_worse or loss <= loss0)
            info["agent_accepted"] = int(bool(use))
            best_u, best_f = (u, loss) if use else (u0, loss0)
        elif self.agent.fallback == "cmaes":
            info["agent_fallback"] = 1
            best_u, best_f = self._run_fallback(objective, u0)
        else:
            info["agent_fallback"] = 1
            best_u, best_f = u0, loss0
        info["agent_edits"] = len(edits)
        self._info = info
        self._journal(loss0, best_f, edits, notes, rationale, info)
        self.history.append(
            {
                "refit": self.n_refits,
                "before": loss0,
                "after": best_f,
                "edits": edits,
                "why": rationale,
                "how": self._how(info),
                "clipped": bool(notes),
            }
        )
        return best_u, best_f

    def _eval(self, objective, u0, loss0, spec: dict) -> dict:
        cands = spec.get("candidates") or []
        U, rows = [], []
        for edits in cands:
            u, notes = dx.edits_to_unit(self.space, u0, edits)
            U.append(u)
            rows.append({"edits": edits, "notes": notes})
        res = dx.detailed(objective, np.array(U))
        self._record(np.array(U), res["loss"])
        for r, loss, pv in zip(rows, res["loss"], res["per_var"]):
            r["loss"], r["per_var"] = float(loss), pv.tolist()
        text = dx.eval_text(rows, self.loop.sim.output_vars, loss0)
        return {"results": rows, "current_loss": loss0, "text": f"Current loss {loss0:.5g}\n{text}"}

    def _run_fallback(self, objective, u0):
        from wf_stfm_optim.optim.optimizers.cmaes import CMAES

        if self._fallback is None:
            self._fallback = CMAES(self.dim, self.cfg)
            self._fallback.initialize(u0)
        self._fallback.mean = u0.copy()
        u, f = self._fallback._fit(objective, u0)
        self._record(np.asarray(u)[None], np.array([f]))
        return u, f

    def particles(self, n: int):
        U, w = super().particles(n)
        if len(U) >= n or not self._evaluated:
            return U, w
        # Few candidates were scored: pad with jitter around the incumbent at the lowest weight
        k = n - len(U)
        pad = np.clip(self.theta + 0.05 * self.rng.standard_normal((k, self.dim)), 0.0, 1.0)
        w = np.concatenate([w, np.full(k, w.min())])
        return np.concatenate([U, pad]), w / w.sum()

    # -- text ---------------------------------------------------------------------------
    def _brief(self, objective, u0, cur, stale, grad) -> str:
        loop, sim, data = self.loop, self.loop.sim, objective.data
        V = sim.output_vars
        years = [int(y) for t in loop.dataset.trajs for y in t.years]
        prof = dx.residual_profile(cur["preds"], data, objective.scale)
        accept = (
            "Your submission is used as is, even if its loss is higher than the current one, so check it with `eval`."
            if self.cfg.claude_accept_worse
            else "If your submission's loss is higher than the current one, the current parameters are kept."
        )
        out = [f"# Refit {self.n_refits}: reprogram the STFM parameters", "", _PROMPT.replace("ACCEPT_NOTE", accept)]
        out += [
            "## Data",
            f"- {len(years)} seasons (years {sorted(set(years))}), {int(data['mask'].sum())} sampled days in total",
            f"- STFM `{sim.model_name}`; inputs {sim.input_vars}; outputs {V}",
            f"- Model source: {dx.model_source(sim) or 'not found (search wf_engine/models for ' + sim.model_name + ')'}",
            "",
            "## Current fit",
            f"- loss {cur['loss'][0]:.5g}; rmse "
            + ", ".join(f"{v} {np.sqrt(x):.4g}" for v, x in zip(V, cur["per_var"][0])),
        ]
        if stale is not None:
            out.append(f"- loss with the stale (trained) parameters on the same data: {stale['loss'][0]:.5g}")
        out += ["", "Residual (prediction - sample) / range, by part of the season (mean, rmse):", ""]
        out.append("| days | samples | " + " | ".join(f"mean {v} | rmse {v}" for v in V) + " |")
        out.append("|" + "---|" * (2 + 2 * len(V)))
        for r in prof:
            cells = " | ".join(f"{dx._fmt(m)} | {dx._fmt(s)}" for m, s in zip(r["mean"], r["rmse"]))
            out.append(f"| {r['days']} | {r['n']} | {cells} |")
        per_season = cur["per_season"][0]
        n_obs = data["mask"].sum(0).cpu().numpy()
        worst = [i for i in np.argsort(-np.nan_to_num(per_season, nan=np.inf)) if n_obs[i] > 0][:8]
        out += [
            "",
            "Worst seasons (loss, samples): "
            + ", ".join(f"{years[i] if i < len(years) else i} ({per_season[i]:.4g}, {int(n_obs[i])})" for i in worst),
        ]
        out += ["", "## Parameters (raw units)", "", dx.param_table(self.space, self.theta0, u0, grad), ""]
        if self.history:
            out += [
                "## Earlier refits (all of them, oldest first)",
                "",
                "Losses are on the data each refit had; edits are the values submitted. This list is",
                "the memory of earlier refits: check it before retrying an idea.",
                "",
                *self._history_lines(),
                "",
            ]
        b = self.bridge.root
        out += [
            "## Commands",
            f"- Score edits: `{CLI} eval --bridge {b} --set LABEL=VALUE [LABEL=VALUE ...]`",
            f"  or several candidates: `{CLI} eval --bridge {b} --file cands.json` "
            "(JSON list of {label: value} dicts; write the file inside the bridge directory)",
            f"- Eval budget: {int(self.cfg.claude_eval_budget)} candidates for this refit",
            f'- Answer: `{CLI} submit --bridge {b} --set LABEL=VALUE ... --rationale "..."` '
            "(no --set keeps the current parameters)",
        ]
        return "\n".join(out) + "\n"

    def _how(self, info) -> str:
        if info["agent_responded"]:
            return "agent" if info["agent_accepted"] else "agent, rejected"
        return "fallback " + self.agent.fallback if info["agent_fallback"] else "no answer"

    HISTORY_WHY_CHARS = 150

    def _history_lines(self) -> list[str]:
        """One compact line per earlier refit, so a fresh session sees the whole history."""
        lines = []
        for h in self.history:
            if h["how"].startswith("fallback"):
                what = "params changed by the fallback optimizer, not by you"
            else:
                what = "edits " + (", ".join(f"{k}={v:g}" for k, v in h["edits"].items()) or "none")
                what = what[:200] + (" (some clipped to bounds)" if h["clipped"] else "")
            why = " ".join(h["why"].split())
            if len(why) > self.HISTORY_WHY_CHARS:
                why = why[: self.HISTORY_WHY_CHARS - 3] + "..."
            lines.append(
                f"- refit {h['refit']} [{h['how']}]: {h['before']:.4g} -> {h['after']:.4g}; {what}"
                + (f"; why: {why}" if why else "")
            )
        return lines

    def _journal(self, before, after, edits, notes, rationale, info) -> None:
        how = self._how(info)
        edits_s = ", ".join(f"{k}={v:g}" for k, v in edits.items()) or "none"
        self.bridge.journal(
            f"## {time.strftime('%H:%M:%S')} refit {self.n_refits} ({how})\n"
            f"- loss {before:.5g} -> {after:.5g}; accepted {bool(info['agent_accepted'])}; "
            f"evals {info['agent_evals']}\n- edits: {edits_s}"
            + (f" ({'; '.join(notes)})" if notes else "")
            + (f"\n- rationale: {rationale}" if rationale else "")
        )
