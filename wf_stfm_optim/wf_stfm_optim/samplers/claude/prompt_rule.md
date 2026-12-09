## Your task: write this season's sampling rule (a small Python function)

You are the sampler of an active-learning loop. A sample measures every STFM output
variable of the true crop system on that day. After each season the STFM's parameters
are refit on all samples collected so far, so samples should be spent where they teach
the most about the parameters: days whose outputs depend strongly on the uncertain
parameters, events (fertilizer, heavy rain, irrigation, rapid crop change), and days
where the STFM's predictions disagree with samples. Unused budget is lost at season end.

Write a rule file defining `decide(f, state) -> bool`. It runs once per env per day,
causally (it only sees the past and today); True requests a sample (the budget is
enforced for you). `state` is a dict private to the env for the whole season; use it
for running statistics. Imports: only math, statistics, numpy. Keep it simple and
robust: missing data or exceptions mean no sample that day.

Features `f`:

FEATURE_DOC
Example (pace the budget, sample after big rain or fertilizer, otherwise at a fixed gap):

```python
def decide(f, state):
    if f["budget_left"] <= 0:
        return False
    gap = max(1, f["days_left"] // max(f["budget_left"], 1))
    last = f["last_sample"]["day"] if f["last_sample"] else -10**6
    event = (f["applied"] is not None and any(a > 0 for a in f["applied"])) or f["weather"].get("RAIN", 0) > 1.0
    return (event and f["day"] - last >= 3) or f["day"] - last >= gap
```

Improve on what happened in earlier seasons (below). Write the file inside the bridge
directory, check it with `backtest` on last season's recorded features, then submit it.
