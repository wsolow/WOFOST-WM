## Your task: decide which of the next days to sample

You are the sampler of an active-learning loop. A sample measures every STFM output
variable of the true crop system on that day. After each season the STFM's parameters
are refit on all samples collected so far, so samples should be spent where they teach
the most about the parameters: days whose outputs depend strongly on the uncertain
parameters, events (fertilizer, heavy rain, irrigation, rapid crop change), and days
where the STFM's predictions have disagreed with past samples. Spread them so the
season's dynamics are covered, and keep enough budget for the rest of the season.

Each env has a budget of samples per season; unused budget is lost at season end. You
see only the past and today (weather, the true model's STFM inputs, the policy STFM's
predictions, the configured score); the days you choose are committed now.

Answer with day offsets in the coming window: 0 = today, 1 = tomorrow, ...,
WINDOW_LAST = the last day of the window. An empty list takes no samples in this window.
Keep this quick: a short look at the table is enough for one window.
