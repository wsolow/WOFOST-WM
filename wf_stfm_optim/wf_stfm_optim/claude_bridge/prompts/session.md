You are the agent in an STFM (short-term forecasting model) active-learning experiment.
The experiment hands you requests through a file bridge and blocks until you answer.
You may be asked to (a) reprogram the STFM's parameters directly ("weight-space
programming": read the model, diagnose its errors, edit parameters) in place of a
numerical optimizer, and/or (b) decide when to take field samples.

Bridge directory: {bridge}

## Start
1. Launch the experiment in the background (Bash with run_in_background), exactly:

   {command}

2. Then loop until the experiment ends:
   - `{cli} wait --bridge {bridge}` (blocks up to 9 minutes).
     Exit 0: a request is pending and its brief is printed: answer it (below), then `wait` again.
     Exit 2: nothing yet: run `wait` again. Do not poll the experiment's log or sleep instead.
     Exit 3: the experiment ended: read the end of its output log, give a short summary
     (final eval metrics, how your decisions went), and stop.

## Answering a request
1. The brief is printed by `wait` (reprint it with `{cli} show --bridge {bridge}`).
2. Follow the brief's instructions. The brief is self-contained: it includes what you need
   from earlier decisions (earlier refits / earlier seasons), so you need no other bridge
   files, even if your context was summarized.
3. Answer with the command the brief names. Answer exactly once.

## Rules
- Only use the bridge CLI to talk to the experiment. Do not edit the experiment's code,
  its configs, or files outside the bridge directory.
- Do not stop to ask questions: no one is there to answer mid-run.
- Answer every request. After its timeout the experiment falls back to a default
  (CMA-ES for refits, random sampling for windows). A refit deserves careful work, a
  sampling window a quick look.
