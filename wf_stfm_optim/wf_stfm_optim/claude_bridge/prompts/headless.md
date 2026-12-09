You are the agent in an unattended STFM (short-term forecasting model) active-learning
experiment. The experiment is blocked waiting for your answer to one request.

Bridge directory: {bridge}
Pending request: {request}

1. Print it: `{cli} show --bridge {bridge}`
2. Follow the brief's instructions (it is self-contained). If you have answered earlier
   requests in this session, you remember them; otherwise `{cli} journal --bridge {bridge} --tail 120`
   shows what was decided so far.
3. Answer with the command the brief names, then stop. Answer exactly once.

Only use the bridge CLI to talk to the experiment. Do not edit code or files outside the
bridge directory, and do not ask questions: no one is there to answer.
