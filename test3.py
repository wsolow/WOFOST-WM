import time

import numpy as np
import plotly.express as px
import torch
from omegaconf import OmegaConf

from wf_gym import create_wf_env


def main():

    config = OmegaConf.load("_config/_train_config/wofost.yaml")
    env = create_wf_env("wf-v0", config)
    dates = np.tile(np.asarray("2023-01-01", dtype="datetime64[D]"), config.EnvConfig.num_envs)
    env.reset(dates)
    data = []
    st = time.perf_counter()

    while True:
        action = torch.Tensor(env.action_space.sample()).to(env.device)
        obs, rew, term, trunc, info = env.step(action)
        data.append(obs[0, -1].item())
        if (term | trunc).any():
            break
    print(f"{time.perf_counter() - st}")

    fig2 = px.line(x=np.arange(config.EnvConfig.num_days + 1), y=data, title="Express Plot from NumPy arrays")
    fig2.show()


if __name__ == "__main__":
    main()
