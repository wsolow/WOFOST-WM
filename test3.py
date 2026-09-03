import numpy as np
import plotly.express as px
import torch
from omegaconf import OmegaConf

from wf_gym import create_wf_env


def main():

    config = OmegaConf.load("_config/_train_config/wofost.yaml")
    env = create_wf_env("wf-v0", config)
    dates = np.arange("2024-01-01", "2024-01-02", dtype="datetime64[D]")
    env.reset(dates)
    data = []
    while True:
        action = torch.Tensor(env.action_space.sample()).to(env.device)
        obs, rew, term, trunc, info = env.step(action)
        data.append(obs[0, -1].item())
        if (term | trunc).any():
            break

    fig2 = px.line(x=np.arange(251), y=data, title="Express Plot from NumPy arrays")
    fig2.show()


if __name__ == "__main__":
    main()
