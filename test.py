import time

import numpy as np
import plotly.express as px
from omegaconf import OmegaConf
from wf_engine.engine import BatchModelEngine


def main():

    config = OmegaConf.load("_config/_train_config/wofost.yaml")
    engine = BatchModelEngine(config["MConfig"], device="cuda")
    data = []
    st = time.perf_counter()
    for i in range(config.EnvConfig.num_days + 1):
        out = engine.run(days=1)[-1, -1].item()
        data.append(out)
    print(f"{time.perf_counter() - st}")
    fig2 = px.line(x=np.arange(config.EnvConfig.num_days + 1), y=data, title="Express Plot from NumPy arrays")
    fig2.show()


if __name__ == "__main__":
    main()
