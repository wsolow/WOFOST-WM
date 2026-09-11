import time

import numpy as np
import plotly.express as px
from model_engine.engine import BatchModelEngine
from omegaconf import OmegaConf


def main():

    config = OmegaConf.load("_config/_train_config/wofost_old.yaml")
    engine = BatchModelEngine(num_models=1, config=config["MConfig"], device="cpu")
    data = []
    st = time.perf_counter()
    for i in range(config.EnvConfig.num_days + 1):
        out = engine.run(days=1)[-1, -1].item()
        data.append(out)
    print(f"{time.perf_counter() - st}")
    fig2 = px.line(x=np.arange(config.EnvConfig.num_days + 1), y=data, title="Express Plot from NumPy arrays")
    fig2.show()
    print(np.max(data[:50]))


if __name__ == "__main__":
    main()
