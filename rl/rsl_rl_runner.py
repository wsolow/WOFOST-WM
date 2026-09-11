from omegaconf import OmegaConf
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner

from wf_gym import create_wf_env


def main():
    config = OmegaConf.load("_config/_train_config/wofost.yaml")
    env = create_wf_env("wf-v0", config, wrap="rsl_rl")

    runner = _build_runner(env)
    runner.learn(num_learning_iterations=3)


def _build_runner(env: VecEnv, log_dir: str = "test", model_type: str = "mlp") -> OnPolicyRunner:
    """Construct a runner with a DummyEnv and minimal config."""
    cfg = _make_train_cfg(model_type)
    return OnPolicyRunner(env, cfg, log_dir=log_dir, device="cpu")


def _make_train_cfg(model_type: str = "mlp") -> dict:
    """Return a minimal training configuration for PPO.

    Args:
        model_type: One of ``"mlp"``, ``"rnn"``, or ``"cnn"``.
    """
    cfg: dict = {
        "num_steps_per_env": 8,
        "save_interval": 100,
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "algorithm": {
            "class_name": "PPO",
            "num_learning_epochs": 2,
            "num_mini_batches": 2,
        },
    }

    cfg["actor"] = {
        "class_name": "MLPModel",
        "hidden_dims": [32, 32],
        "activation": "elu",
        "distribution_cfg": {
            "class_name": "GaussianDistribution",
        },
    }
    cfg["critic"] = {
        "class_name": "MLPModel",
        "hidden_dims": [32, 32],
        "activation": "elu",
    }
    return cfg


if __name__ == "__main__":
    main()
