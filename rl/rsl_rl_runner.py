import yaml
from omegaconf import OmegaConf
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner

from wf_gym import create_wf_env


def main():
    config = OmegaConf.load("_config/_train_config/wofost.yaml")
    env = create_wf_env("wf-v0", config, wrap="rsl_rl")

    runner = _build_runner(env)
    runner.learn(num_learning_iterations=1000)


def _build_runner(env: VecEnv, log_dir: str = "test", model_type: str = "mlp") -> OnPolicyRunner:
    """Construct a runner with a DummyEnv and minimal config."""
    config = "rl/rsl_config.yaml"
    with open(config) as file:
        config_in = yaml.safe_load(file)

    return OnPolicyRunner(env, config_in["train_cfg"], log_dir=log_dir, device="cuda")


if __name__ == "__main__":
    main()
