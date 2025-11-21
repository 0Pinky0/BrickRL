from benchmarks.BrickRL.brl.models.pqn_model import PQNModel
from benchmarks.BrickRL.brl.runner.on_policy_runner import OnPolicyRunner
from benchmarks.BrickRL.envs.smacv2_gym import SmacV2Env
from brl.agents.pqn_agent import PQNAgent


def get_smac_env():
    return SmacV2Env()


if __name__ == '__main__':
    # 0. Get State/Action Shape
    dummy_env = get_smac_env()
    action_dim = dummy_env.action_space.shape[-1]
    obs_dim = dummy_env.observation_space['obs'].shape[-1]
    # 1. Define Model
    pqn_model = PQNModel(
        input_dim=obs_dim,
        hidden_dim=256,
        action_dim=action_dim,
        block_num=2,
    )
    pqn_agent = PQNAgent(pqn_model)
    # 2. Define Runner
    pqn_runner = OnPolicyRunner(
        pqn_agent,
        get_smac_env,
        2,
        128,
        'cpu',
    )
    # 3. Run
    pqn_runner.single_rollout()

