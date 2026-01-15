import gymnasium as gym
import torch
import torch.nn as nn
from tensordict import TensorDict

from brl.agent.agent_base import BRLAgent
from brl.runner import BrlRunner


class RandomAgent(BRLAgent):
    def __init__(self, action_dim, device):
        model = nn.Linear(4, action_dim) # Dummy model
        super().__init__(model, device)
        self.action_dim = action_dim

    def forward_inference(self, batch: TensorDict, **kwargs):
        batch_size = batch.batch_size[0]
        # Return random actions
        return {
            "action": torch.randint(0, self.action_dim, (batch_size, 1), device=self.device)
        }

    def forward_train(self, batch: TensorDict, **kwargs):
        # Dummy training step
        return torch.tensor(0.0, requires_grad=True), {}

def env_creator():
    return gym.make("CartPole-v1")

if __name__ == "__main__":
    agent = RandomAgent(action_dim=2, device=torch.device("cpu"))
    
    # Test stopping condition: stop after 50 steps (very short run)
    runner = BrlRunner(
        env_creator=env_creator,
        agent=agent,
        sequence_length=16,
        learning_rate=1e-3,
        learning_batch_size=32,
        num_rollout_envs=2,
        max_replay_size=1000,
        min_replay_size=100,
        max_step_to_stop=50, # Should stop quickly
        stop_window=2, # Require 2 consecutive checks
        experiment_name="test_stop_condition"
    )
    
    print("Starting runner with stop condition max_step_to_stop=50...")
    runner.run()
    print("Runner stopped successfully.")
