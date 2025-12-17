from brl.runner import EpisodicCollector, EpisodicCollectorConfig
import gymnasium as gym

# Configuration
config = EpisodicCollectorConfig(
    num_trajectories=64,
    max_episode_steps=200,  # Default
    num_inference_workers=2,
    num_rollout_workers=8,
    learner_batch_size=32,
)

# Create components
def env_creator():
    return gym.make("CartPole-v1")

model = MyModel()
optimizer = torch.optim.Adam(model.parameters())

def loss_fn(model, batch, valid_mask):
    # Your loss computation
    return loss

# Run training
with EpisodicCollector(
    config=config,
    env_creator=env_creator,
    model=model,
    optimizer=optimizer,
    loss_fn=loss_fn,
) as collector:
    collector.train(num_batches=1000)
    