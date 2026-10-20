import time
from smac_hard.wrappers import SMACHardPvP
from tests.smac.utils import sample_actions_from_avail

render = False
episodes = 2
pvp = True

if __name__ == '__main__':
    env = SMACHardPvP(
        map_name='8m',
        render_mode='human' if render else None,
        self_play=pvp,
    )
    for episode in range(episodes):
        obs, _ = env.reset()
        step = 0
        returns = {agent_id: 0.0 for agent_id in obs.keys()}
        while True:
            if render:
                env.render()
                time.sleep(4 / 60)
            actions = {
                agent_id: sample_actions_from_avail(
                    obs[agent_id]['avail_actions']
                ) for agent_id in obs.keys()
            }
            obs, rewards, terminations, truncations, _ = env.step(actions)
            returns = {agent_id: returns[agent_id] + agent_reward for agent_id, agent_reward in rewards.items()}
            step += 1
            terminated = any(terminations.values())
            truncated = any(truncations.values())
            print(step, rewards)
            if terminated or truncated:
                print(returns)
                break
