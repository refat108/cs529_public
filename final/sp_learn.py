from tqdm import tqdm
from environment import Environment
from agent import Agent
import numpy as np
import matplotlib.pyplot as plt



def run_learning():

    iterations = 1000
    environment = Environment()
    agent = Agent(environment.allowed_states)

    total_target_hits = 0
    total_reward = 0
    rewards = []
    with tqdm(total=iterations) as pbar:
        for i in range(iterations):

            steps = 0
            while steps < 500 or not environment.should_continue():

                current_position = environment.agent_position
                available_actions = environment.get_available_actions()
                action = agent.get_action(current_position, available_actions=available_actions)

                environment.move(current_position, action)
                reward = environment.calculate_reward()
                rewards.append(rewards)
                total_reward += reward
                agent.update(current_position, environment.agent_position, reward, action)
                if environment.hit_target():
                    total_target_hits += 1
                steps += 1

            pbar.update()

            if i % 100 == 0:
                pbar.set_description(f"Total Reward: {total_reward} | Total Target Hits: {total_target_hits}")
    trajectory = environment.test_agent(agent)

    plt.plot(*zip(*trajectory))
    plt.show()
if __name__ == '__main__':
    run_learning()
