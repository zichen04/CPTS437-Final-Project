
import gymnasium as gym
import panda_gym

# Create the PandaReach environment
env = gym.make("PandaReach-v3", render_mode="human")

try:
    # Initialize the environment
    obs, info = env.reset(seed=42)

    print("Observation:", obs)
    print("Observation space:", env.observation_space)
    print("Action space:", env.action_space)

    # Run the simulation
    for step in range(200):
        action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)

        if step % 20 == 0:
            print("step:", step, "reward:", reward)

        if terminated or truncated:
            obs, info = env.reset()

    # Inspect the final observation BEFORE closing the environment
    for key, value in obs.items():
        print(key, value.shape, value.dtype, value)

finally:
    # Always close the environment when finished
    env.close()
