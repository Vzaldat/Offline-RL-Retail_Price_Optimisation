from PricingEnvi import PricingEnvironment
import pandas as pd
import numpy as np

# Load data

df = pd.read_csv('preprocessed_data.csv')
env = PricingEnvironment(df)

# Test reset
state = env.reset()
print(f"State shape: {state.shape}")
print(f"State: {state}")

# Test step
action = 2  # No change (0%)
next_state, reward, done, info = env.step(action)

print(f"\nAction: {action} ({env.action_multipliers[action]:.0%})")
print(f"Reward: {reward:.4f}")
print(f"Done: {done}")
print(f"Info: {info}")

# Run full episode
state = env.reset()
total_reward = 0
steps = 0

while True:
    action = np.random.randint(0, 5)  # Random action
    next_state, reward, done, info = env.step(action)
    total_reward += reward
    steps += 1
    print(f"\nStep: {steps}, action: {action}, info: {info}")
    if done:
        break

print(f"\nEpisode finished:")
print(f"Steps: {steps}")
print(f"Total reward: {total_reward:.4f}")