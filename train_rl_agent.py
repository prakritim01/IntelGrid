# train_rl_agent.py

import pandas as pd
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
import joblib

# Import the functions from our other script
from simulation_engine import get_data, train_lap_time_model

print("--- Starting Training Process ---")

# 1. Get data and train the base model needed for the environment
print("Loading data and training lap time model...")
lap_df, race_df, results_merged_df = get_data()
xgbr, feature_lookup_df = train_lap_time_model(lap_df, race_df)
print("✅ Base models and data are ready.")

# 2. Define the Simulator and RL Environment classes
class RaceSimulator:
    def __init__(self, lap_time_model, results_data, feature_data):
        self.lap_time_model = lap_time_model
        self.results_data = results_data
        self.feature_data = feature_data

class F1StrategyEnv(gym.Env):
    def __init__(self, simulator, race_id, driver_id):
        super(F1StrategyEnv, self).__init__()
        self.simulator = simulator; self.race_id = race_id; self.driver_id = driver_id
        self.total_laps = self.simulator.results_data[self.simulator.results_data['raceId'] == self.race_id]['laps'].iloc[0]
        circuit_id = self.simulator.results_data[self.simulator.results_data['raceId'] == self.race_id]['circuitId_str'].iloc[0]
        self.driver_code = self.simulator.feature_data[self.simulator.feature_data['driverId_str'] == self.driver_id]['driver_code'].iloc[0]
        self.circuit_code = self.simulator.feature_data[self.simulator.feature_data['circuitId_str'] == circuit_id]['circuit_code'].iloc[0]
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(low=np.array([1, 1]), high=np.array([self.total_laps, self.total_laps]), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.current_lap, self.tyre_age, self.done = 1, 1, False
        return np.array([self.current_lap, self.tyre_age], dtype=np.float32), {}

    def step(self, action):
        if self.done: return np.array([self.current_lap, self.tyre_age]), 0, self.done, False, {}
        reward = -22 if action == 1 else 0
        self.tyre_age = 1 if action == 1 else self.tyre_age + 1
        features = [[self.current_lap, self.tyre_age, self.driver_code, self.circuit_code]]
        reward -= self.simulator.lap_time_model.predict(features)[0]
        self.current_lap += 1
        self.done = self.current_lap > self.total_laps
        return np.array([self.current_lap, self.tyre_age], dtype=np.float32), reward, self.done, False, {}

print("✅ RL Environment defined.")

# 3. Train the RL Agent
print("Instantiating environment and training RL agent...")
simulator = RaceSimulator(lap_time_model=xgbr, results_data=results_merged_df, feature_data=feature_lookup_df)
env = F1StrategyEnv(simulator=simulator, race_id=202301, driver_id='max_verstappen')
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=20000)
print("✅ RL Agent training complete.")

# 4. Save the trained RL agent
model.save("f1_ppo_agent")
print("\n--- Process Complete ---")
print("Trained RL agent saved to 'f1_ppo_agent.zip'")