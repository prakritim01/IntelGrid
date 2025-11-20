# main.py (Upgraded for Real Data)

from fastapi import FastAPI
from stable_baselines3 import PPO
import joblib
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

# Import the functions that now load REAL data
from simulation_engine import get_data

# --- Global objects: Load models and REAL data once on startup ---
app = FastAPI()
LAP_TIME_MODEL = joblib.load('lap_time_model.pkl')
LAP_TIMES_DF, RACES_DF, RESULTS_MERGED_DF, DRIVERS_DF = get_data()

# Create the feature lookup table from the real, processed data
model_df = pd.merge(LAP_TIMES_DF, RACES_DF[['raceId', 'circuitId']], on='raceId', how='left')
X = model_df[['driverRef', 'circuitId']].copy()
X['driver_code'] = pd.factorize(X['driverRef'])[0]
X['circuit_code'] = pd.factorize(X['circuitId'])[0]
FEATURE_LOOKUP_DF = X.drop_duplicates().reset_index(drop=True)

# --- Class Definitions (updated to use real data columns) ---
class RaceSimulator:
    def __init__(self, lap_time_model, results_data, feature_data):
        self.lap_time_model = lap_time_model
        self.results_data = results_data
        self.feature_data = feature_data

class F1StrategyEnv(gym.Env):
    def __init__(self, simulator, race_id, driver_ref):
        super(F1StrategyEnv, self).__init__()
        self.simulator = simulator
        self.race_id = race_id
        self.driver_ref = driver_ref
        
        race_info = self.simulator.results_data[self.simulator.results_data['raceId'] == self.race_id]
        self.total_laps = race_info['laps'].iloc[0]
        self.circuit_id = race_info['circuitId'].iloc[0]

        driver_info = self.simulator.feature_data[self.simulator.feature_data['driverRef'] == self.driver_ref]
        self.driver_code = driver_info['driver_code'].iloc[0]
        self.circuit_code = self.simulator.feature_data[self.simulator.feature_data['circuitId'] == self.circuit_id]['circuit_code'].iloc[0]
        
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

# --- API Endpoints ---
@app.get("/get_strategy/{race_id}/{driver_ref}")
def get_strategy(race_id: int, driver_ref: str):
    print(f"Received request for race {race_id} and driver {driver_ref}")
    try:
        model = PPO.load("f1_ppo_agent")
    except FileNotFoundError:
        return {"error": "Trained RL agent model not found. Please run train_rl_agent.py first."}

    simulator = RaceSimulator(lap_time_model=LAP_TIME_MODEL, results_data=RESULTS_MERGED_DF, feature_data=FEATURE_LOOKUP_DF)
    eval_env = F1StrategyEnv(simulator=simulator, race_id=race_id, driver_id=driver_ref)
    
    state, _ = eval_env.reset()
    done = False
    pit_laps_learned = []
    total_laps_driven = 0
    while not done:
        action, _ = model.predict(state, deterministic=True)
        state, _, done, _, _ = eval_env.step(action)
        total_laps_driven += 1
        if action == 1:
            pit_laps_learned.append(total_laps_driven)
            
    print(f"Strategy found: {pit_laps_learned}")
    return {"race_id": race_id, "driver_id": driver_ref, "optimal_pit_laps": pit_laps_learned}

@app.get("/drivers")
def get_drivers():
    """Returns a list of all unique drivers from the real dataset."""
    driver_data = pd.merge(FEATURE_LOOKUP_DF, DRIVERS_DF, on='driverRef')
    driver_data['full_name'] = driver_data['forename'] + ' ' + driver_data['surname']
    drivers = driver_data[['driverRef', 'full_name']].sort_values('full_name').drop_duplicates().to_dict('records')
    return drivers

@app.get("/races")
def get_races():
    """Returns a list of all unique recent races from the real dataset."""
    race_data = pd.merge(FEATURE_LOOKUP_DF, RACES_DF, on='circuitId')
    races = race_data[race_data['year'] >= 2018][['raceId', 'name', 'year']].copy()
    races['display_name'] = races['name'] + ' (' + races['year'].astype(str) + ')'
    # Show most recent races first, but only one entry per unique race name
    races = races.sort_values('year', ascending=False).drop_duplicates('name').to_dict('records')
    return races