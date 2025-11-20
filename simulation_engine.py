# simulation_engine.py (Upgraded for Real Data)

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
import joblib

def get_data():
    """
    Loads and processes real F1 data from CSV files.
    """
    print("Loading real data from CSVs...")
    try:
        # Load the core datasets
        races_df = pd.read_csv('races.csv')
        results_df = pd.read_csv('results.csv')
        drivers_df = pd.read_csv('drivers.csv')
        lap_times_df = pd.read_csv('lap_times.csv')
        pit_stops_df = pd.read_csv('pit_stops.csv')
    except FileNotFoundError as e:
        print(f"Error: Make sure all CSV files (races.csv, results.csv, etc.) are in the same folder.")
        raise e

    # --- Data Cleaning and Merging ---
    results_merged_df = pd.merge(results_df, races_df[['raceId', 'year', 'circuitId', 'name']], on='raceId')
    
    # Use data from 2018 onwards for a more relevant, modern dataset
    recent_races_df = results_merged_df[results_merged_df['year'] >= 2018]
    recent_race_ids = recent_races_df['raceId'].unique()
    
    lap_times_df = lap_times_df[lap_times_df['raceId'].isin(recent_race_ids)]
    pit_stops_df = pit_stops_df[pit_stops_df['raceId'].isin(recent_race_ids)]

    # Merge to get the string identifier 'driverRef'
    lap_times_df = pd.merge(lap_times_df, drivers_df[['driverId', 'driverRef']], on='driverId')
    pit_stops_df = pd.merge(pit_stops_df, drivers_df[['driverId', 'driverRef']], on='driverId')
    
    # --- Feature Engineering: Tyre Age ---
    pit_stop_laps_set = set(pit_stops_df.apply(lambda row: (row['raceId'], row['driverRef'], row['lap']), axis=1))
    
    def calculate_tyre_age(group):
        group = group.sort_values(by='lap')
        stint_lap = 0; tyre_ages = []
        for _, row in group.iterrows():
            if (row['raceId'], row['driverRef'], row['lap'] - 1) in pit_stop_laps_set:
                stint_lap = 0
            stint_lap += 1; tyre_ages.append(stint_lap)
        group['tyre_age'] = tyre_ages
        return group

    print("Calculating tyre age for all laps... (This may take a minute or two)")
    lap_times_processed_df = lap_times_df.groupby(['raceId', 'driverRef']).apply(calculate_tyre_age).reset_index(drop=True)
    lap_times_processed_df['time_sec'] = lap_times_processed_df['milliseconds'] / 1000.0
    
    print("✅ Real data loaded and processed.")
    return lap_times_processed_df, races_df, results_merged_df, drivers_df

def train_lap_time_model(lap_times_df, races_df):
    """Trains and saves the XGBoost lap time model on real data."""
    print("Training lap time model on real data...")
    model_df = pd.merge(lap_times_df, races_df[['raceId', 'circuitId']], on='raceId', how='left')
    
    features = ['lap', 'tyre_age', 'driverRef', 'circuitId']
    target = 'time_sec'
    
    X = model_df[features].copy()
    y = model_df[target]
    
    # Clean data by removing outlier lap times (e.g., pit laps, formation laps)
    y_clean_mask = (y < y.quantile(0.99)) & (y > y.quantile(0.01))
    X = X[y_clean_mask]
    y = y[y_clean_mask]
    
    X['driver_code'] = pd.factorize(X['driverRef'])[0]
    X['circuit_code'] = pd.factorize(X['circuitId'])[0]
    X_features = X.drop(['driverRef', 'circuitId'], axis=1)
    
    # Use all available data for training when saving the final model
    xgbr = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, random_state=42, n_jobs=-1) # Use all CPU cores
    xgbr.fit(X_features, y)
    
    joblib.dump(xgbr, 'lap_time_model.pkl')
    print("✅ Lap time model trained and saved as lap_time_model.pkl")
    
    feature_lookup_df = X[['driverRef', 'circuitId', 'driver_code', 'circuit_code']].copy().drop_duplicates().reset_index(drop=True)
    return xgbr, feature_lookup_df

if __name__ == '__main__':
    lap_df, race_df, _, _ = get_data()
    train_lap_time_model(lap_df, race_df)