# app.py (Final Professional Version)

import streamlit as st
import requests
import pandas as pd

st.set_page_config(page_title="F1 Race Strategy Optimizer", page_icon="🏎️", layout="wide")

@st.cache_data
def get_drivers():
    response = requests.get("http://127.0.0.1:8000/drivers")
    response.raise_for_status()
    return {item['full_name']: item['driverRef'] for item in response.json()}

@st.cache_data
def get_races():
    response = requests.get("http://127.0.0.1:8000/races")
    response.raise_for_status()
    return {item['display_name']: item['raceId'] for item in response.json()}

st.title("🏎️ F1 Race Strategy Optimizer")
st.markdown("An AI-powered tool to discover the optimal pit stop strategy for any F1 race.")

try:
    driver_map = get_drivers()
    race_map = get_races()

    col1, col2 = st.columns(2)
    with col1:
        selected_race_name = st.selectbox("Select a Race:", options=race_map.keys())
    with col2:
        selected_driver_name = st.selectbox("Select a Driver:", options=driver_map.keys())

    race_id = race_map[selected_race_name]
    driver_ref = driver_map[selected_driver_name]

    if st.button("Find Optimal Strategy", type="primary", use_container_width=True):
        api_url = f"http://127.0.0.1:8000/get_strategy/{race_id}/{driver_ref}"
        with st.spinner("🤖 The agent is running thousands of race simulations..."):
            response = requests.get(api_url)
            response.raise_for_status()
            data = response.json()
            pit_laps = data.get("optimal_pit_laps", [])
            
            # The backend should also return the lap history for plotting
            lap_history = data.get("lap_history", [])

            st.success("Simulation Complete!")
            st.subheader("🏆 Agent's Recommended Strategy")

            if not pit_laps:
                st.info("The agent determined a **ZERO-STOP** strategy is optimal.")
            else:
                st.info(f"The agent recommends a **{len(pit_laps)}-STOP** strategy, pitting on lap(s): **{', '.join(map(str, pit_laps))}**")
            
            if lap_history:
                st.subheader("Lap Time Performance Chart")
                chart_data = pd.DataFrame({
                    'Lap': range(1, len(lap_history) + 1),
                    'Predicted Lap Time (s)': lap_history
                })
                st.line_chart(chart_data, x='Lap', y='Predicted Lap Time (s)')
                st.caption("This chart shows the predicted lap time for each lap of the race. Dips in time after a pit stop show the benefit of fresh tires.")

except requests.exceptions.ConnectionError:
    st.error("Could not connect to the backend API. Please ensure the Uvicorn server (main.py) is running.")
except Exception as e:
    st.error(f"An error occurred: {e}")