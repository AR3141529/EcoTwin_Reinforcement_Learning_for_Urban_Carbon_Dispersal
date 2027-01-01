from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.environment import EcoTwinEnv
from src.train_rl import (
    load_model,
    ppo_policy,
    fixed_time,
    longest_queue
)

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs" / "rl"

st.set_page_config(
    page_title="EcoTwin",
    page_icon="🌱",
    layout="wide"
)

# Load project data

@st.cache_data
def load_data():
    evaluation = pd.read_csv(
        OUTPUT / "member3_evaluation.csv",
        index_col=0
    )

    summary = pd.read_csv(
        OUTPUT / "member3_performance_summary.csv"
    )

    weather = pd.read_csv(
        ROOT / "datasets" /
        "weather_dataset_delhi_2020_2026.csv",
        parse_dates=["time"]
    )

    return evaluation, summary, weather


evaluation, summary, weather = load_data()

# Sidebar

st.sidebar.title("🌱 EcoTwin")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "City Simulation",
        "Model Training",
        "Weather Analysis"
    ]
)

st.sidebar.markdown("---")
st.sidebar.write("**Project:** EcoTwin")
st.sidebar.write("**Algorithm:** PPO")
st.sidebar.write("**City:** Simulated Delhi")
st.sidebar.write("**Grid:** 10 × 10")
st.sidebar.write("**Traffic Junctions:** 100")

# Overview

if page == "Overview":

    st.title("🌱 EcoTwin")
    st.subheader(
        "Reinforcement Learning for Urban Carbon Dispersal"
    )

    st.write(
        "EcoTwin uses reinforcement learning to optimize "
        "traffic signals and reduce simulated carbon emissions."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Traffic Junctions", "100")

    c2.metric(
        "CO2 Reduction",
        f"{summary.iloc[0]['Reduction (%)']:.2f}%"
    )

    c3.metric(
        "Waiting Time Reduction",
        f"{summary.iloc[1]['Reduction (%)']:.2f}%"
    )

    c4.metric(
        "Queue Reduction",
        f"{summary.iloc[2]['Reduction (%)']:.2f}%"
    )

    st.markdown("---")
    st.subheader("Controller Performance Comparison")

    st.dataframe(
        evaluation.round(3),
        use_container_width=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.subheader("CO2 Emissions (kg)")
        st.bar_chart(evaluation["co2_kg"])

    with c2:
        st.subheader("Waiting Time (seconds)")
        st.bar_chart(
            evaluation["wait_s_per_junction_visit"]
        )

    with c3:
        st.subheader("Average Queue")
        st.bar_chart(evaluation["mean_queue"])

    st.image(
        str(OUTPUT / "member3_comparison.png"),
        use_container_width=True
    )

    st.info(
        "Results are calculated from 30 simulated test "
        "episodes, not real-world measured reductions."
    )

# City Simulation

elif page == "City Simulation":

    st.title("🚦 Interactive City Simulation")

    st.write(
        "Run traffic controllers on the 10×10 digital twin "
        "using historical Delhi wind conditions."
    )

    test_weather = weather[weather["time"].dt.year == 2026]

    controller = st.selectbox(
        "Select Traffic Controller",
        ["PPO", "Fixed-time", "Longest-queue"]
    )

    col1, col2 = st.columns(2)

    with col1:
        date = st.date_input(
            "Simulation Date",
            value=test_weather["time"].min().date(),
            min_value=test_weather["time"].min().date(),
            max_value=test_weather["time"].max().date()
        )

    with col2:
        hour = st.slider(
            "Simulation Start Hour",
            min_value=6,
            max_value=21,
            value=18
        )

    if st.button("Run Simulation", type="primary"):

        with st.spinner("Running city simulation..."):

            timestamp = f"{date} {hour:02d}:00:00"

            env = EcoTwinEnv(split="test")

            obs, _ = env.reset(
                seed=42,
                options={"time": timestamp}
            )

            if controller == "PPO":
                actor, _ = load_model()
                policy = ppo_policy(actor)

            elif controller == "Fixed-time":
                policy = fixed_time(2)

            else:
                policy = longest_queue

            records = []

            for step in range(env.episode_steps):

                action = policy(env, obs)

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                records.append({
                    "Minute": (step + 1) * 10 / 60,
                    "CO2 (kg)": info["co2_kg"],
                    "Average Queue": info["mean_queue"],
                    "Waiting": info["waiting_veh_s"],
                    "Crossings": info["served"]
                })

                if terminated or truncated:
                    break

            results = pd.DataFrame(records)

            st.session_state["simulation"] = {
                "results": results,
                "grid": env.conc.copy(),
                "queues": env.queues.sum(axis=1).reshape(
                    env.rows, env.cols
                ),
                "controller": controller,
                "timestamp": timestamp,
                "sensitive": list(env.sensitive)
            }

    if "simulation" in st.session_state:

        sim = st.session_state["simulation"]
        results = sim["results"]

        st.success(
            f"Simulation completed using {sim['controller']} "
            f"for {sim['timestamp']}"
        )

        wait = (
            results["Waiting"].sum()
            / max(results["Crossings"].sum(), 1)
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total CO2",
            f"{results['CO2 (kg)'].sum():.2f} kg"
        )

        c2.metric(
            "Average Queue",
            f"{results['Average Queue'].mean():.2f}"
        )

        c3.metric(
            "Wait per Junction Visit",
            f"{wait:.2f} s"
        )

        c4.metric(
            "Junction Crossings",
            f"{results['Crossings'].sum():,.0f}"
        )

        c1, c2 = st.columns(2)

        with c1:

            st.subheader("CO2 Dispersion Heatmap")

            fig, ax = plt.subplots(figsize=(6, 5))

            im = ax.imshow(
                sim["grid"],
                cmap="inferno"
            )

            for i in sim["sensitive"]:
                r, c = divmod(i, 10)
                ax.plot(
                    c, r, "s",
                    mfc="none",
                    mec="cyan",
                    ms=15
                )

            fig.colorbar(
                im, ax=ax,
                label="Relative excess CO2 (kg per cell)"
            )

            ax.set_xlabel("Grid Column")
            ax.set_ylabel("Grid Row")

            st.pyplot(fig)
            plt.close(fig)

        with c2:

            st.subheader("Traffic Congestion Heatmap")

            fig, ax = plt.subplots(figsize=(6, 5))

            im = ax.imshow(
                sim["queues"],
                cmap="YlOrRd"
            )

            fig.colorbar(
                im, ax=ax,
                label="Queued Vehicles"
            )

            ax.set_xlabel("Grid Column")
            ax.set_ylabel("Grid Row")

            st.pyplot(fig)
            plt.close(fig)

        st.subheader("CO2 Emissions Over Time")

        cumulative = results.set_index("Minute")[
            "CO2 (kg)"
        ].cumsum()

        st.line_chart(cumulative)

        st.subheader("Traffic Queue Over Time")

        st.line_chart(
            results.set_index("Minute")["Average Queue"]
        )

# Model Training

elif page == "Model Training":

    st.title("🤖 PPO Model Training")

    c1, c2, c3 = st.columns(3)

    c1.metric("Training Iterations", "150")
    c2.metric("Environment Steps", "108,000")
    c3.metric("Observation Features", "15")

    st.subheader("Training Performance")

    st.image(
        str(OUTPUT / "training_curves.png"),
        use_container_width=True
    )

    training = pd.read_csv(
        OUTPUT / "training_log.csv"
    )

    st.subheader("Training Reward")

    st.line_chart(
        training.set_index("iteration")["train_reward"]
    )

    st.subheader("Training Log")

    st.dataframe(
        training,
        use_container_width=True
    )

# Weather Analysis

elif page == "Weather Analysis":

    st.title("🌦️ Historical Weather Analysis")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Records", f"{len(weather):,}")
    c2.metric("Weather Features", weather.shape[1])
    c3.metric(
        "Missing Values",
        int(weather.isna().sum().sum())
    )

    year = st.selectbox(
        "Select Year",
        sorted(weather["time"].dt.year.unique())
    )

    selected = weather[
        weather["time"].dt.year == year
    ]

    daily = selected.set_index("time").resample("D")[
        ["temperature", "humidity", "wind_speed"]
    ].mean()

    st.subheader("Daily Average Temperature")
    st.line_chart(daily["temperature"])

    st.subheader("Daily Average Humidity")
    st.line_chart(daily["humidity"])

    st.subheader("Daily Average Wind Speed")
    st.line_chart(daily["wind_speed"])

    st.subheader("Weather Dataset")

    st.dataframe(
        selected.head(100),
        use_container_width=True
    )

    st.caption(
        "Wind speed and direction are used in the simulation. "
        "Other weather variables are displayed for analysis."
    )

st.markdown("---")
st.caption("EcoTwin | Data Science and Machine Learning Internship")
