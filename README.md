## Current Implementation

EcoTwin implements an urban traffic digital twin using
a 10x10 city grid with 100 traffic junctions.

The system uses historical Delhi weather data and a
trained PPO reinforcement learning model to optimize
traffic signal control.

## Implemented Features

- Historical weather integration
- Digital twin environment
- PPO reinforcement learning
- Fixed-time and longest-queue baseline controllers
- CO2 dispersion simulation
- Controller performance evaluation
- Interactive Streamlit dashboard
- Traffic congestion and carbon dispersion heatmaps

## Updated Evaluation Results

| Metric | Fixed-time | PPO | Reduction |
|---|---:|---:|---:|
| CO2 emissions (kg) | 5998.14 | 5755.48 | 4.05% |
| Waiting time (s) | 11.52 | 10.16 | 11.78% |
| Average queue | 5.77 | 5.01 | 13.07% |

The results are averages from 30 simulated test episodes.

## Technologies Used

- Python
- NumPy
- Pandas
- Gymnasium
- PPO Reinforcement Learning
- Matplotlib
- Streamlit
- Git and GitHub

## Running the Project

Navigate to integration/ECOTWIN_WORK and execute:

    python3 -m venv venv
    source venv/bin/activate
    python -m pip install -r requirements_rl.txt
    python -m streamlit run app.py

Open http://localhost:8501 in a web browser.

## Limitations

The traffic demand and emission factors are modelling
assumptions. The results represent simulated improvements,
not measured real-world CO2 reductions.

Large raw datasets are excluded from the repository.# EcoTwin: Reinforcement Learning for Urban Carbon Dispersal

## Project Overview

EcoTwin is a project that uses Reinforcement Learning to improve urban traffic management while reducing carbon emissions. The system aims to balance traffic flow, vehicle waiting time, and environmental impact through intelligent traffic signal control.

This repository contains the source code, datasets, documentation, and other necessary project files. It is a collaborative project developed by multiple contributors.

## Objectives

- Simulate urban traffic conditions.
- Understand the relationship between traffic congestion and carbon emissions.
- Develop a Reinforcement Learning-based traffic signal control system.
- Reduce vehicle waiting time and carbon emissions.
- Compare conventional traffic control with the Reinforcement Learning approach.

## Technologies

- Python
- Reinforcement Learning
- PPO Algorithm
- SUMO (Simulation of Urban Mobility)
- Gym Environment
- FastAPI
- React
- Docker

## Project Structure

- `data/` – Raw and processed datasets.
- `backend/` – Backend and simulation components.
- `backend/simulation/` – Traffic simulation.
- `backend/environment/` – Reinforcement Learning environment.
- `backend/agent/` – RL agent implementation.
- `backend/api/` – API development.
- `frontend/` – Dashboard interface.
- `models/` – Trained models.
- `reports/` – Analysis and evaluation reports.
- `docs/` – Project documentation.
- `tests/` – Testing files.

## Project Goal

The main goal of EcoTwin is to develop an intelligent urban traffic management system that considers both transportation efficiency and environmental sustainability.
