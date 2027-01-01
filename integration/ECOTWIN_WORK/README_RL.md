# EcoTwin: digital twin, RL agent and dashboard

## Run (from the project root)
    pip install -r requirements_rl.txt
    streamlit run app.py            # dashboard, uses the saved model
    python src/train_rl.py          # optional: retrain, evaluate, plot (several minutes on CPU)

## Design
- City: 10x10 signalised junctions, one per 250 m cell of a 10x10 CO2 dispersal map. 10 s steps, 1 hour per episode.
- Weather: hourly Delhi wind from `datasets/`. Train 2020-2024, model selection 2025, test 2026 (to 3 Aug).
- State: 15 local features per junction. Action: keep or switch (green held 20 to 120 s).
- Reward: minus (queue, CO2, exposure, longest queue, switching), 20% shared with the network mean.
- Agent: PPO, one policy shared by all junctions, written in NumPy. Gymnasium environment.

## Results (30 test episodes, 2026 weather)
| Controller | Wait per junction visit (s) | Mean queue | CO2 (kg/h) |
|---|---|---|---|
| Fixed-time, 20 s (best on 2025) | 11.52 | 5.77 | 5998 |
| Longest-queue rule | 11.47 | 5.69 | 5996 |
| PPO | 10.16 | 5.01 | 5755 |

PPO against fixed-time: waiting -11.8%, queue -13.1%, CO2 -4.0%.
These replace the earlier 2x2 figures (37% and 12%); the two setups are not comparable.

## Limitations
- Simulation only. Traffic demand, turn ratios, emission constants and sensitive sites are assumed.
- Wind speed is read as km/h and direction as "blowing from" (Open-Meteo convention). Confirm with the data source.
- Only wind affects the simulation. Temperature and humidity are displayed, not modelled.
- Background NO2 (from city_hour.csv) is reported in `info` only.
- Dispersal is a simple grid model in relative units. One training seed.
