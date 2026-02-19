import pandas as pd
import numpy as np


dates = pd.date_range(start="2023-01-01", end="2024-12-31", freq="D")


temperature = (
    30
    + 5 * np.sin(2 * np.pi * dates.dayofyear / 365)
    + np.random.normal(0, 1, len(dates))
)


rainfall = np.maximum(
    0,
    10 * np.sin(2 * np.pi * (dates.dayofyear + 100) / 365)
    + np.random.normal(0, 3, len(dates)),
)


population = 50000 + np.arange(len(dates)) * 2


water_consumption = (
    10000
    + (temperature * 200)
    - (rainfall * 150)
    + np.random.normal(0, 500, len(dates))
)

df = pd.DataFrame(
    {
        "Date": dates,
        "Temperature": temperature.round(2),
        "Rainfall": rainfall.round(2),
        "Population": population,
        "Water_Consumption": water_consumption.round(0),
    }
)

df.to_csv("water_demand_dataset.csv", index=False)

print("Dataset created successfully!")
