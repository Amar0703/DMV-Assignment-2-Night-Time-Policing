"""Assignment 2 - Step 1: generate the synthetic night-time policing dataset.
50 wards x 30 days x 24 hours = 36,000 rows. Seeded with the roll number.
Run from the repository root:  python src/generate_data.py
"""
import numpy as np
import pandas as pd

ROLL_NO = 12413018
np.random.seed(ROLL_NO)
wards, days = 50, 30

idx = pd.MultiIndex.from_product([range(1, wards + 1), range(days), range(24)],
                                 names=["ward_id", "day", "hour"])
df = idx.to_frame(index=False)
n = len(df)

ward_density = np.random.randint(3000, 25000, wards + 1)
ward_light = np.random.uniform(3, 10, wards + 1)
df["population_density"] = ward_density[df["ward_id"]]
df["lighting_score"] = ward_light[df["ward_id"]].round(1)


def band(h):
    if h <= 5:
        return "Pre-Dawn"
    if h <= 17:
        return "Day"
    if h <= 21:
        return "Evening"
    return "Late Night"


df["time_band"] = df["hour"].map(band)
night = df["time_band"].isin(["Late Night", "Pre-Dawn"]).astype(int).to_numpy()

# Deployment thins out at night while risk rises (the "gap" the topic studies)
df["patrol_units"] = np.random.poisson(4 - 1.5 * night).clip(0)
lam = 1 + df["population_density"] / 8000 + 1.2 * night + (10 - df["lighting_score"]) * 0.15
df["incidents"] = np.random.poisson(lam)
df["women_senior_incidents"] = np.random.binomial(df["incidents"], .25 + .15 * night)
df["response_time_min"] = (8 + 4 * night - 1.2 * df["patrol_units"]
                           + np.random.normal(0, 2.5, n)).clip(2)

# Inject data-quality problems
for col in ["lighting_score", "response_time_min"]:
    df.loc[df.sample(frac=.06, random_state=ROLL_NO).index, col] = np.nan
df.loc[df.sample(20, random_state=ROLL_NO).index, "response_time_min"] *= 5

df.to_csv("data/night_policing.csv", index=False)
print("Saved data/night_policing.csv", df.shape)
