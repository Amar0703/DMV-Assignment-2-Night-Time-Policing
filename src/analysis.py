"""Assignment 2 - Step 2: full analytics pipeline for Topic 22 (Night-Time Policing).
Run from the repository root:  python src/analysis.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

SEED = 12413018
sns.set_theme(style="whitegrid")
pd.set_option("display.width", 150)
BANDS = ["Day", "Evening", "Late Night", "Pre-Dawn"]


def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


df = pd.read_csv("data/night_policing.csv")
df["is_night"] = df["time_band"].isin(["Late Night", "Pre-Dawn"]).astype(int)

# ------------------------------------------------------- EXPLORATION
section("DATA EXPLORATION")
print("Shape:", df.shape)
print(df.dtypes)
print(df.describe().T)
print("\nMissing values:\n", df.isna().sum())
print("\nMeans by time band:\n",
      df.groupby("time_band")[["incidents", "patrol_units", "response_time_min",
                               "women_senior_incidents"]].mean().reindex(BANDS).round(2))

section("VERACITY AUDIT")
print("Hour outside 0-23:", (~df["hour"].between(0, 23)).sum())
print("Vulnerable incidents > total incidents:", (df["women_senior_incidents"] > df["incidents"]).sum())
print("Duplicate (ward, day, hour) rows:", df.duplicated(["ward_id", "day", "hour"]).sum())

# ------------------------------------------------------ PREPROCESSING
section("OUTLIER DETECTION (response_time_min)")
r = df["response_time_min"].dropna()
q1, q3 = r.quantile([.25, .75]); iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print(f"Z-score > 3: {(np.abs(stats.zscore(r)) > 3).sum()}")
print(f"Tukey fences [{lo:.2f}, {hi:.2f}]: {((r < lo) | (r > hi)).sum()} outliers")

section("NOISE SMOOTHING (rolling mean per ward, window = 3 hours)")
df = df.sort_values(["ward_id", "day", "hour"]).reset_index(drop=True)
df["resp_smooth"] = df.groupby("ward_id")["response_time_min"].transform(
    lambda s: s.clip(upper=hi).rolling(3, min_periods=1).mean())
print(df[["ward_id", "hour", "response_time_min", "resp_smooth"]].dropna().head(8).round(2))

section("REDUNDANCY: PEARSON r AND CHI-SQUARE")
num_cols = ["population_density", "lighting_score", "patrol_units",
            "incidents", "women_senior_incidents", "response_time_min"]
corr = df[num_cols].corr()
print(corr.round(2))
df["risk_level"] = pd.qcut(df["incidents"].rank(method="first"), 3, labels=["Low", "Medium", "High"])
ct = pd.crosstab(df["time_band"], df["risk_level"]).reindex(BANDS)
chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
print(ct)
print(f"Chi-square = {chi2:.2f}, dof = {dof}, p = {p_chi:.4g}")

# ------------------------------------- LEAKAGE-FREE PIPELINE (time-based split)
section("LEAKAGE-FREE PIPELINE: train on days 0-23, test on unseen days 24-29")
# risk_level is derived from incidents -> incidents and women_senior_incidents are
# EXCLUDED from the features (target leakage). Whole days are held out, not random rows.
num = ["population_density", "lighting_score", "patrol_units", "response_time_min", "hour"]
cat = ["time_band"]
train_mask = df["day"] < 24
Xtr, Xte = df.loc[train_mask, num + cat], df.loc[~train_mask, num + cat]
ytr, yte = df.loc[train_mask, "risk_level"], df.loc[~train_mask, "risk_level"]
Xtr = Xtr.copy(); Xte = Xte.copy()
for part in (Xtr, Xte):   # winsorize with train-derived fence
    part["response_time_min"] = part["response_time_min"].clip(upper=hi)

pre = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
])
clf = Pipeline([("pre", pre),
                ("rf", RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=-1))])
clf.fit(Xtr, ytr)
print(f"Accuracy on held-out days: {clf.score(Xte, yte):.3f}")
print(classification_report(yte, clf.predict(Xte)))

# ------------------------------------------- REDUCTION / TRANSFORMATION
section("PCA")
Z = pre.fit_transform(Xtr)
pca = PCA().fit(Z)
cum = np.cumsum(pca.explained_variance_ratio_)
print("Cumulative explained variance:", cum.round(3))
print("Components for 90% variance:", int(np.argmax(cum >= 0.90) + 1))

section("WARD-LEVEL RISK vs DEPLOYMENT GAP + k-MEANS (k=3)")
night_df = df[df["is_night"] == 1]
ward = pd.DataFrame({
    "density": df.groupby("ward_id")["population_density"].first(),
    "lighting": df.groupby("ward_id")["lighting_score"].first(),
    "night_incidents": night_df.groupby("ward_id")["incidents"].mean(),
    "night_patrol": night_df.groupby("ward_id")["patrol_units"].mean(),
    "night_vulnerable": night_df.groupby("ward_id")["women_senior_incidents"].mean(),
})
ward["gap_index"] = ward["night_incidents"] / (ward["night_patrol"] + 0.5)
ward["cluster"] = KMeans(3, n_init=10, random_state=SEED).fit_predict(
    StandardScaler().fit_transform(ward[["density", "lighting", "night_incidents", "night_patrol", "gap_index"]]))
print(ward.groupby("cluster").mean().round(2))
print("\nTop 5 wards by night-time gap index:\n", ward.sort_values("gap_index", ascending=False).head(5).round(2))

section("NORMALISATION, DISCRETIZATION, STRATIFIED SAMPLING")
print("Min-max density range:", MinMaxScaler().fit_transform(df[["population_density"]]).min(),
      MinMaxScaler().fit_transform(df[["population_density"]]).max())
df["light_level"] = pd.qcut(df["lighting_score"], 3, labels=["Poor", "Fair", "Good"])
print("Equal-frequency lighting levels:\n", df["light_level"].value_counts())
strat = df.groupby("time_band", group_keys=False).sample(frac=0.05, random_state=SEED)
print("Stratified 5% sample:\n", strat["time_band"].value_counts())

section("OLAP CUBE OPERATIONS")
print("ROLL-UP (hour -> time band):\n", df.groupby("time_band")["incidents"].sum().reindex(BANDS))
print("\nDRILL-DOWN (late night hours):\n",
      df[df.time_band == "Late Night"].groupby("hour")["incidents"].sum())
print("\nSLICE (Late Night): mean response time =",
      round(df[df.time_band == "Late Night"]["response_time_min"].mean(), 2))
dice = df[df["is_night"].eq(1) & (df["light_level"] == "Poor")]
print("DICE (night + poor lighting): rows =", len(dice), " mean incidents =", round(dice["incidents"].mean(), 2))
cube = df.pivot_table(index="time_band", columns="risk_level", values="incidents",
                      aggfunc="sum", observed=True).reindex(BANDS)
print("\nPIVOT (time band x risk level):\n", cube)

# --------------------------------------------------------------- ANOVA
section("ONE-WAY ANOVA: response time across time bands")
groups = [df.loc[df.time_band == b, "response_time_min"].clip(upper=hi).dropna() for b in BANDS]
F, p_anova = stats.f_oneway(*groups)
print(f"F = {F:.2f}, p = {p_anova:.4g}")
print("Reject H0" if p_anova < 0.05 else "Fail to reject H0", "at alpha = 0.05")

# ---------------------------------------------------------------- CHARTS
section("SAVING CHARTS")
resp = df["response_time_min"].clip(upper=hi)
hourly = df.groupby("hour")[["incidents", "patrol_units"]].mean()


def save_single(name, draw):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=200)
    draw(ax); fig.tight_layout(); fig.savefig(f"outputs/{name}.png"); plt.close(fig)


def ecdf(ax):
    for b in BANDS:
        x = np.sort(df.loc[df.time_band == b, "response_time_min"].clip(upper=hi).dropna())
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), label=b)
    ax.legend(fontsize=7); ax.set_title("ECDF of response time by band")


save_single("01_histogram", lambda ax: (sns.histplot(resp.dropna(), bins=40, ax=ax), ax.set_title("Response time (min)")))
save_single("02_ecdf", ecdf)
save_single("03_boxplot", lambda ax: (sns.boxplot(data=df.assign(r=resp), x="time_band", y="r", order=BANDS, ax=ax), ax.set_title(f"Response time by band (ANOVA p={p_anova:.3g})")))
save_single("04_violin", lambda ax: (sns.violinplot(data=df, x="time_band", y="women_senior_incidents", order=BANDS, ax=ax), ax.set_title("Women/senior-citizen incidents by band")))

fig, ax = plt.subplots(2, 3, figsize=(17, 9), dpi=200)
sns.histplot(resp.dropna(), bins=40, ax=ax[0, 0]); ax[0, 0].set_title("Response time (min)")
ecdf(ax[0, 1])
sns.boxplot(data=df.assign(r=resp), x="time_band", y="r", order=BANDS, ax=ax[0, 2]); ax[0, 2].set_ylabel("response time (min)")
ax[0, 2].set_title(f"ANOVA: F={F:.1f}, p={p_anova:.3g}" if p_anova > 0 else f"ANOVA: F={F:.1f}, p<1e-300")
sns.violinplot(data=df, x="time_band", y="women_senior_incidents", order=BANDS, ax=ax[1, 0])
ax[1, 0].set_title("Women/senior-citizen incidents")
ax[1, 1].plot(hourly.index, hourly["incidents"], label="Avg incidents")
ax[1, 1].plot(hourly.index, hourly["patrol_units"], label="Avg patrol units")
ax[1, 1].set_title("Risk vs deployment by hour"); ax[1, 1].set_xlabel("hour"); ax[1, 1].legend(fontsize=8)
sns.heatmap(cube, annot=True, fmt="d", cmap="Reds", ax=ax[1, 2], cbar=False)
ax[1, 2].set_title("Incidents: time band x risk level"); ax[1, 2].tick_params(axis="y", rotation=0)
fig.suptitle("Night-Time Policing in Indian Cities - Executive Analytics Dashboard", fontsize=16)
fig.tight_layout(); fig.savefig("outputs/dashboard_assignment2.png"); plt.close(fig)
print("Saved charts to outputs/")
