# %% [markdown]
# # UK Road Safety 2022: Collision Patterns, Hotspots & Severity Prediction
#
# **Business context:** A road safety partnership must decide where to focus
# enforcement, engineering, and education budgets. Using the official
# **Department for Transport STATS19 dataset, every police-reported collision in
# Great Britain in 2022 (106,004 records)**, this analysis answers:
#
# 1. **When** do collisions happen, and when are they most severe?
# 2. **Where** are the geographic hotspots?
# 3. **What conditions** make a collision more likely to be killed-or-seriously-injured
#    (KSI), and can severity be predicted at reporting time?
#
# Severity codes: 1 = Fatal, 2 = Serious, 3 = Slight. KSI = fatal or serious.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

sns.set_theme(style="whitegrid", palette="muted")
RNG = 42

# %% [markdown]
# ## 1. Load and prepare
# DfT publishes coded values; we map the codes we use to readable labels
# (per the official STATS19 data guide) and derive time features.

# %%
df = pd.read_csv("data/dft_collisions_2022.csv", low_memory=False)

light_map = {1: "Daylight", 4: "Dark - lit", 5: "Dark - unlit",
             6: "Dark - no lighting", 7: "Dark - unknown"}
weather_map = {1: "Fine", 2: "Rain", 3: "Snow", 4: "Fine + high winds",
               5: "Rain + high winds", 6: "Snow + high winds", 7: "Fog/mist",
               8: "Other", 9: "Unknown"}
surface_map = {1: "Dry", 2: "Wet/damp", 3: "Snow", 4: "Frost/ice",
               5: "Flood", 6: "Oil", 7: "Mud"}
road_map = {1: "Roundabout", 2: "One way", 3: "Dual carriageway",
            6: "Single carriageway", 7: "Slip road", 9: "Unknown"}
urban_map = {1: "Urban", 2: "Rural", 3: "Unallocated"}
dow_map = {1: "Sun", 2: "Mon", 3: "Tue", 4: "Wed", 5: "Thu", 6: "Fri", 7: "Sat"}

df["light"] = df["light_conditions"].map(light_map)
df["weather"] = df["weather_conditions"].map(weather_map)
df["surface"] = df["road_surface_conditions"].map(surface_map)
df["road_type_lbl"] = df["road_type"].map(road_map)
df["area"] = df["urban_or_rural_area"].map(urban_map)
df["dow"] = df["day_of_week"].map(dow_map)
df["hour"] = pd.to_datetime(df["time"], format="%H:%M", errors="coerce").dt.hour
df["month"] = pd.to_datetime(df["date"], format="%d/%m/%Y").dt.month
df["ksi"] = (df["accident_severity"] <= 2).astype(int)
df = df[df["speed_limit"] > 0]  # drop unknown speed limits (-1)

print(f"{len(df):,} collisions | KSI rate {df['ksi'].mean():.1%} | "
      f"fatal {(df['accident_severity']==1).mean():.2%}")

# %% [markdown]
# ## 2. When do collisions happen, and when are they worst?

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))

pivot = df.pivot_table(index="dow", columns="hour", values="accident_index",
                       aggfunc="count").reindex(
                       ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
sns.heatmap(pivot, cmap="YlOrRd", ax=axes[0], cbar_kws={"label": "Collisions"})
axes[0].set_title("Collision volume by day and hour", weight="bold")
axes[0].set_xlabel("Hour of day")
axes[0].set_ylabel("")

ksi_hour = df.groupby("hour")["ksi"].mean() * 100
axes[1].plot(ksi_hour.index, ksi_hour.values, marker="o", color="#c0392b")
axes[1].axhline(df["ksi"].mean() * 100, color="grey", ls="--",
                label=f"Overall KSI rate ({df['ksi'].mean()*100:.0f}%)")
axes[1].set_title("KSI rate by hour: night collisions are far more severe",
                  weight="bold")
axes[1].set_xlabel("Hour of day")
axes[1].set_ylabel("% of collisions that are KSI")
axes[1].legend()
plt.tight_layout()
plt.savefig("charts/01_temporal_patterns.png", dpi=150)
plt.show()

# %% [markdown]
# Volume peaks in the weekday evening rush (17:00) — but **severity** peaks in the
# small hours: a 3am collision is far more likely to kill or seriously injure than
# a 5pm one. Volume and risk need different interventions.

# %% [markdown]
# ## 3. Where? Geographic hotspots

# %%
geo = df.dropna(subset=["latitude", "longitude"])
fig, ax = plt.subplots(figsize=(7.5, 9))
hb = ax.hexbin(geo["longitude"], geo["latitude"], gridsize=120, bins="log",
               cmap="inferno", mincnt=1)
fig.colorbar(hb, label="Collisions (log scale)")
ax.set_title("Collision density, Great Britain 2022\n(every dot cluster is real data)",
             weight="bold")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
plt.tight_layout()
plt.savefig("charts/02_hotspot_map.png", dpi=150)
plt.show()

# %%
# Top hotspot cells: ~5km grid, labelled by nearest major city
cities = {
    "London": (51.51, -0.13), "Birmingham": (52.48, -1.90),
    "Manchester": (53.48, -2.24), "Leeds": (53.80, -1.55),
    "Liverpool": (53.41, -2.98), "Sheffield": (53.38, -1.47),
    "Bristol": (51.45, -2.59), "Newcastle": (54.98, -1.61),
    "Nottingham": (52.95, -1.15), "Glasgow": (55.86, -4.25),
    "Edinburgh": (55.95, -3.19), "Cardiff": (51.48, -3.18),
    "Leicester": (52.64, -1.13), "Bradford": (53.80, -1.75),
    "Portsmouth": (50.82, -1.09), "Southampton": (50.91, -1.40),
}
def nearest_city(lat, lon):
    d = {c: (lat - p[0]) ** 2 + (lon - p[1]) ** 2 for c, p in cities.items()}
    c = min(d, key=d.get)
    return c if d[c] < 0.30 else "Other"

geo = geo.assign(city=geo.apply(lambda r: nearest_city(r["latitude"], r["longitude"]), axis=1))
city_tbl = (geo[geo["city"] != "Other"].groupby("city")
            .agg(collisions=("accident_index", "count"),
                 ksi=("ksi", "sum"))
            .assign(ksi_rate_pct=lambda d: (d["ksi"] / d["collisions"] * 100).round(1))
            .sort_values("collisions", ascending=False))
print("Collisions and KSI rate around major cities (~city-radius grouping):")
print(city_tbl.to_string())

# Densest individual ~5km cells outside London
cell = geo[geo["city"] != "London"].assign(
    cell_lat=(geo["latitude"] * 20).round() / 20,
    cell_lon=(geo["longitude"] * 20).round() / 20)
hot = (cell.groupby(["cell_lat", "cell_lon", "city"])
       .agg(collisions=("accident_index", "count"), ksi=("ksi", "sum"))
       .nlargest(8, "collisions").reset_index())
print("\nDensest ~5km cells outside London:")
print(hot.to_string(index=False))

# %% [markdown]
# ## 4. What makes a collision severe? KSI prediction model
#
# Binary target: KSI vs slight. Features available at reporting time:
# road, speed limit, junction, light, weather, surface, area, vehicles, time.
# Class weights handle the imbalance (~quarter of collisions are KSI).

# %%
features_cat = ["road_type_lbl", "light", "weather", "surface", "area", "dow"]
features_num = ["speed_limit", "number_of_vehicles", "hour", "month",
                "junction_detail"]
model_df = df.dropna(subset=features_cat + features_num + ["ksi"])
X = model_df[features_cat + features_num]
y = model_df["ksi"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y,
                                          random_state=RNG)

pre = ColumnTransformer([
    ("num", StandardScaler(), features_num),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore",
                          sparse_output=False), features_cat),
])
models = {
    "Logistic Regression": Pipeline([("pre", pre),
        ("clf", LogisticRegression(max_iter=3000, class_weight="balanced",
                                   random_state=RNG))]),
    "Hist Gradient Boosting": Pipeline([("pre", pre),
        ("clf", HistGradientBoostingClassifier(class_weight="balanced",
                                               random_state=RNG))]),
}
results = {}
for name, pipe in models.items():
    pipe.fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:, 1]
    results[name] = {"auc": roc_auc_score(y_te, proba),
                     "ap": average_precision_score(y_te, proba),
                     "proba": proba, "pipe": pipe}
    print(f"{name}: ROC-AUC {results[name]['auc']:.3f} | "
          f"PR-AUC {results[name]['ap']:.3f} (baseline {y_te.mean():.3f})")

best_name = max(results, key=lambda k: results[k]["auc"])
best = results[best_name]

# %%
# Risk factors from the interpretable model
logreg = results["Logistic Regression"]["pipe"]
names = logreg.named_steps["pre"].get_feature_names_out()
coefs = pd.Series(logreg.named_steps["clf"].coef_[0], index=names)
top = pd.concat([coefs.nlargest(8), coefs.nsmallest(6)]).sort_values()

fig, ax = plt.subplots(figsize=(9, 6))
colors = ["#c0392b" if v > 0 else "#27ae60" for v in top.values]
ax.barh([n.split("__")[1] for n in top.index], top.values, color=colors)
ax.set_title("KSI risk factors (logistic regression, standardised)\n"
             "Red raises severity risk, green lowers it", weight="bold")
ax.set_xlabel("Coefficient")
plt.tight_layout()
plt.savefig("charts/03_risk_factors.png", dpi=150)
plt.show()

# %%
# KSI rate by speed limit and area: the engineering story in one chart
fig, ax = plt.subplots(figsize=(9, 5))
sl = (df.groupby(["speed_limit", "area"])["ksi"].mean().mul(100)
      .unstack()[["Urban", "Rural"]])
sl.plot(kind="bar", ax=ax, color=["#2980b9", "#c0392b"], width=0.75)
ax.set_title("KSI rate by speed limit: risk climbs steeply with speed",
             weight="bold")
ax.set_xlabel("Speed limit (mph)")
ax.set_ylabel("% of collisions that are KSI")
ax.tick_params(axis="x", rotation=0)
plt.tight_layout()
plt.savefig("charts/04_speed_severity.png", dpi=150)
plt.show()

# %% [markdown]
# ## 5. Findings and recommendations

# %%
rural_ksi = df[df["area"] == "Rural"]["ksi"].mean() * 100
urban_ksi = df[df["area"] == "Urban"]["ksi"].mean() * 100
night = df[df["hour"].between(0, 4)]["ksi"].mean() * 100
rush = df[df["hour"].between(16, 18)]["ksi"].mean() * 100
sixty = df[df["speed_limit"] == 60]["ksi"].mean() * 100
thirty = df[df["speed_limit"] == 30]["ksi"].mean() * 100
dark_unlit = df[df["light"].isin(["Dark - no lighting", "Dark - unlit"])]["ksi"].mean() * 100

recs = [
    f"1. RURAL ROADS FIRST: Rural collisions are KSI at {rural_ksi:.0f}% vs "
    f"{urban_ksi:.0f}% urban, and 60mph limits run at {sixty:.0f}% KSI vs "
    f"{thirty:.0f}% at 30mph. Prioritise rural single-carriageway corridors for "
    f"engineering review (curve treatment, barriers, limit reviews).",

    f"2. NIGHT-TIME SEVERITY: Collisions between midnight and 5am are KSI at "
    f"{night:.0f}% vs {rush:.0f}% in the evening rush. Volume-based patrols miss "
    f"this; schedule targeted night enforcement on high-risk corridors.",

    f"3. LIGHTING: Unlit-darkness collisions run at {dark_unlit:.0f}% KSI. "
    f"Cross-reference hotspot cells against the unlit network to build a "
    f"street-lighting investment case.",

    f"4. URBAN HOTSPOT VOLUME: The dense urban cells (London, Birmingham, "
    f"Manchester) dominate collision counts but skew slight; casualty-reduction "
    f"budgets should weight by KSI, not raw counts, or cities absorb everything.",

    f"5. MODEL USE: The severity model (ROC-AUC {best['auc']:.2f}) is a "
    f"prioritisation tool, not a prophecy: use it to rank road segments and "
    f"conditions for proactive intervention, in combination with hotspot density.",
]
print("RECOMMENDATIONS\n" + "=" * 60)
for r in recs:
    print("\n" + r)
