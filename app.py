# %% Import Libraries
import re
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, RandomizedSearchCV, KFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
from lightgbm import LGBMRegressor
import scipy.stats as sp
import joblib

pio.renderers.default = "notebook"
warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
sns.set_theme(style="whitegrid", palette="muted")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
output_path = os.path.join(BASE_DIR, "output")
DATA_PATH = os.path.join(BASE_DIR, "Maternal Mortality.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model.joblib")
os.makedirs(output_path, exist_ok=True)

def show_plotly_fig(fig, html_path):
    fig.write_html(html_path)
    try:
        fig.show()
    except ValueError:
        print(f"Saved: {html_path}")

# %% Load Data
data = pd.read_csv(DATA_PATH)
df = data.copy()

pattern = r"\((\d{4})\)"
short_cols = []
for col in df.columns:
    if col.startswith("Maternal Mortality Ratio"):
        match = re.findall(pattern, col)
        short_cols.append(match[0] if match else col)
    else:
        short_cols.append(col)
df.columns = short_cols

year_cols = [c for c in df.columns if c.isdigit()]
meta_cols = [c for c in df.columns if not c.isdigit()]

df.head()

# %% Data Exploration
df.info()

# %% Data Description
df[year_cols].describe().T

# %% Fill with the mode of the group (Continent × Hemisphere)
undp_mode = (
    df.groupby(["Continent", "Hemisphere"])["UNDP Developeing Regions"]
    .apply(lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan)
)

df["UNDP Developeing Regions"] = df.apply(
    lambda row: undp_mode.loc[(row["Continent"], row["Hemisphere"])]
    if pd.isnull(row["UNDP Developeing Regions"])
    else row["UNDP Developeing Regions"],
    axis=1,
)

# %% Ensure unique column names so row[col] never returns a Series
if df.columns.duplicated().any():
    df = df.loc[:, ~df.columns.duplicated()].copy()
    year_cols = [c for c in df.columns if c.isdigit()]

df[year_cols] = df[year_cols].apply(pd.to_numeric, errors="coerce")

continent_medians = df.groupby("Continent", dropna=False)[year_cols].median()
global_medians = df[year_cols].median().fillna(0)

for col in year_cols:
    col_fill = df["Continent"].map(continent_medians[col]).fillna(global_medians[col])
    rounded_fill = col_fill.round()
    df[col] = df[col].fillna(rounded_fill)

# %% Assign manually using known country profiles
hdg_map = {108: "Very High", 132: "High", 142: "High", 158: "Low"}
for idx, label in hdg_map.items():
    df.loc[idx, "Human Development Groups"] = label

# %% Fill with group mean
df["HDI Rank (2021)"] = pd.to_numeric(df["HDI Rank (2021)"], errors="coerce")
hdi_means = df.groupby("Human Development Groups")["HDI Rank (2021)"].transform("mean")
global_hdi_mean = df["HDI Rank (2021)"].mean()
df["HDI Rank (2021)"] = df["HDI Rank (2021)"].fillna(hdi_means.fillna(global_hdi_mean).round())

# %% Cast year cols + HDI Rank to int
for col in year_cols + ["HDI Rank (2021)"]:
    df[col] = df[col].round().astype(int)

# %% Reshape
df_long = df.melt(
    id_vars=meta_cols,
    var_name="Year",
    value_name="MMR",
)
df_long["Year"] = df_long["Year"].astype(int)

df_long = df_long[df_long["MMR"] > 0].reset_index(drop=True)

# %% Global Trend
yearly_avg = df_long.groupby("Year")["MMR"].mean()

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(yearly_avg.index, yearly_avg.values, marker="o", linewidth=2)
ax.set_title("Global Average Maternal Mortality Ratio (1990–2021)", fontsize=14)
ax.set_xlabel("Year")
ax.set_ylabel("MMR (deaths per 100,000 live births)")
ax.xaxis.set_major_locator(mticker.MultipleLocator(2))
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(output_path, "01_Global_Trend.png"), dpi=150, bbox_inches="tight")
plt.show()

pct_drop = round((yearly_avg.iloc[0] - yearly_avg.iloc[-1]) / yearly_avg.iloc[0] * 100, 1)
print(f"Global MMR dropped ~{pct_drop}% from 1990 to 2021.")

# %% Continent Trends
continent_yr = df_long.groupby(["Year", "Continent"])["MMR"].mean().reset_index()

fig, ax = plt.subplots(figsize=(12, 5))
sns.lineplot(data=continent_yr, x="Year", y="MMR", hue="Continent", linewidth=2, ax=ax)
ax.set_title("Average MMR by Continent (1990–2021)")
ax.set_xlabel("Year")
ax.set_ylabel("Average MMR")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(output_path, "02_Continent_Trends.png"), dpi=150, bbox_inches="tight")
plt.show()

# %% Continent Bar
cont_avg = df_long.groupby("Continent")["MMR"].mean().sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.barh(cont_avg.index, cont_avg.values, color=sns.color_palette("muted", len(cont_avg)))
ax.set_title("Average MMR by Continent (all years)")
ax.set_xlabel("Average MMR")
for bar, val in zip(bars, cont_avg.values):
    ax.text(val + 5, bar.get_y() + bar.get_height() / 2, f"{val:.0f}", va="center")
plt.tight_layout()
plt.savefig(os.path.join(output_path, "03_Continent_Bar.png"), dpi=150, bbox_inches="tight")
plt.show()

# %% Top and Bottom Countries
country_avg = (
    df_long.groupby("Country")["MMR"]
    .mean()
    .sort_values(ascending=False)
)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Top 20
top20 = country_avg.head(20)
axes[0].barh(top20.index[::-1], top20.values[::-1], color="salmon")
axes[0].set_title("Top 20 Countries - Highest Average MMR")
axes[0].set_xlabel("Average MMR")

# Bottom 20
bot20 = country_avg.tail(20).sort_values()
axes[1].barh(bot20.index[::-1], bot20.values[::-1], color="steelblue")
axes[1].set_title("Bottom 20 Countries - Lowest Average MMR")
axes[1].set_xlabel("Average MMR")

plt.tight_layout()
plt.savefig(os.path.join(output_path, "04_Top_Bottom_Countries.png"), dpi=150, bbox_inches="tight")
plt.show()

# %% KDE Grid
rng = np.random.default_rng(42)
sample_years = sorted(rng.choice(range(1990, 2022), size=4, replace=False).tolist())

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
for i, yr in enumerate(sample_years):
    ax = axes[i // 2][i % 2]
    subset = df[df[str(yr)] > 0]
    sns.kdeplot(data=subset, x=str(yr), hue="Continent", ax=ax, fill=True, alpha=0.3)
    ax.set_title(f"MMR Distribution - {yr}")
    ax.set_xlabel("MMR")
plt.suptitle("Kernel Density Estimation of MMR for 4 Sample Years", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(output_path, "05_KDE_Grid.png"), dpi=150, bbox_inches="tight")
plt.show()

# %% Human Development Group Boxplot
hdg_order = ["Low", "Medium", "High", "Very High"]

fig, ax = plt.subplots(figsize=(10, 5))
sns.boxplot(
    data=df_long,
    x="Human Development Groups",
    y="MMR",
    order=hdg_order,
    palette="Set3",
    ax=ax,
)
ax.set_title("MMR Distribution Across Human Development Groups")
ax.set_xlabel("Human Development Group")
ax.set_ylabel("MMR")
plt.tight_layout()
plt.savefig(os.path.join(output_path, "06_HDG_Boxplot.png"), dpi=150, bbox_inches="tight")
plt.show()

# %% UNDP Boxplot
fig, ax = plt.subplots(figsize=(10, 5))
sns.boxplot(
    data=df_long[df_long["UNDP Developeing Regions"] != "0"],
    x="UNDP Developeing Regions",
    y="MMR",
    palette="Set2",
    ax=ax,
)
ax.set_title("MMR Distribution Across UNDP Developing Regions")
ax.set_xlabel("UNDP Region")
ax.set_ylabel("MMR")
plt.tight_layout()
plt.savefig(os.path.join(output_path, "07_UNDP_Boxplot.png"), dpi=150, bbox_inches="tight")
plt.show()

# %% Improvers_Risers
df["drop_1990_2021"] = df["1990"] - df["2021"]

top10_drop = df.nlargest(10, "drop_1990_2021")[["Country"] + year_cols]
top10_rise = df.nsmallest(10, "drop_1990_2021")[["Country"] + year_cols]

fig, axes = plt.subplots(1, 2, figsize=(18, 6))
for ax, subset, title, color in zip(
    axes,
    [top10_drop, top10_rise],
    ["Top 10 Biggest Drops in MMR (1990→2021)", "Top 10 Biggest Rises in MMR (1990→2021)"],
    [None, None],
):
    for _, row in subset.iterrows():
        ax.plot(year_cols, row[year_cols].values, label=row["Country"])
    ax.set_title(title)
    ax.set_xlabel("Year")
    ax.set_ylabel("MMR")
    ax.set_xticks(year_cols[::3])
    ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=7, ncol=2)
plt.tight_layout()
plt.savefig(os.path.join(output_path, "08_Improvers_Risers.png"), dpi=150, bbox_inches="tight")
plt.show()

# %% Correlation Heatmap
stride_years = year_cols[::3]

fig, ax = plt.subplots(figsize=(12, 10))
corr = df[stride_years].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", ax=ax,
            linewidths=0.3, annot_kws={"size": 7})
ax.set_title("Correlation Between MMR Values Across Sampled Years")
plt.tight_layout()
plt.savefig(os.path.join(output_path, "09_Correlation_Heatmap.png"), dpi=150, bbox_inches="tight")
plt.show()

# %% Choropleth
fig_map = px.choropleth(
    df_long,
    locations="ISO3",
    color="MMR",
    hover_name="Country",
    animation_frame="Year",
    color_continuous_scale="Reds",
    range_color=(0, df_long["MMR"].quantile(0.97)),
    title="Maternal Mortality Ratio by Country (1990–2021)",
    labels={"MMR": "MMR per 100k"},
)
fig_map.update_layout(height=500)
show_plotly_fig(fig_map, os.path.join(output_path, "10_Choropleth.html"))

# %% Scatterplot Human Development Index
df_2021 = df_long[df_long["Year"] == 2021].merge(
    df[["ISO3", "HDI Rank (2021)", "Human Development Groups"]],
    on="ISO3",
    how="left",
)

hdi_x_col = "HDI Rank (2021)_x" if "HDI Rank (2021)_x" in df_2021.columns else "HDI Rank (2021)"
fig_scatter = px.scatter(
    df_2021,
    x=hdi_x_col,
    y="MMR",
    color="Continent",
    hover_name="Country",
    size="MMR",
    title="2021 MMR vs HDI Rank - Colored by Continent",
    labels={hdi_x_col: "HDI Rank (2021)", "MMR": "MMR per 100k"},
    template="plotly_white",
)
show_plotly_fig(fig_scatter, os.path.join(output_path, "11_Scatter_HDI.html"))

# %% Feature Engineering
df_ml = df_long.copy()
df_ml["log10_MMR"] = np.log10(df_ml["MMR"].clip(lower=1))

cat_cols = ["Continent", "Hemisphere", "Human Development Groups", "UNDP Developeing Regions"]
le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    df_ml[col + "_enc"] = le.fit_transform(df_ml[col].astype(str))
    le_dict[col] = le

df_ml["decade"] = (df_ml["Year"] // 10) * 10
df_ml["years_elapsed"] = df_ml["Year"] - 1990
df_ml["hdi_quintile"] = pd.qcut(df_ml["HDI Rank (2021)"], q=5, labels=False, duplicates="drop")
df_ml["continent_hdg"] = (
    df_ml["Continent"].astype(str) + "_" + df_ml["Human Development Groups"].astype(str)
)
le_interaction = LabelEncoder()
df_ml["continent_hdg_enc"] = le_interaction.fit_transform(df_ml["continent_hdg"])

feature_cols = [c + "_enc" for c in cat_cols] + [
    "Year",
    "HDI Rank (2021)",
    "decade",
    "years_elapsed",
    "hdi_quintile",
    "continent_hdg_enc",
]
target_col = "log10_MMR"

df_model = df_ml[feature_cols + [target_col]].dropna().reset_index(drop=True)

# %% Normalization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_model[feature_cols])
y = df_model[target_col].values

X_df = pd.DataFrame(X_scaled, columns=feature_cols)
y_df = pd.Series(y, name=target_col)

# %% Train Test Split & Baseline
X = df_model[feature_cols].values
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

baseline_rmse = np.sqrt(mean_squared_error(y_test, [y_train.mean()] * len(y_test)))
print(f"Baseline RMSE (mean predictor): {baseline_rmse:.4f} log10-dex")

# %% Randomized Search CV
param_dist = {
    "n_estimators": sp.randint(200, 600),
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "num_leaves": [15, 31, 63, 127],
    "max_depth": [-1, 8, 12, 16],
    "min_child_samples": sp.randint(5, 30),
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
}

cv = KFold(n_splits=10, shuffle=True, random_state=42)

search = RandomizedSearchCV(
    LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1),
    param_distributions=param_dist,
    n_iter=30,
    scoring="neg_root_mean_squared_error",
    cv=cv,
    verbose=1,
    random_state=42,
    n_jobs=-1,
    refit=True,
)

if len(X_train) == 0:
    raise ValueError("X_train is empty; check df_model filtering before running LightGBM.")

search.fit(X_train, y_train)

best_lgb = search.best_estimator_
print("\nBest params:", search.best_params_)
print(f"Best CV RMSE : {-search.best_score_:.4f} log10-dex")

# %% Evaluate Test Set
y_pred = best_lgb.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
rmse_original = np.sqrt(mean_squared_error(10 ** y_test, 10 ** y_pred))

print("For Test dataset")
print(f"  RMSE  (log10 scale)    : {rmse:.4f} dex")
print(f"  RMSE  (original scale) : {rmse_original:.1f} deaths per 100k")
print(f"  R²                     : {r2:.4f}")
print(f"  Improvement over baseline: {(baseline_rmse - rmse) / baseline_rmse * 100:.2f}%")

# %% Feature Importance Plot
mdi_imp = pd.Series(best_lgb.feature_importances_, index=feature_cols).sort_values(ascending=False)
perm = permutation_importance(best_lgb, X_test, y_test, n_repeats=15, random_state=42, n_jobs=-1)
perm_imp = pd.Series(perm.importances_mean, index=feature_cols).sort_values(ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

axes[0].barh(mdi_imp.index[::-1], mdi_imp.values[::-1], color="steelblue")
axes[0].set_title("Feature Importance - MDI (Impurity)")
axes[0].set_xlabel("Mean Decrease in Impurity")

axes[1].barh(perm_imp.index[::-1], perm_imp.values[::-1], color="darkorange")
axes[1].set_title("Feature Importance - Permutation (Test Set)")
axes[1].set_xlabel("Mean Decrease in RMSE")

plt.tight_layout()
plt.savefig(os.path.join(output_path, "12_Feature_Importance.png"), dpi=150, bbox_inches="tight")
plt.show()

# %% Actual vs Predicted Plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(y_test, y_pred, alpha=0.4, s=15, color="steelblue")
lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
axes[0].plot(lims, lims, "r--", linewidth=1.5, label="Perfect fit")
axes[0].set_title(f"Actual vs Predicted (log10 scale)\nR² = {r2:.3f}")
axes[0].set_xlabel("Actual log10(MMR)")
axes[0].set_ylabel("Predicted log10(MMR)")
axes[0].legend()

axes[1].scatter(10 ** y_test, 10 ** y_pred, alpha=0.4, s=15, color="darkorange")
lims2 = [0, max((10 ** y_test).max(), (10 ** y_pred).max())]
axes[1].plot(lims2, lims2, "r--", linewidth=1.5, label="Perfect fit")
axes[1].set_title(f"Actual vs Predicted (original scale)\nRMSE = {rmse_original:.1f}")
axes[1].set_xlabel("Actual MMR")
axes[1].set_ylabel("Predicted MMR")
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(output_path, "13_Actual_vs_Predicted.png"), dpi=150, bbox_inches="tight")
plt.show()

# %% Residuals Plot
residuals = y_test - y_pred

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].scatter(y_pred, residuals, alpha=0.4, s=15, color="mediumpurple")
axes[0].axhline(0, color="red", linestyle="--", linewidth=1.5)
axes[0].set_title("Residuals vs Predicted")
axes[0].set_xlabel("Predicted log10(MMR)")
axes[0].set_ylabel("Residual")

axes[1].hist(residuals, bins=40, color="mediumpurple", edgecolor="white")
axes[1].set_title("Residual Distribution")
axes[1].set_xlabel("Residual (log10 scale)")
axes[1].set_ylabel("Count")

plt.tight_layout()
plt.savefig(os.path.join(output_path, "14_Residuals.png"), dpi=150, bbox_inches="tight")
plt.show()

# %% Save Model
model_bundle = {
    "model": best_lgb,
    "feature_cols": feature_cols,
    "label_encoders": le_dict,
    "le_interaction": le_interaction,
    "scaler": scaler,
    "target": target_col,
    "best_params": search.best_params_,
    "test_rmse_log": round(float(rmse), 4),
    "test_r2": round(float(r2), 4),
}

joblib.dump(model_bundle, MODEL_PATH)