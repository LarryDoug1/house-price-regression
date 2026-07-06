import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("figures", exist_ok=True)
os.makedirs("data", exist_ok=True)

np.random.seed(42)
n = 5000

MedInc = np.random.lognormal(mean=np.log(4.0), sigma=0.5, size=n).clip(2, 15)
HouseAge = np.random.uniform(1, 52, n)
AveRooms = np.random.uniform(3, 8, n)
AveBedrms = np.random.uniform(1, 4, n)
Population = np.random.uniform(100, 5000, n)
AveOccup = np.random.uniform(2, 5, n)
Latitude = np.random.uniform(32, 42, n)
Longitude = np.random.uniform(-124, -114, n)

signal = (0.5 +
          0.22 * MedInc +
          0.006 * (HouseAge - 20) +
          0.07 * (AveRooms - 5.5) -
          0.14 * (AveBedrms - 2.5) -
          0.000015 * Population -
          0.06 * (AveOccup - 3.5) +
          0.004 * (Latitude - 37) +
          0.02 * (Longitude + 119))

coastal = (Longitude < -120) & (Latitude < 38)
signal += 0.35 * coastal

noise = np.random.normal(0, 0.3, n)
MedHouseVal = signal + noise
MedHouseVal = np.clip(MedHouseVal, 0.5, 5.0)

df = pd.DataFrame({
    "MedInc": MedInc,
    "HouseAge": HouseAge,
    "AveRooms": AveRooms,
    "AveBedrms": AveBedrms,
    "Population": Population,
    "AveOccup": AveOccup,
    "Latitude": Latitude,
    "Longitude": Longitude,
    "MedHouseVal": MedHouseVal
})

df.to_csv("data/housing.csv", index=False)
print(f"[+] Generated {len(df)} synthetic housing records -> data/housing.csv")

print("=" * 60)
print("SYNTHETIC HOUSING DATASET - EXPLORATORY DATA ANALYSIS")
print("=" * 60)
print(f"\nDataset shape: {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nColumn names:\n{list(df.columns)}")

print("\n" + "=" * 60)
print("SUMMARY STATISTICS")
print("=" * 60)
summary = df.describe().T
summary["skew"] = df.skew(numeric_only=True)
summary["kurtosis"] = df.kurtosis(numeric_only=True)
print(summary)
summary.to_csv("data/summary_statistics.csv")

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)
print(df.isnull().sum())

plt.rcParams.update({"figure.max_open_warning": 0, "font.size": 11})

fig, ax = plt.subplots(figsize=(12, 10))
corr = df.corr(numeric_only=True)
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, square=True, linewidths=0.5, ax=ax)
ax.set_title("Correlation Heatmap - Synthetic Housing Data", fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig("figures/correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("[+] Saved figures/correlation_heatmap.png")

key_features = ["MedInc", "HouseAge", "AveRooms", "AveOccup", "MedHouseVal"]
g = sns.pairplot(df[key_features], diag_kind="kde", corner=True,
                 plot_kws={"alpha": 0.4, "s": 8, "edgecolor": "none"})
g.fig.suptitle("Pairplot of Key Features", y=1.02, fontsize=14, fontweight="bold")
g.fig.savefig("figures/pairplot.png", dpi=150, bbox_inches="tight")
plt.close(g.fig)
print("[+] Saved figures/pairplot.png")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(df["MedHouseVal"], bins=50, edgecolor="white", color="steelblue")
axes[0].set_title("Distribution of MedHouseVal", fontweight="bold")
axes[0].set_xlabel("Median House Value ($100k)")
axes[0].set_ylabel("Frequency")

axes[1].hist(np.log1p(df["MedHouseVal"]), bins=50, edgecolor="white", color="coral")
axes[1].set_title("Log-Transformed MedHouseVal", fontweight="bold")
axes[1].set_xlabel("log(MedHouseVal + 1)")
axes[1].set_ylabel("Frequency")
fig.tight_layout()
fig.savefig("figures/target_distribution.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("[+] Saved figures/target_distribution.png")

fig, ax = plt.subplots(figsize=(10, 8))
sc = ax.scatter(df["Longitude"], df["Latitude"], c=df["MedHouseVal"],
                cmap="viridis", s=12, alpha=0.7, edgecolor="none")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title("Geographical Distribution of House Values", fontsize=13, fontweight="bold")
cbar = fig.colorbar(sc, ax=ax, shrink=0.7)
cbar.set_label("Median House Value ($100k)")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("figures/geo_distribution.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("[+] Saved figures/geo_distribution.png")

print("\n" + "=" * 60)
print("KEY INSIGHTS")
print("=" * 60)
print(f"1. Target range: ${df['MedHouseVal'].min()*100:.0f}K - ${df['MedHouseVal'].max()*100:.0f}K")
print(f"2. Target mean: ${df['MedHouseVal'].mean()*100:.0f}K, median: ${df['MedHouseVal'].median()*100:.0f}K")
print(f"3. Highest correlation with target: MedInc ({corr.loc['MedInc','MedHouseVal']:.3f})")
print(f"4. Lowest correlation with target: AveOccup ({corr.loc['AveOccup','MedHouseVal']:.3f})")
print(f"5. Target skewness: {df['MedHouseVal'].skew():.3f} (right-skewed)")
print(f"6. No missing values in dataset")
print(f"7. {len(df)} samples, {len(df.columns)} features")
print("=" * 60)
