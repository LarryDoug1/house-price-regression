import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

os.makedirs("figures", exist_ok=True)

print("=" * 60)
print("EVALUATING BEST MODEL")
print("=" * 60)

comparison = pd.read_csv("models/model_comparison.csv")
best_model_name = comparison.sort_values("R2", ascending=False).iloc[0]["Model"]
print(f"Best model: {best_model_name}")

housing = fetch_california_housing(as_frame=True)
df = housing.frame
X = df.drop(columns="MedHouseVal")
y = df["MedHouseVal"]

X["LogMedInc"] = np.log1p(X["MedInc"])
X["LogPopulation"] = np.log1p(X["Population"])
X["RoomsPerHousehold"] = X["AveRooms"] / X["HouseAge"].replace(0, 1)
X["BedroomRatio"] = X["AveBedrms"] / X["AveRooms"].replace(0, 1)

top_features = ["MedInc", "LogMedInc", "HouseAge", "AveRooms", "AveOccup", "Latitude", "Longitude"]
poly = joblib.load("models/poly_features.pkl")
X_poly = poly.transform(X[top_features])
poly_feature_names = poly.get_feature_names_out(top_features)
X_poly_df = pd.DataFrame(X_poly, columns=poly_feature_names, index=X.index)
X = pd.concat([X.drop(columns=top_features), X_poly_df], axis=1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = joblib.load("models/scaler.pkl")
X_test_scaled = scaler.transform(X_test)

model = joblib.load(f"models/{best_model_name}.pkl")
y_pred = model.predict(X_test_scaled)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
print(f"\n{best_model_name} Performance:")
print(f"  RMSE: {rmse:.4f}")
print(f"  R²:   {r2:.4f}")
print(f"  MAE:  {mae:.4f}")

print("\n[+] Generating evaluation figures...")

fig, ax = plt.subplots(figsize=(8, 7))
ax.scatter(y_test, y_pred, alpha=0.5, s=15, edgecolor="none")
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect Prediction")
ax.set_xlabel("Actual Median House Value ($100k)")
ax.set_ylabel("Predicted Median House Value ($100k)")
ax.set_title(f"Prediction vs Actual - {best_model_name}", fontweight="bold")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("figures/prediction_vs_actual.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("  Saved figures/prediction_vs_actual.png")

residuals = y_test - y_pred
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(residuals, bins=50, edgecolor="white", color="steelblue")
axes[0].axvline(0, color="red", linestyle="--", linewidth=1.5)
axes[0].set_title("Residual Distribution", fontweight="bold")
axes[0].set_xlabel("Residual ($100k)")
axes[0].set_ylabel("Frequency")

axes[1].scatter(y_pred, residuals, alpha=0.5, s=15, edgecolor="none")
axes[1].axhline(0, color="red", linestyle="--", linewidth=1.5)
axes[1].set_xlabel("Predicted Value ($100k)")
axes[1].set_ylabel("Residual ($100k)")
axes[1].set_title("Residuals vs Predicted", fontweight="bold")
axes[1].grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("figures/residual_analysis.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("  Saved figures/residual_analysis.png")

if best_model_name in ("RandomForest", "GradientBoosting", "XGBoost"):
    fig, ax = plt.subplots(figsize=(10, 8))
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        n_display = min(20, len(importances))
        indices = np.argsort(importances)[::-1][:n_display]
        feature_names_out = poly.get_feature_names_out(top_features)
        all_feature_names = (
            list(X.drop(columns=top_features).columns[:1])
            + list(feature_names_out)
        )
        all_feature_names = all_feature_names[: len(importances)]
        top_names = [all_feature_names[i] for i in indices]
        top_vals = importances[indices]

        colors = plt.cm.viridis(np.linspace(0.3, 0.9, n_display))
        ax.barh(range(n_display), top_vals[::-1], color=colors[::-1], edgecolor="none")
        ax.set_yticks(range(n_display))
        ax.set_yticklabels(top_names[::-1])
        ax.set_xlabel("Feature Importance")
        ax.set_title(f"Feature Importance - {best_model_name}", fontweight="bold")
        ax.grid(True, axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig("figures/feature_importance.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("  Saved figures/feature_importance.png")

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON TABLE")
print("=" * 60)
print(comparison.to_string(index=False))

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Best model:          {best_model_name}")
print(f"Test R²:             {r2:.4f}")
print(f"Test RMSE:           ${rmse*100:.2f}K")
print(f"Test MAE:            ${mae*100:.2f}K")
print(f"Mean house value:    ${y_test.mean()*100:.2f}K")
print(f"Number of features:  {X.shape[1]}")
print(f"Test samples:        {len(y_test)}")
print("[+] All evaluation figures saved to figures/")
print("=" * 60)
