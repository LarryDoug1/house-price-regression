import numpy as np
import pandas as pd
import os
import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

os.makedirs("models", exist_ok=True)

print("=" * 60)
print("LOADING AND PREPARING DATA")
print("=" * 60)
housing = fetch_california_housing(as_frame=True)
df = housing.frame
X = df.drop(columns="MedHouseVal")
y = df["MedHouseVal"]

X["LogMedInc"] = np.log1p(X["MedInc"])
X["LogPopulation"] = np.log1p(X["Population"])
X["RoomsPerHousehold"] = X["AveRooms"] / X["HouseAge"].replace(0, 1)
X["BedroomRatio"] = X["AveBedrms"] / X["AveRooms"].replace(0, 1)

top_features = ["MedInc", "LogMedInc", "HouseAge", "AveRooms", "AveOccup", "Latitude", "Longitude"]
poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=False)
X_poly = poly.fit_transform(X[top_features])
poly_feature_names = poly.get_feature_names_out(top_features)
X_poly_df = pd.DataFrame(X_poly, columns=poly_feature_names, index=X.index)
X = pd.concat([X.drop(columns=top_features), X_poly_df], axis=1)

print(f"Feature matrix shape after engineering: {X.shape}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(poly, "models/poly_features.pkl")

models = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(),
    "RandomForest": RandomForestRegressor(
        n_estimators=200, max_depth=15, random_state=42, n_jobs=-1
    ),
    "GradientBoosting": GradientBoostingRegressor(
        n_estimators=200, max_depth=6, random_state=42
    ),
    "XGBoost": None,
}

results = []

print("\n" + "=" * 60)
print("TRAINING MODELS")
print("=" * 60)

for name, model in models.items():
    if name == "XGBoost":
        from xgboost import XGBRegressor
        model = XGBRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            random_state=42, n_jobs=-1, verbosity=0
        )
        model.fit(X_train_scaled, y_train)

    elif name == "Ridge":
        param_grid = {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}
        gs = GridSearchCV(Ridge(random_state=42), param_grid, cv=5,
                          scoring="neg_mean_squared_error", n_jobs=-1)
        gs.fit(X_train_scaled, y_train)
        model = gs.best_estimator_
        print(f"  Best Ridge alpha: {gs.best_params_['alpha']}")

    elif name == "LinearRegression":
        model.fit(X_train_scaled, y_train)

    else:
        model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5,
                                scoring="r2")
    results.append({
        "Model": name,
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "MAE": round(mae, 4),
        "CV_R2_Mean": round(cv_scores.mean(), 4),
        "CV_R2_Std": round(cv_scores.std(), 4),
    })
    print(f"\n  {name}:")
    print(f"    RMSE: {rmse:.4f}")
    print(f"    R²:   {r2:.4f}")
    print(f"    MAE:  {mae:.4f}")
    print(f"    CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    joblib.dump(model, f"models/{name}.pkl")

results_df = pd.DataFrame(results).sort_values("R2", ascending=False)
results_df.to_csv("models/model_comparison.csv", index=False)

print("\n" + "=" * 60)
print("MODEL COMPARISON (sorted by R²)")
print("=" * 60)
print(results_df.to_string(index=False))
print("\nBest model saved to models/")
print("[+] All models saved to models/")
print("[+] Comparison saved to models/model_comparison.csv")
