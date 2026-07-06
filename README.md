# House Price Regression

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-green)](https://xgboost.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

Comparative regression analysis for predicting median house prices using polynomial feature engineering, multiple regressor architectures, and cross-validated hyperparameter tuning.

## Project Overview

House price prediction is a classic regression problem in real estate analytics and urban planning. This project:

- **Generates** realistic synthetic housing data (5,000 records, 8 features)
- **Engineers** polynomial interaction terms and log transforms
- **Trains** five regression models with cross-validation
- **Evaluates** using R², RMSE, MAE, and residual diagnostics
- **Analyzes** feature importance and geographical price patterns

## Dataset

Synthetic housing dataset mimicking the California Housing market with the following features:

| Feature | Description | Range |
|---|---|---|
| MedInc | Median household income | 2.0 – 15.0 ($10k units) |
| HouseAge | Median house age | 1 – 52 years |
| AveRooms | Average rooms per household | 3.0 – 8.0 |
| AveBedrms | Average bedrooms per household | 1.0 – 4.0 |
| Population | Block group population | 100 – 5,000 |
| AveOccup | Average household occupancy | 2.0 – 5.0 |
| Latitude | Geographic latitude | 32.5 – 42.0 |
| Longitude | Geographic longitude | -124.0 – -114.0 |

**Target:** `MedHouseVal` — Median house value ($50k – $500k)

## Models Evaluated

| Model | RMSE ($100k) | R² | MAE ($100k) | CV R² (Mean) | CV R² (Std) |
|---|---|---|---|---|---|
| **Linear Regression** | **0.3051** | **0.7603** | 0.2461 | 0.7481 | 0.0046 |
| Ridge (CV) | 0.3053 | 0.7601 | 0.2461 | 0.7482 | 0.0043 |
| Gradient Boosting | 0.3155 | 0.7437 | 0.2534 | 0.7293 | 0.0090 |
| Random Forest | 0.3185 | 0.7388 | 0.2574 | 0.7257 | 0.0041 |
| XGBoost | 0.3201 | 0.7362 | 0.2550 | 0.7279 | 0.0119 |

### Prediction vs. Actual (Best Model: Linear Regression)

![Prediction vs Actual](figures/prediction_vs_actual.png)

### Residual Analysis

![Residual Analysis](figures/residual_analysis.png)

### Correlation Heatmap

![Correlation Heatmap](figures/correlation_heatmap.png)

### Geographic Distribution of House Values

![Geographic Distribution](figures/geo_distribution.png)

### Target Variable Distribution

![Target Distribution](figures/target_distribution.png)

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Step 1: Generate synthetic housing dataset and explore
python explore_data.py

# Step 2: Train regression models with feature engineering
python train_regression.py

# Step 3: Evaluate and generate diagnostic plots
python evaluate_regression.py
```

### Output Structure

```
house-price-regression/
├── data/
│   └── housing.csv                    # Generated housing dataset
├── models/
│   ├── LinearRegression.pkl
│   ├── Ridge.pkl
│   ├── RandomForest.pkl
│   ├── GradientBoosting.pkl
│   ├── XGBoost.pkl
│   ├── scaler.pkl
│   └── model_comparison.csv
├── figures/
│   ├── correlation_heatmap.png
│   ├── geo_distribution.png
│   ├── pairplot.png
│   ├── target_distribution.png
│   ├── prediction_vs_actual.png
│   └── residual_analysis.png
├── explore_data.py
├── train_regression.py
├── evaluate_regression.py
└── requirements.txt
```

## Key Findings

- **Linear Regression** with polynomial features achieved the best R² (0.7603) and lowest RMSE ($30,510)
- **Ridge Regression** performed nearly identically (R² = 0.7601) with better cross-validation stability
- All models achieved R² > 0.73, confirming the synthetic data has consistent predictive structure
- Residuals are approximately normally distributed with slight right skew at high price ranges
- Geographic features (latitude/longitude) captured meaningful regional price variation

## Dependencies

- numpy, pandas (data manipulation)
- scikit-learn (regression models, preprocessing, cross-validation, metrics)
- xgboost (gradient boosting)
- matplotlib, seaborn (visualization)
- joblib (model serialization)

## Author

**Larry Adjokatse**  
Data Science Professional  
larrydoug23@gmail.com
