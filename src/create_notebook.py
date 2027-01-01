import json
import os

def generate_notebook():
    os.makedirs('notebooks', exist_ok=True)
    
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# House Price Prediction - Exploratory Data Analysis & Modeling\n",
                    "\n",
                    "**Project Overview:**\n",
                    "Build a regression model to predict residential house prices in Ames, Iowa using the classic Kaggle dataset.\n",
                    "\n",
                    "**Objectives:**\n",
                    "- Load & explore data structure\n",
                    "- Perform Exploratory Data Analysis (EDA) & correlation visualisations\n",
                    "- Data cleaning & missing value handling\n",
                    "- Feature Engineering (`TotalSF`, `TotalBath`, `HouseAge`, etc.)\n",
                    "- Train & compare Linear Regression, Ridge, Lasso, Random Forest, and Gradient Boosting\n",
                    "- Evaluate models using RMSE (log scale), MAE ($), and R² score (Target: R² > 0.85)\n",
                    "- Save trained pipeline to `model.pkl` for Streamlit deployment"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "import joblib\n",
                    "\n",
                    "from sklearn.model_selection import train_test_split, cross_val_score\n",
                    "from sklearn.linear_model import LinearRegression, Ridge, Lasso\n",
                    "from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor\n",
                    "from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score\n",
                    "\n",
                    "%matplotlib inline\n",
                    "sns.set_style('whitegrid')"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 1. Load Data"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "df_raw = pd.read_csv('../data/train.csv')\n",
                    "print(f\"Data shape: {df_raw.shape}\")\n",
                    "df_raw.head()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 2. Target Variable Analysis (SalePrice)"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "fig, ax = plt.subplots(1, 2, figsize=(14, 5))\n",
                    "sns.histplot(df_raw['SalePrice'], kde=True, ax=ax[0], color='skyblue')\n",
                    "ax[0].set_title('Original SalePrice (Right-skewed)')\n",
                    "\n",
                    "sns.histplot(np.log1p(df_raw['SalePrice']), kde=True, ax=ax[1], color='salmon')\n",
                    "ax[1].set_title('Log-Transformed SalePrice (log1p)')\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 3. Correlation Analysis"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "plt.figure(figsize=(10, 8))\n",
                    "numeric_df = df_raw.select_dtypes(include=['int64', 'float64'])\n",
                    "top_corr = numeric_df.corr()['SalePrice'].abs().sort_values(ascending=False).head(12).index\n",
                    "sns.heatmap(numeric_df[top_corr].corr(), annot=True, fmt='.2f', cmap='coolwarm')\n",
                    "plt.title('Top 12 Features Correlation Matrix')\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 4. Feature Engineering & Preprocessing"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import sys\n",
                    "sys.path.append('../src')\n",
                    "from preprocess import clean_and_engineer_features, build_preprocessor\n",
                    "\n",
                    "df_clean = clean_and_engineer_features(df_raw)\n",
                    "X = df_clean.drop(columns=['SalePrice', 'Id'], errors='ignore')\n",
                    "y_log = np.log1p(df_clean['SalePrice'])\n",
                    "\n",
                    "X_train, X_test, y_train, y_test = train_test_split(X, y_log, test_size=0.2, random_state=42)\n",
                    "preprocessor, num_cols, cat_cols = build_preprocessor(X_train)\n",
                    "\n",
                    "X_train_proc = preprocessor.fit_transform(X_train)\n",
                    "X_test_proc = preprocessor.transform(X_test)\n",
                    "print(f\"Processed Train Shape: {X_train_proc.shape}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 5. Model Training & Comparison"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "models = {\n",
                    "    'Linear Regression': LinearRegression(),\n",
                    "    'Ridge (alpha=1.0)': Ridge(alpha=1.0, random_state=42),\n",
                    "    'Lasso (alpha=0.001)': Lasso(alpha=0.001, random_state=42, max_iter=5000),\n",
                    "    'Random Forest (n=200)': RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42),\n",
                    "    'Gradient Boosting': GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=42)\n",
                    "}\n",
                    "\n",
                    "results = {}\n",
                    "for name, model in models.items():\n",
                    "    model.fit(X_train_proc, y_train)\n",
                    "    preds_log = model.predict(X_test_proc)\n",
                    "    rmse = np.sqrt(mean_squared_error(y_test, preds_log))\n",
                    "    mae = mean_absolute_error(np.expm1(y_test), np.expm1(preds_log))\n",
                    "    r2 = r2_score(y_test, preds_log)\n",
                    "    cv = cross_val_score(model, X_train_proc, y_train, cv=5, scoring='r2').mean()\n",
                    "    \n",
                    "    results[name] = {'RMSE (log)': round(rmse, 4), 'MAE ($)': round(mae, 2), 'R² Score': round(r2, 4), '5-Fold CV R²': round(cv, 4)}\n",
                    "\n",
                    "results_df = pd.DataFrame(results).T\n",
                    "results_df"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 6. Save Deployed Model"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "best_model = models['Ridge (alpha=1.0)']\n",
                    "pipeline = {\n",
                    "    'preprocessor': preprocessor,\n",
                    "    'model': best_model,\n",
                    "    'model_name': 'Ridge (alpha=1.0)',\n",
                    "    'r2_score': results_df.loc['Ridge (alpha=1.0)', 'R² Score'],\n",
                    "    'num_cols': num_cols,\n",
                    "    'cat_cols': cat_cols\n",
                    "}\n",
                    "joblib.dump(pipeline, '../model.pkl')\n",
                    "print('Model successfully saved to ../model.pkl')"
                ]
            }
        ],
        "metadata": {
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    with open('notebooks/01_eda_and_modelling.ipynb', 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=2)
        
    print("Created notebooks/01_eda_and_modelling.ipynb")

if __name__ == '__main__':
    generate_notebook()
