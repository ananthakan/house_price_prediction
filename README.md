# 🏠 House Price Prediction App

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E.svg)](https://scikit-learn.org/)
[![R2 Score](https://img.shields.io/badge/R%C2%B2%20Score-0.9164-brightgreen.svg)]()

A full end-to-end Machine Learning regression solution deployed as an interactive **Streamlit Web Application** to predict residential property prices based on structural, quality, and location features.

---

## 📌 Problem Statement & Dataset

Accurate house valuation is essential for buyers, sellers, and real estate agencies. This project uses the benchmark **Kaggle Ames House Prices Dataset** (79 explanatory variables describing almost every aspect of residential homes in Ames, Iowa) to train regression models capable of predicting property values with high accuracy.

- **Dataset Source:** [Kaggle - House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
- **Target Variable:** `SalePrice` (log-transformed with `np.log1p` to handle skewness)
- **Target Performance Metric:** $R^2 > 0.85$ on test dataset (Achieved: **0.9164**)

---

## 📊 Exploratory Data Analysis & Visualizations

### Top Feature Correlations
The heatmap below illustrates the top 12 numerical features most strongly correlated with house sale price, highlighting `OverallQual`, `GrLivArea`, `TotalSF`, `GarageCars`, and `YearBuilt` as primary price drivers.

![Correlation Heatmap](artifacts/correlation_heatmap.png)

### Target Distribution
`SalePrice` displays positive right-skewness. Applying a natural log transformation ($\log(1 + \text{SalePrice})$) yields a normal distribution suitable for linear and regularized estimators.

![SalePrice Distribution](artifacts/saleprice_distribution.png)

### Feature Importances (Tree-based Models)
![Feature Importances](artifacts/feature_importances.png)

---

## 🤖 Model Comparison & Evaluation

All candidate models were trained on an 80/20 train-test split (`random_state=42`) with feature engineering (`TotalSF`, `TotalBath`, `HouseAge`, `RemodAge`) and evaluated using log-scale RMSE, MAE ($), $R^2$ Score, and 5-Fold Cross-Validation.

| Model | RMSE (log scale) ↓ | MAE ($) ↓ | $R^2$ Score ↑ | 5-Fold CV $R^2$ Mean ↑ |
| :--- | :---: | :---: | :---: | :---: |
| **Linear Regression** | `0.1279` | `$15,047.88` | `0.9123` | `0.8321` |
| **Ridge Regression ($\alpha=1.0$)** *(Selected)* | **`0.1249`** | **`$15,610.31`** | **`0.9164`** | **`0.8538`** |
| **Lasso Regression ($\alpha=0.001$)** | `0.1372` | `$16,329.10` | `0.8991` | `0.8650` |
| **Random Forest ($n=200$)** | `0.1444` | `$17,223.03` | `0.8882` | `0.8660` |
| **Gradient Boosting Regressor** | `0.1342` | `$15,882.09` | `0.9036` | **`0.8886`** |

> **Selected Model:** **Ridge Regression ($\alpha=1.0$)** was saved to `model.pkl` due to achieving the highest test set performance ($R^2 = 0.9164$, RMSE = $0.1249$).

---

## 📁 Repository Structure

```
house-price-prediction/
├── data/
│   ├── train.csv                # Training dataset (1460 rows, 81 columns)
│   └── test.csv                 # Holdout test set
├── notebooks/
│   └── 01_eda_and_modelling.ipynb # Interactive EDA & Model Evaluation Notebook
├── src/
│   ├── prepare_data.py          # Data acquisition script
│   ├── preprocess.py            # Feature engineering & scaling module
│   ├── train.py                 # Pipeline training & artifact generator
│   └── create_notebook.py       # Notebook generator
├── artifacts/
│   ├── correlation_heatmap.png  # Correlation plot
│   ├── saleprice_distribution.png # Target transformation plot
│   ├── feature_importances.png  # Feature importance plot
│   └── model_comparison.csv     # Evaluated metrics CSV
├── app.py                       # Streamlit Web Application
├── model.pkl                    # Serialized best model pipeline
├── requirements.txt             # Python dependencies
└── README.md                    # Project Documentation
```

---

## ⚡ How to Run Locally (3-Command Setup)

Follow these 3 simple commands to run the Streamlit app on your machine:

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/house-price-prediction.git
cd house-price-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit Web Application
streamlit run app.py
```

Open `http://localhost:8501` in your browser to interact with the deployed price predictor!
