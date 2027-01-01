import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib

# Ordinal mapping dictionary
QUALITY_MAPPING = {'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1, 'None': 0, 'NA': 0}

ORDINAL_COLS = ['ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 'HeatingQC', 'KitchenQual', 'GarageQual', 'GarageCond']

def clean_and_engineer_features(df_input, is_train=True):
    """
    Cleans data and applies feature engineering based on specification:
    - Drop columns with >40% missing values ('Alley', 'MasVnrType', 'FireplaceQu', 'PoolQC', 'Fence', 'MiscFeature')
    - Fill missing numerics with median, categoricals with mode / 'None'
    - Create TotalSF = 1stFlrSF + 2ndFlrSF + TotalBsmtSF
    - Create TotalBath, HouseAge, RemodAge
    - Encode ordinal features
    """
    df = df_input.copy()
    
    # Drop columns with >40% missing values
    drop_cols = ['Alley', 'MasVnrType', 'FireplaceQu', 'PoolQC', 'Fence', 'MiscFeature']
    cols_to_drop = [c for c in drop_cols if c in df.columns]
    df = df.drop(columns=cols_to_drop)
    
    # Feature Engineering
    bsmt_sf = df['TotalBsmtSF'].fillna(0) if 'TotalBsmtSF' in df.columns else 0
    flr1_sf = df['1stFlrSF'].fillna(0) if '1stFlrSF' in df.columns else 0
    flr2_sf = df['2ndFlrSF'].fillna(0) if '2ndFlrSF' in df.columns else 0
    df['TotalSF'] = flr1_sf + flr2_sf + bsmt_sf
    
    full_bath = df['FullBath'].fillna(0) if 'FullBath' in df.columns else 0
    half_bath = df['HalfBath'].fillna(0) if 'HalfBath' in df.columns else 0
    bsmt_full = df['BsmtFullBath'].fillna(0) if 'BsmtFullBath' in df.columns else 0
    bsmt_half = df['BsmtHalfBath'].fillna(0) if 'BsmtHalfBath' in df.columns else 0
    df['TotalBath'] = full_bath + 0.5 * half_bath + bsmt_full + 0.5 * bsmt_half
    
    yr_sold = df['YrSold'] if 'YrSold' in df.columns else 2010
    yr_built = df['YearBuilt'] if 'YearBuilt' in df.columns else 1970
    yr_remod = df['YearRemodAdd'] if 'YearRemodAdd' in df.columns else yr_built
    
    df['HouseAge'] = (yr_sold - yr_built).clip(lower=0)
    df['RemodAge'] = (yr_sold - yr_remod).clip(lower=0)
    df['IsRemodeled'] = (df['YearRemodAdd'] != df['YearBuilt']).astype(int)
    
    # Ordinal Encoding
    for col in ORDINAL_COLS:
        if col in df.columns:
            df[col] = df[col].astype(str).map(QUALITY_MAPPING).fillna(0)
            
    return df

def build_preprocessor(X):
    """
    Builds Scikit-Learn ColumnTransformer for numeric scaling and categorical one-hot encoding.
    """
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Remove Id if present
    if 'Id' in numeric_features:
        numeric_features.remove('Id')
        
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    
    return preprocessor, numeric_features, categorical_features
