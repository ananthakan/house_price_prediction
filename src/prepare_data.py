import os
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
import pandas as pd

def download_and_save_data():
    os.makedirs('data', exist_ok=True)
    print("Fetching Kaggle Ames House Prices dataset from OpenML...")
    df = fetch_openml(name='house_prices', as_frame=True).frame
    
    # Save raw full dataframe as train.csv if not present
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    
    # Keep target SalePrice in train.csv
    df.to_csv('data/train.csv', index=False)
    
    # Save test set without SalePrice for test.csv mimicry
    test_features = test_df.drop(columns=['SalePrice'])
    test_features.to_csv('data/test.csv', index=False)
    
    print(f"Data saved successfully! train.csv shape: {df.shape}, test.csv shape: {test_features.shape}")

if __name__ == '__main__':
    download_and_save_data()
