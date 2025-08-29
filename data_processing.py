# data_processing.py
import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np

def load_and_preprocess_data(file_path):
    df = pd.read_csv(file_path)

    # Handle missing values
    for column in df.columns:
        if df[column].isnull().any():
            if pd.api.types.is_numeric_dtype(df[column]):
                df[column].fillna(df[column].mean(), inplace=True)
            else:
                df[column].fillna(df[column].mode()[0], inplace=True)

    # Extract features and target
    if 'target' in df.columns:
        y = df['target']
        X = df.drop('target', axis=1)
    elif 'HeartDisease' in df.columns:
        y = df['HeartDisease']
        X = df.drop('HeartDisease', axis=1)
    else:
        raise ValueError("Target column not found.")

    # Replace numeric target values with labels
    if y.dtype in [np.int64, np.int32, 'int']:
        y = y.replace({0: 'Low', 1: 'Moderate', 2: 'High'})

    # Train-test split
    return train_test_split(X, y, test_size=0.2, random_state=42)
