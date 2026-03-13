# preprocessing.py
# Complete data preprocessing pipeline for Bank Customer Churn Prediction

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle

def load_data(filepath):
    """Load the dataset"""
    return pd.read_csv(filepath)

def remove_redundant_features(df):
    """Remove unnecessary columns like customer_id"""
    if 'customer_id' in df.columns:
        df = df.drop(columns=['customer_id'])
    return df

def encode_categorical(df):
    """Apply one-hot encoding to categorical variables"""
    return pd.get_dummies(df, columns=['country', 'gender'], drop_first=True)

def split_data(df, target_col='churn', test_size=0.2, valid_size=0.25, random_state=42):
    """Split data into train, validation, and test sets"""
    train_valid, test = train_test_split(df, test_size=test_size, random_state=random_state)
    train, valid = train_test_split(train_valid, test_size=valid_size, random_state=random_state)

    X_train = train.drop(target_col, axis=1)
    y_train = train[target_col]
    X_valid = valid.drop(target_col, axis=1)
    y_valid = valid[target_col]
    X_test = test.drop(target_col, axis=1)
    y_test = test[target_col]

    return X_train, X_valid, X_test, y_train, y_valid, y_test

def preprocess_pipeline(filepath):
    """Complete preprocessing pipeline"""
    print("Starting preprocessing pipeline...")

    # Load data
    df = load_data(filepath)
    print(f"Loaded data: {df.shape}")

    # Remove redundant features
    df = remove_redundant_features(df)
    print(f"After removing redundant features: {df.shape}")

    # Encode categorical variables
    df = encode_categorical(df)
    print(f"After encoding: {df.shape}")

    # Split data
    X_train, X_valid, X_test, y_train, y_valid, y_test = split_data(df)
    print(f"Training set: {X_train.shape}")
    print(f"Validation set: {X_valid.shape}")
    print(f"Test set: {X_test.shape}")

    return X_train, X_valid, X_test, y_train, y_valid, y_test

if __name__ == "__main__":
    # Example usage
    X_train, X_valid, X_test, y_train, y_valid, y_test = preprocess_pipeline("../dataset/Bank Customer Churn Prediction.csv")
