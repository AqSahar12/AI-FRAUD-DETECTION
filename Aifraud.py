import os
import uuid
import threading
import time
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, send_file, render_template
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.pipeline import Pipeline # Unused, can be removed
from sklearn.utils import class_weight
from sklearn.metrics import precision_recall_curve
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from keras.models import Sequential
from keras.layers import Dense, Dropout, BatchNormalization
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping
from keras import backend as K
import tensorflow as tf
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from datetime import datetime

# IMPORTANT: Set the matplotlib backend before importing pyplot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Set plot style for better aesthetics
sns.set_style("whitegrid")

try:
    # Read the CSV file into a pandas DataFrame, specifying the semicolon delimiter
    file_path = 'trans.csv'
    df = pd.read_csv(file_path, delimiter=';')
    print(f"Successfully read the CSV file: '{file_path}' with semicolon delimiter\n")

    # --- Data Preprocessing (Missing Values and Categorical Encoding) ---
    print("--- Data Preprocessing: Handling Missing Values and Encoding Categorical Features ---\n")

    # Handle missing values based on data type
    for col in df.columns:
        if df[col].dtype == 'object':
            # For object (categorical) columns, fill NaNs with the mode
            df[col] = df[col].fillna(df[col].mode()[0])
        else:
            # For numerical columns, convert to numeric (coercing errors to NaN)
            # then fill NaNs with the mean
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df[col].fillna(df[col].mean())
    print("Missing values handled: Object columns filled with mode, numeric with mean.\n")

    # Encode categorical columns to numerical using factorize
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = pd.factorize(df[col])[0]
    print("Categorical columns encoded to numerical using pd.factorize.\n")
    print("Preprocessing complete.\n")


    # --- Initial Data Exploration (after preprocessing) ---
    print("--- First 5 rows of the DataFrame (df.head()) after preprocessing ---\n")
    print(df.head())
    print("\n")

    print("--- Descriptive statistics of the DataFrame (df.describe()) after preprocessing ---\n")
    print(df.describe())
    print("\n")

    print("--- General information about the DataFrame (df.info()) after preprocessing ---\n")
    df.info()
    print("\n")

    print("--- Null values per column (df.isnull().sum()) after preprocessing ---\n")
    print(df.isnull().sum()) # Should ideally be all zeros after handling
    print("\n")

    print("--- All Column Names in the DataFrame (df.columns) ---\n")
    for col in df.columns:
        print(f"- {col}")
    print("\n")

    # Note: Unique values for object columns might not be relevant after factorize,
    # as they are now numerical. This section will likely print nothing or numerical unique values.
    print("--- Unique values for (originally) non-numeric columns (if applicable) ---\n")
    for column in df.select_dtypes(include='object').columns:
        print(f"Unique values in column '{column}':")
        print(df[column].unique())
        print("-" * 30)
    print("\n")


    # --- Normalization (Feature Scaling) ---
    print("--- Applying Normalization (Min-Max Scaling) ---\n")
    # Select numerical columns for scaling (all except 'trans_id' which is an identifier)
    # Ensure 'operation' is not scaled if it's considered a target, but for correlation, it's fine.
    numerical_cols_for_scaling = [col for col in df.columns if df[col].dtype != 'object' and col != 'trans_id']

    scaler = MinMaxScaler()
    df[numerical_cols_for_scaling] = scaler.fit_transform(df[numerical_cols_for_scaling])
    print("Numerical features scaled to a range between 0 and 1.\n")

    print("--- First 5 rows of the DataFrame (df.head()) after Normalization ---\n")
    print(df.head())
    print("\n")


    # --- Pearson Correlation Matrix ---
    print("--- Pearson Correlation Matrix (after normalization) ---\n")
    # Calculate the Pearson correlation matrix for all numerical columns
    correlation_matrix = df.corr(method='pearson')

    # Plot the heatmap
    plt.figure(figsize=(12, 10))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
    plt.title('Pearson Correlation Matrix of Features (After Normalization)')
    plt.show()
    print("Plot: Pearson Correlation Matrix displayed. This is the result of the correlation analysis.\n")


    # --- Isolation Forest for Anomaly Detection ---
    print("--- Applying Isolation Forest for Anomaly Detection (on normalized data) ---\n")
    # Select numerical features for Isolation Forest
    # All columns are numerical and normalized now, excluding 'trans_id'.
    numerical_features_for_isof = [col for col in df.columns if col != 'trans_id']

    # Create a copy for ISOF to avoid SettingWithCopyWarning
    df_isof = df[numerical_features_for_isof].copy()

    if not df_isof.empty and len(numerical_features_for_isof) > 0:
        # Initialize Isolation Forest model
        # contamination: The proportion of outliers in the dataset. Adjust as needed.
        iso_forest = IsolationForest(random_state=42, contamination=0.01) # Assuming 1% outliers

        # Fit the model and predict anomalies (-1 for outliers, 1 for inliers)
        df['is_outlier'] = iso_forest.fit_predict(df_isof) # Add outlier flag to original df
        print("Isolation Forest applied to numerical features.\n")

        # Count outliers
        outlier_count = df[df['is_outlier'] == -1].shape[0]
        print(f"Number of anomalies detected by Isolation Forest: {outlier_count}")
        print(f"Percentage of anomalies: {outlier_count / len(df) * 100:.2f}%\n")

        # Display some of the detected outliers
        print("--- Sample of detected anomalies (is_outlier = -1) ---\n")
        print(df[df['is_outlier'] == -1].head())
        print("\n")
    else:
        print("No suitable numerical data available for Isolation Forest after preprocessing.\n")


    # --- Imbalance Handling: SMOTE and Undersampling ---
    print("--- Addressing Class Imbalance (SMOTE and Undersampling) ---\n")
    # For demonstration, let's assume 'operation' is our target variable (y)
    # and other numerical columns are our features (X).
    # 'operation' is already encoded and features are normalized.

    # Identify features (X) and target (y) for imbalance handling
    # Exclude 'trans_id' and 'is_outlier' (if present) from features
    features_for_imbalance = [col for col in df.columns if col != 'trans_id' and col != 'operation' and col != 'is_outlier']
    target_column = 'operation'

    # Ensure target column exists (it should after preprocessing)
    if target_column not in df.columns:
        print(f"Error: Target column '{target_column}' not found for imbalance handling after preprocessing.")
    else:
        X = df[features_for_imbalance]
        y = df[target_column] # 'operation' is already encoded numerically

        # Explicitly convert y to integer type to ensure it's treated as discrete labels
        y = y.astype(int) # This line was added to fix the error

        print(f"Original class distribution of '{target_column}':")
        print(y.value_counts())
        print("\n")

        # --- Plot Before Imbalance Fix ---
        plt.figure(figsize=(10, 6))
        sns.countplot(x=y, palette='viridis')
        plt.title(f'Class Distribution of "{target_column}" Before Imbalance Fix')
        plt.xlabel(f'{target_column} (Encoded)')
        plt.ylabel('Count')
        plt.tight_layout()
        plt.show()
        print("Plot: Class Distribution Before Imbalance Fix displayed.\n")

        # --- Apply SMOTE ---
        print("--- Applying SMOTE (Over-sampling minority class) ---")
        smote = SMOTE(random_state=42)
        X_resampled_smote, y_resampled_smote = smote.fit_resample(X, y)

        print(f"Class distribution of '{target_column}' after SMOTE:")
        print(y_resampled_smote.value_counts())
        print("\n")

        # --- Plot After SMOTE ---
        plt.figure(figsize=(10, 6))
        sns.countplot(x=y_resampled_smote, palette='viridis')
        plt.title(f'Class Distribution of "{target_column}" After SMOTE')
        plt.xlabel(f'{target_column} (Encoded)')
        plt.ylabel('Count')
        plt.tight_layout()
        plt.show()
        print("Plot: Class Distribution After SMOTE displayed.\n")

        # --- Apply Random Undersampling ---
        print("--- Applying Random Undersampling (Under-sampling majority class) ---")
        undersampler = RandomUnderSampler(random_state=42)
        X_resampled_undersample, y_resampled_undersample = undersampler.fit_resample(X, y)

        print(f"Class distribution of '{target_column}' after Undersampling:")
        print(y_resampled_undersample.value_counts())
        print("\n")

        # --- Plot After Undersampling ---
        plt.figure(figsize=(10, 6))
        sns.countplot(x=y_resampled_undersample, palette='viridis')
        plt.title(f'Class Distribution of "{target_column}" After Undersampling')
        plt.xlabel(f'{target_column} (Encoded)')
        plt.ylabel('Count')
        plt.tight_layout()
        plt.show()
        print("Plot: Class Distribution After Undersampling displayed.\n")

except FileNotFoundError:
    print(f"Error: The file '{file_path}' was not found. Please ensure 'trans.csv' is in the same directory as this script.")
except pd.errors.EmptyDataError:
    print(f"Error: The file '{file_path}' is empty.")
except ImportError as ie:
    print(f"Missing required library: {ie}. Please install it using 'pip install pandas scikit-learn matplotlib seaborn imbalanced-learn'")
except Exception as e:
    print(f"An unexpected error occurred: {e}")
