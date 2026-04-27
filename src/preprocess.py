import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def load_data(url: str) -> pd.DataFrame:
    """Loads the raw customer churn dataset from the given URL."""
    return pd.read_csv(url)

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Cleans dataframe: explicitly converts TotalCharges to numeric handling whitespaces, drops customerID."""
    df_clean = df.copy()
    if 'customerID' in df_clean.columns:
        df_clean = df_clean.drop('customerID', axis=1)
    df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'], errors='coerce')
    df_clean['TotalCharges'] = df_clean['TotalCharges'].fillna(df_clean['TotalCharges'].median())
    return df_clean

def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Applies binary and one-hot encoding on categorical features."""
    df_enc = df.copy()
    binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
    for col in binary_cols:
        if col in df_enc.columns:
            # specifically for gender, encode Male/Female
            if col == 'gender':
                df_enc[col] = df_enc[col].map({'Female': 0, 'Male': 1})
            else:
                df_enc[col] = df_enc[col].map({'No': 0, 'Yes': 1})
    
    ohe_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 
                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 
                'Contract', 'PaymentMethod']
    
    # only dummy the ones actually present
    ohe_cols = [c for c in ohe_cols if c in df_enc.columns]
    df_enc = pd.get_dummies(df_enc, columns=ohe_cols, drop_first=True)
    return df_enc

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Creates new features like AvgMonthlySpend and tenure_group."""
    df_eng = df.copy()
    df_eng['AvgMonthlySpend'] = df_eng['TotalCharges'] / (df_eng['tenure'] + 1)
    
    conditions = [
        (df_eng['tenure'] <= 12),
        (df_eng['tenure'] > 12) & (df_eng['tenure'] <= 24),
        (df_eng['tenure'] > 24) & (df_eng['tenure'] <= 48),
        (df_eng['tenure'] > 48)
    ]
    choices = [0, 1, 2, 3] # mapping to ordinal
    df_eng['tenure_group'] = np.select(conditions, choices, default=3)
    return df_eng

def scale_features(df: pd.DataFrame, scaler=None):
    """Scales numeric features. Fits a new given StandardScaler if None is provided."""
    df_scaled = df.copy()
    scale_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'AvgMonthlySpend']
    
    if scaler is None:
        scaler = StandardScaler()
        df_scaled[scale_cols] = scaler.fit_transform(df_scaled[scale_cols])
    else:
        df_scaled[scale_cols] = scaler.transform(df_scaled[scale_cols])
        
    return df_scaled, scaler

def full_pipeline(url: str):
    """Executes the complete preprocessing pipeline and returns processed dataframe and fitted scaler."""
    df_raw = load_data(url)
    df_clean = clean_data(df_raw)
    df_eng = engineer_features(df_clean)
    df_enc = encode_features(df_eng)
    df_scaled, scaler = scale_features(df_enc)
    return df_scaled, scaler
