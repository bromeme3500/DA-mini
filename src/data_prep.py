# src/data_prep.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

def load_data(path='data/train.csv'):
    return pd.read_csv(path)

def preprocess(df, save_pipeline_path=None):
    df = df.copy()

    # Drop Loan_ID (not useful for prediction)
    df = df.drop(columns=['Loan_ID'])

    # Handle missing values
    df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())
    df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(360)
    df['Credit_History'] = df['Credit_History'].fillna(1.0)
    df = df.fillna(df.mode().iloc[0])  # fill categorical with mode

    # Encode target
    df['Loan_Status'] = df['Loan_Status'].map({'Y':1, 'N':0})

    X = df.drop(columns=['Loan_Status'])
    y = df['Loan_Status']

    # Split features
    numeric_features = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']
    categorical_features = ['Gender','Married','Dependents','Education','Self_Employed','Property_Area']

    numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])
    categorical_transformer = Pipeline(steps=[('onehot', OneHotEncoder(handle_unknown='ignore'))])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    preprocessor.fit(X_train)

    if save_pipeline_path:
        joblib.dump(preprocessor, save_pipeline_path)

    return X_train, X_test, y_train, y_test, preprocessor

if __name__ == "__main__":
    df = load_data()
    preprocess(df, save_pipeline_path="models/preprocessor.pkl")
    print("✅ Preprocessing pipeline saved.")
