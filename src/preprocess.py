import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET_COL = 'label'

def load_and_preprocess(
    path='data/digit_data.csv',
    test_size=0.20,
    random_state=42,
    save_preprocessor=True,
):
    df = pd.read_csv(path)
    print(f"[preprocess] Loaded {df.shape[0]:,} rows")

    X = df.drop(columns=[TARGET_COL]).values
    y = df[TARGET_COL].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    if save_preprocessor:
        Path('models').mkdir(exist_ok=True)
        joblib.dump(scaler, 'models/scaler.pkl')
        print("[preprocess] Scaler saved -> models/scaler.pkl")

    print(f"[preprocess] Train: {len(X_train):,} | Test: {len(X_test):,}")
    return X_train, X_test, y_train, y_test, scaler

if __name__ == "__main__":
    load_and_preprocess()