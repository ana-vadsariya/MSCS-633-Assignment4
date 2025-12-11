import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_and_preprocess(csv_path: str):
    df = pd.read_csv(csv_path)

    X = df.drop(columns=["Class"])
    y = df["Class"]

    return X, y
