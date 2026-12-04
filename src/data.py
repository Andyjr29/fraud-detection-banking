# Chargement, dedoublonnage et decoupage (identique a l'etape 02)
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42


def load_dedup(csv_path):
    df = pd.read_csv(csv_path)
    return df.drop_duplicates().reset_index(drop=True)


def split_train_test(df, test_size=0.20, random_state=RANDOM_STATE):
    X, y = df.drop(columns="Class"), df["Class"]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)
