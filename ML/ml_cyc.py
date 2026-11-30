import pandas as pd
import numpy as np

data = pd.read_csv('extracted_fft_data.csv')

X = data.drop(columns=["Subject", "Recording"])
print(f"Features shape: {X.shape}")
print(f"Features columns: {X.columns.tolist()}")
print(X.head())