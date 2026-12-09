import numpy as np
import pandas as pd

data_path = 'extracted_signals.csv'

data = pd.read_csv(data_path)

print(data.head())

print(60 * '#')

print(data.columns)

print(60 * '#')

print(data.shape)