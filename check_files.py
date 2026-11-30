import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import matplotlib.pyplot as plt
import seaborn as sns
import scipy

ryxa = pd.read_csv('CYC.csv')
fft_features = pd.read_csv('extracted_fft_data.csv')
raw_series = pd.read_csv('extracted_signals.csv')

print(f"Ryxa shape: {ryxa.shape}")
print(f"FFT features shape: {fft_features.shape}")
print(f"Raw series shape: {raw_series.shape}")  

print(ryxa.head())
print(fft_features.head())
print(raw_series.head())

sub_ryxa = ryxa['subject']
fft_subjects = fft_features['Subject']
raw_subjects = raw_series['Subject']

rec_ryxa = ryxa['file']
rec_fft = fft_features['Recording']
rec_raw = raw_series['Recording']   

print(ryxa['subject'] == fft_features['Subject'])
print(ryxa['file'] == fft_features['Recording'])  