import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import scipy



sns.set_context('paper')


import numpy as np
from scipy.fft import rfft, rfftfreq

def compute_fft(signal, fs):
    """
    Compute the one-sided amplitude spectrum of a real signal.

    signal: time-domain signal (1-D array)
    fs: sampling frequency in Hz (e.g. 200)

    Returns
    -------
    freqs     : frequencies of each coefficient, 0 - fs/2 (Hz)
    amplitude : peak amplitude at each frequency (same units as signal)
    phase     : phase of each coefficient (radians)
    """
    signal = np.asarray(signal, dtype=float)
    n = len(signal)

    coeffs = rfft(signal)                 # Fourier coefficients, positive freqs only
    freqs = rfftfreq(n, d=1/fs)

    amplitude = np.abs(coeffs) / n
    amplitude[1:] *= 2                    # one-sided: account for negative freqs
    if n % 2 == 0:
        amplitude[-1] /= 2                # Nyquist bin has no mirror, don't double

    phase = np.angle(coeffs)
    return freqs, amplitude, phase

#### This code is used to get the ecg time series as well as the fft data from the raw ECG siganl.

path = '/Users/sultm0a/Downloads/ECG_timeseries'
subjects = sorted(os.listdir(path))
print(subjects)
print(len(subjects))


mat_data = scipy.io.loadmat('/Users/sultm0a/Downloads/ECG_timeseries/Person_003/m003_9_wksp.mat', simplify_cells=True)
print(mat_data['OUTPUT']['ECGanalysis']['y'].keys())
y = mat_data['OUTPUT']['ECGanalysis']['y']['y_t'].astype(float).reshape(1,-1)
print(f"y shape: {y.shape}")

sns.lineplot(data=y[:,:500].flatten())
plt.xlabel('Time')
plt.ylabel('Amplitude')
plt.show()








files = []
tf    = 0
for subject in subjects:
    subject_path = os.path.join(path, subject)
    if os.path.isdir(subject_path):
        subject_files = sorted(os.listdir(subject_path))
        for file in subject_files:
            if file.startswith('m') and file.endswith('.mat'):
                files.append(os.path.join(subject_path, file))
                tf += 1

print(files)
print(f"Total files found: {tf}")
print(f"Total subjects found: {len(subjects)}")
print(f"Total files found: {len(files)}")



greater = 0
signals = np.zeros((tf, 12000))
fft_data =  np.zeros((tf, 6000))
labels   = []
recordings = []
short_records = []
c = 0
for subject in subjects:
    subject_path = os.path.join(path, subject)
    if os.path.isdir(subject_path):
        subject_files = sorted(os.listdir(subject_path))
        for file in subject_files:
            if file.startswith('m') and file.endswith('.mat'):
                mat_file_path = os.path.join(subject_path, file)
                mat_data = scipy.io.loadmat(mat_file_path, simplify_cells=True)
                print(f"Data from {file}:")
                print(mat_data['OUTPUT']['ECGanalysis']['y'].keys())
                y = mat_data['OUTPUT']['ECGanalysis']['y']['y_t'].astype(float).reshape(1,-1)
                print(f"y shape: {y.shape}")
                if y.shape[1] < 12000:
                    print(f"Warning: y has less than 12000 samples. Found {y.shape[1]} samples.")
                    short_records.append(file)
                    continue
                elif y.shape[1] == 12000:
                    recordings.append(file)
                    labels.append(subject)

                elif y.shape[1] > 12000:
                    greater += 1
                    continue
                signals[c,:] = y
                y_f = y.ravel()
                print(f"y_f shape: {y_f.shape}")
                freqs, amplitude, phase = compute_fft(y_f, fs=200)
                amplitude = amplitude[:6000]
                print(f"Amplitude shape: {amplitude.shape}")
                fft_data[c,:] = amplitude
                c += 1


print(f"Total signals processed: {c}")
print(f"Total short records: {len(short_records)}")
print(f"Total valid records: {len(recordings)}")
print(f"Total greater records: {greater}")

extracted_signals = signals[:c,:]
extracted_fft_data = fft_data[:c,:]

signals_df = pd.DataFrame(extracted_signals, columns = [f"Sample_{i}" for i in range(1, 12001)])
fft_df = pd.DataFrame(extracted_fft_data, columns = freqs[:6000])

signals_df['Subject'] = labels
fft_df['Subject'] = labels

signals_df['Recording'] = recordings
fft_df['Recording'] = recordings

not_consider_df = pd.DataFrame(short_records, columns=['Short_Records'])

signals_df.to_csv('extracted_signals.csv', index=False)
fft_df.to_csv('extracted_fft_data.csv', index=False)    
not_consider_df.to_csv('short_records.csv', index=False)
