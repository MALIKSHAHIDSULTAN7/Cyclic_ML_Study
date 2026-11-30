import numpy as np
import pandas as pd
import os
import scipy



path= './red'
subjects = sorted(os.listdir(path))
print(subjects)
print(len(subjects))

files = []
subject_specific_files = {}
for subject in subjects:
    subject_path = os.path.join(path, subject)
    if os.path.isdir(subject_path):
        subject_files = sorted(os.listdir(subject_path))
        file_count = 0
        for file in subject_files:
            if file.startswith('m') and file.endswith('.mat'):
                files.append(os.path.join(subject_path, file))
                file_count += 1
        subject_specific_files[subject] = file_count

print(files)
print(len(files))
print(subject_specific_files)
tf = 0
for k,v in subject_specific_files.items():
    tf = tf +v
    print(f"Subject: {k}, Number of files: {v}")
print(f"Total number of files: {tf}")



RYXA_X_data = np.zeros((tf, 256))
RYXA_Tau_data = np.zeros((tf, 256))
RYXA_Y_data = []
RYXA_files = []
count = 0



not_consider = ['m001_48_wksp_RD.mat', 'm007_48_wksp_RD.mat']
print(f"Records not to consider: {not_consider}")
print(f"Total records not to consider: {len(not_consider)}")


for subject in subjects:
    subject_path = os.path.join(path, subject)
    if os.path.isdir(subject_path):
        subject_files = sorted(os.listdir(subject_path))
        for file in subject_files:

            if file.startswith('m') and file.endswith('.mat') and file not in not_consider:
                mat_file_path = os.path.join(subject_path, file)
                mat_data = scipy.io.loadmat(mat_file_path, simplify_cells=True)
                print(f"Data from {file}:")
                print(mat_data['OUTPUT_RD'].keys())
                RYXA_files.append(file)
                ryxa = mat_data['OUTPUT_RD']['Ryxa'].astype(complex).reshape(1,-1)
                print(f"Ryxa shape: {ryxa.shape}")
                ryxa_mag = np.abs(ryxa)
                RYXA_X_data[count,:] = ryxa_mag
                ryxa_tau = mat_data['OUTPUT_RD']['Tau1'].astype(int).reshape(1,-1)
                print(f"Tau1 shape: {ryxa_tau.shape}")
                RYXA_Tau_data[count,:] = ryxa_tau
                RYXA_Y_data.append(subject)
                count += 1

print(f"Total records processed: {count}")
RYXA_X_data = RYXA_X_data[:count,:]
RYXA_Tau_data = RYXA_Tau_data[:count,:] 

print(f"RYXA_X_data shape: {RYXA_X_data.shape}")
print(f"RYXA_Tau_data shape: {RYXA_Tau_data.shape}")
print(f"RYXA_Y_data length: {len(RYXA_Y_data)}")
print(f"RYXA_files length: {len(RYXA_files)}")
print(RYXA_files)

assert np.allclose(RYXA_Tau_data, RYXA_Tau_data[0]), "Tau differs between files!"
tau = RYXA_Tau_data[0]
print(f"Tau values: {tau}")
assert len(np.unique(tau)) == len(tau), "Tau values are not unique!"


df = pd.DataFrame(RYXA_X_data, columns=tau)
df.insert(0, "subject", RYXA_Y_data)
df.insert(1, "file", RYXA_files)

print(df.shape)  
print(df.head()) 

df.to_csv('CYC.csv', index=False)

rng = np.random.default_rng(42)  # change or remove the seed for a different sample

# Only subjects with at least 2 recordings
eligible = [s for s, n in subject_specific_files.items() if n >= 2]
n_subj = min(20, len(eligible))
chosen_subjects = rng.choice(eligible, size=n_subj, replace=False)

value_cols = df.columns[2:]                 # the 256 Tau columns
df_tau = np.asarray(value_cols, dtype=float)

results = []
for subject in chosen_subjects:
    subj_files = df.loc[df["subject"] == subject, "file"].tolist()
    for file in rng.choice(subj_files, size=2, replace=False):
        # Reload straight from disk
        rd = scipy.io.loadmat(os.path.join(path, subject, file), simplify_cells=True)["OUTPUT_RD"]
        ryxa_raw = np.abs(np.ravel(rd["Ryxa"]).astype(complex))
        tau_raw = np.ravel(rd["Tau1"]).astype(float)

        # The matching DataFrame row (by subject + file, since file names may repeat)
        row = df[(df["subject"] == subject) & (df["file"] == file)]
        assert len(row) == 1, f"Expected 1 row for {subject}/{file}, found {len(row)}"
        df_ryxa = row[value_cols].to_numpy(dtype=float).ravel()

        results.append({
            "subject": subject,
            "file": file,
            "ryxa_match": np.allclose(ryxa_raw, df_ryxa),
            "ryxa_max_abs_diff": np.max(np.abs(ryxa_raw - df_ryxa)),
            "tau_match_raw": np.allclose(tau_raw, df_tau),           # original Tau1 values
            "tau_match_int": np.array_equal(tau_raw.astype(int), df_tau),  # after astype(int)
        })

check = pd.DataFrame(results)
print(check.to_string(index=False))
print("\nAll Ryxa match:      ", check["ryxa_match"].all())
print("All Tau match (raw): ", check["tau_match_raw"].all())
print("All Tau match (int): ", check["tau_match_int"].all())
