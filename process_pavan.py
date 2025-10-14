
import os
import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import Model, load_model, Sequential
from sklearn.preprocessing import StandardScaler
from scipy.signal import butter, filtfilt, find_peaks

# -------------------
# Configuration
# -------------------
data_dir = "Hexoskin_all_42"
save_dir = "refined_features"
fs_map = {"abd": 128, "acc": 64, "ecg": 256, "tho": 128}

# models/scalers you already trained earlier
prod_dir = "prod"

os.makedirs(save_dir, exist_ok=True)

# -------------------
# Frequency bands (Hz)
# -------------------
band_map = {
    "abd": (0.1, 1.0),     # respiration abdomen
    "tho": (0.1, 1.0),     # respiration thoracic
    "ecg": (0.05, 40.0),   # ECG
    "acc": (0.1, 20.0)     # accelerometer
}

# -------------------
# Load signal
# -------------------
def load_signal(file_path, modality):
    df = pd.read_csv(file_path)

    col_map = {
        "abd": "rsp_abd",
        "tho": "rsp_tho",
        "ecg": "ECG_1"
    }

    if modality == "acc":
        if all(c in df.columns for c in ["acc_x", "acc_y", "acc_z"]):
            sig = np.sqrt(df["acc_x"]**2 + df["acc_y"]**2 + df["acc_z"]**2)
        else:
            return None
    elif modality in col_map and col_map[modality] in df.columns:
        sig = df[col_map[modality]]
    else:
        return None

    sig = pd.to_numeric(sig, errors="coerce")
    sig = sig[~np.isnan(sig)]
    return sig.values

# -------------------
# Helper functions
# -------------------
def load_model_and_scaler(modality):
    model_path = f"{modality}_model_new.h5"
    scaler_path = f"{modality}_scaler_new.pkl"

    model = load_model(model_path)
    scaler = joblib.load(scaler_path)

    if isinstance(model, Sequential):
        # Drop the last layer for feature extraction
        feat_model = Sequential(model.layers[:-1])
        input_dim = model.input_shape[1]
        feat_model.build((None, input_dim))
    else:
        feat_model = Model(inputs=model.input, outputs=model.layers[-2].output)
        input_dim = model.input_shape[1]

    print(f"[INFO] {modality} model input_dim = {input_dim}")
    return feat_model, scaler


def extract_features(sig, fs, modality):
    sig = np.asarray(sig).flatten()
    if len(sig) < fs:
        return None

    # bandpass filter based on modality
    low, high = band_map[modality]
    nyq = 0.5 * fs
    b, a = butter(4, [low / nyq, high / nyq], btype="band")

    sig = sig.astype(float)
    sig = sig[~np.isnan(sig)]
    f_sig = filtfilt(b, a, sig)

    features = {
        "mean": np.mean(f_sig),
        "std": np.std(f_sig),
        "min": np.min(f_sig),
        "max": np.max(f_sig),
        "median": np.median(f_sig),
        "rms": np.sqrt(np.mean(f_sig**2)),
        "var": np.var(f_sig),
        "skew": pd.Series(f_sig).skew(),
        "kurt": pd.Series(f_sig).kurt()
    }

    # Peak detection (applies to ECG/respiration, but harmless for acc too)
    peaks, _ = find_peaks(f_sig, distance=fs//2)
    if len(peaks) > 1:
        rr = np.diff(peaks) / fs
        features.update({
            "peak_count": len(peaks),
            "mean_rr": np.mean(rr),
            "std_rr": np.std(rr),
            "hr_est": 60.0 / np.mean(rr) if np.mean(rr) > 0 else 0
        })
    else:
        features.update({
            "peak_count": len(peaks),
            "mean_rr": 0,
            "std_rr": 0,
            "hr_est": 0
        })
    return features

# -------------------
# Main loop
# -------------------
all_refined = {m: [] for m in fs_map.keys()}
all_labels = []

for user in os.listdir(data_dir):
    user_path = os.path.join(data_dir, user)
    if not os.path.isdir(user_path):
        continue

    for trip in os.listdir(user_path):
        trip_path = os.path.join(user_path, trip)
        if not os.path.isdir(trip_path):
            continue

        # class label: Trip_1 -> 0, Trip_2 -> 1, ...
        trip_num = None
        if "Trip_" in trip:
            try:
                trip_num = int(trip.split("_")[1]) - 1
            except:
                continue
        if trip_num is None:
            continue

        for modality, fs in fs_map.items():
            files = [f for f in os.listdir(trip_path) if f.startswith(modality)]
            if not files:
                continue
            file_path = os.path.join(trip_path, files[0])

            # load signal properly
            raw_sig = load_signal(file_path, modality)
            if raw_sig is None:
                continue

            # feature extraction
            feat_dict = extract_features(raw_sig, fs, modality)
            if feat_dict is None:
                continue
            feat_vec = np.array(list(feat_dict.values())).reshape(1, -1)

            # load model + scaler
            feat_model, scaler = load_model_and_scaler(modality)

            # scale and refine
            feat_scaled = scaler.transform(feat_vec)
            refined = feat_model.predict(feat_scaled)

            all_refined[modality].append(refined.flatten())
        all_labels.append(trip_num)

# -------------------
# Save outputs
# -------------------
for modality in fs_map.keys():
    np.save(os.path.join(save_dir, f"refined_features_{modality}_new.npy"),
            np.array(all_refined[modality]))
np.save(os.path.join(save_dir, "class_labels.npy"), np.array(all_labels))

print("✅ Saved refined features and labels!")
