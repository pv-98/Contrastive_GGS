

import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers
import joblib

# ------------------------
# Frequency bands (Hz) per modality
# ------------------------
band_map = {
    "abd": (0.1, 1.0),     # respiration abdomen
    "tho": (0.1, 1.0),     # respiration thoracic
    "ecg": (0.05, 40.0),   # ECG
    "acc": (0.1, 20.0)     # accelerometer
}

# ------------------------
# Signal filtering
# ------------------------
def bandpass_filter(sig, fs, modality, order=4):
    """Bandpass filter with modality-specific cutoff frequencies."""
    if modality not in band_map:
        raise ValueError(f"Unknown modality {modality}")
    f_low, f_high = band_map[modality]
    nyq = 0.5 * fs
    low = f_low / nyq
    high = f_high / nyq
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, sig)

# ------------------------
# Feature extraction (generic)
# ------------------------
def extract_features(sig, fs, modality):
    sig = np.asarray(sig).flatten()
    if len(sig) < fs:  # not enough data
        return {}

    # Filter
    f_sig = bandpass_filter(sig, fs, modality)

    # Basic statistics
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

    # Peak features
    peaks, _ = find_peaks(f_sig, distance=fs//2)  # crude peak detection
    if len(peaks) > 1:
        rr_intervals = np.diff(peaks) / fs
        features.update({
            "peak_count": len(peaks),
            "mean_rr": np.mean(rr_intervals),
            "std_rr": np.std(rr_intervals),
            "hr_est": 60.0 / np.mean(rr_intervals) if np.mean(rr_intervals) > 0 else 0
        })
    else:
        features.update({
            "peak_count": len(peaks),
            "mean_rr": 0,
            "std_rr": 0,
            "hr_est": 0
        })

    return features

# ------------------------
# Load correct signal per modality
# ------------------------
def load_signal(file_path, modality):
    df = pd.read_csv(file_path)

    col_map = {
        "abd": "rsp_abd",
        "tho": "rsp_tho",
        "ecg": "ECG_1"
    }

    if modality == "acc":
        # use magnitude of x,y,z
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

# ------------------------
# Model training
# ------------------------
def train_model_for_modality(
    modality, fs, data_dir, save_dir="prod",
    hidden_layers=[64, 64, 32, 16], epochs=50, batch_size=32
):
    X, y = [], []
    skipped = 0

    # Walk through dataset
    for user in os.listdir(data_dir):
        user_path = os.path.join(data_dir, user)
        if not os.path.isdir(user_path):
            continue

        for trip in os.listdir(user_path):
            trip_path = os.path.join(user_path, trip)
            if not os.path.isdir(trip_path):
                continue

            parts = trip.split("_")
            # try to extract numeric class safely
            class_label = None
            for p in parts:
                if p.isdigit():
                    class_label = int(p) - 1
                    break
            if class_label is None:
                skipped += 1
                continue

            for file in os.listdir(trip_path):
                if not file.startswith(modality):
                    continue
                file_path = os.path.join(trip_path, file)

                raw_sig = load_signal(file_path, modality)
                if raw_sig is None or len(raw_sig) < fs:
                    continue

                features = extract_features(raw_sig, fs, modality)
                if len(features) == 0:
                    continue
                X.append(list(features.values()))
                y.append(class_label)

    if len(X) == 0:
        print(f"⚠️ No valid data for {modality}, skipping...")
        return

    X = np.array(X)
    y = np.array(y)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Save scaler
    os.makedirs(save_dir, exist_ok=True)
    #joblib.dump(scaler, os.path.join(save_dir, f"{modality}_scaler.pkl"))

    # Build model dynamically from hidden_layers
    model = keras.Sequential()
    model.add(layers.Input(shape=(X_scaled.shape[1],)))
    for i, units in enumerate(hidden_layers):
        model.add(layers.Dense(units, activation="relu", name=f"{modality}_dense_{i+1}"))
    model.add(layers.Dense(len(np.unique(y)), activation="softmax"))

    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])

    # Split train/val
    X_train, X_val, y_train, y_val = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # Save train/val splits for reproducibility
    # np.savez(os.path.join(save_dir, f"{modality}_splits.npz"),
    #          X_train=X_train, X_val=X_val, y_train=y_train, y_val=y_val)

    model.fit(X_train, y_train,
              validation_data=(X_val, y_val),
              epochs=epochs,
              batch_size=batch_size,
              verbose=1)

    # Save model
    #model.save(os.path.join(save_dir, f"{modality}_model_new.h5"))

    print(f"✅ Saved model and scaler for {modality} | Skipped {skipped} invalid trips")

# ------------------------
# Train for all modalities
# ------------------------
fs_map = {"abd": 128, "acc": 64, "ecg": 256, "tho": 128}
data_dir = "Hexoskin_all_42"

for modality, fs in fs_map.items():
    train_model_for_modality(modality, fs, data_dir)


