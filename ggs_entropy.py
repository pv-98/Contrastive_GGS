import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from antropy import sample_entropy
from numpy.linalg import slogdet

# ----------------------------
# Multivariate GGS Functions
# ----------------------------
def segment_score(X):
    """Compute log-likelihood score for a segment (multivariate Gaussian assumption)."""
    n = X.shape[0]
    if n <= 1:
        return 0
    cov = np.cov(X, rowvar=False)
    cov += np.eye(cov.shape[0]) * 1e-6  # numerical stability
    _, logdet = slogdet(cov)
    return -0.5 * n * logdet

def best_split_gain(X, i, j, penalty=0.0):
    """Find the best split point (k) between i and j that maximizes gain."""
    best_gain = -np.inf
    best_k = None
    ll_before = segment_score(X[i:j, :])
    for k in range(i + 1, j):
        ll_left = segment_score(X[i:k, :])
        ll_right = segment_score(X[k:j, :])
        gain = (ll_left + ll_right - ll_before) - penalty
        if gain > best_gain:
            best_gain, best_k = gain, k
    return best_k, best_gain

def greedy_multivariate_ggs(X, max_segments=8, penalty=1e-2, tol=1e-3):
    """Greedy Gaussian segmentation for multivariate data."""
    n = X.shape[0]
    segments = [(0, n)]
    while len(segments) < max_segments:
        best_gain = -np.inf
        best_idx, best_k = None, None
        for idx, (i, j) in enumerate(segments):
            k, gain = best_split_gain(X, i, j, penalty)
            if gain > best_gain:
                best_gain, best_k, best_idx = gain, k, idx
        if best_gain <= tol or best_k is None:
            break
        i, j = segments.pop(best_idx)
        segments.insert(best_idx, (i, best_k))
        segments.insert(best_idx + 1, (best_k, j))
    return sorted(segments, key=lambda x: x[0])

# ----------------------------
# Load ECG Data
# ----------------------------
df = pd.read_csv("Hexoskin_42/user_2/ecg_trip4_with_continuoustime.csv")
time = df["continuous_time"].values
signal = df["ECG_1"].values.astype(float)

# ----------------------------
# Sliding Sample Entropy
# ----------------------------
fs = 256  # Sampling frequency (Hz)
window_sec = 10
step_sec = 5
win = int(window_sec * fs)
step = int(step_sec * fs)

entropies = []
means = []
times = []

print("Computing sample entropy over sliding windows...")
for start in range(0, len(signal) - win, step):
    window = signal[start:start + win]
    # Mean of signal (for amplitude trend)
    means.append(np.mean(window))
    # Sample Entropy computation (m=2, r=0.2*std recommended for physiological data)
    se = sample_entropy(window, order=2)
    entropies.append(se)
    times.append(time[start + win // 2])
    print(f"Processed window starting at {time[start]:.2f}s → SampEn = {se:.4f}")

entropies = np.array(entropies)
means = np.array(means)

# Handle potential NaNs in entropy (due to flat windows)
entropies = np.nan_to_num(entropies, nan=np.nanmean(entropies))

# Combine features: mean + entropy
features = np.column_stack([means, entropies])
features = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-12)

# ----------------------------
# Apply Multivariate GGS
# ----------------------------
segments = greedy_multivariate_ggs(features,
                                   max_segments=6,
                                   penalty=1e-2,
                                   tol=1e-3)

# ----------------------------
# Plot Results
# ----------------------------
plt.figure(figsize=(12, 4))
plt.plot(time, signal, label="ECG signal", alpha=0.6)
for (a, b) in segments:
    plt.axvline(times[a], color='k', linestyle='--', alpha=0.6)
plt.title("ECG Segmentation (GGS + Sample Entropy)")
plt.xlabel("Time (s)")
plt.ylabel("ECG Amplitude")
plt.legend()
plt.show()

# Optional: visualize entropy
plt.figure(figsize=(12, 3))
plt.plot(times, entropies, color='orange', label="Sample Entropy")
for (a, b) in segments:
    plt.axvline(times[a], color='k', linestyle='--', alpha=0.6)
plt.title("Sample Entropy Evolution with GGS Segments")
plt.xlabel("Time (s)")
plt.ylabel("Sample Entropy")
plt.legend()
plt.show()
