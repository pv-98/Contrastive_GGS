import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ------------------------
# Greedy Gaussian Segmentation functions
# ------------------------
def cumsums(x):
    s = np.concatenate(([0.0], np.cumsum(x)))
    ss = np.concatenate(([0.0], np.cumsum(x * x)))
    return s, ss

def segment_stats(s, ss, i, j):
    n = j - i
    if n == 0:
        return 0.0, 0.0
    sum_ = s[j] - s[i]
    sumsq = ss[j] - ss[i]
    mean = sum_ / n
    var = (sumsq / n) - mean * mean
    var = max(var, 1e-12)
    return mean, var

def gaussian_loglik(n, var):
    return -0.5 * n * np.log(var)

def best_split_gain(s, ss, i, j, penalty=0.0):
    best_gain = -np.inf
    best_k = None
    n_total = j - i
    if n_total < 2:
        return best_k, best_gain
    for k in range(i + 1, j):
        nL, nR = k - i, j - k
        _, var_total = segment_stats(s, ss, i, j)
        _, varL = segment_stats(s, ss, i, k)
        _, varR = segment_stats(s, ss, k, j)
        ll_before = gaussian_loglik(n_total, var_total)
        ll_after = gaussian_loglik(nL, varL) + gaussian_loglik(nR, varR)
        gain = (ll_after - ll_before) - penalty
        if gain > best_gain:
            best_gain, best_k = gain, k
    return best_k, best_gain

def greedy_gaussian_segmentation(x, max_segments=6, penalty=1e-2, tol=1e-3):
    n = len(x)
    s, ss = cumsums(x)
    segments = [(0, n)]
    params = {}
    mean0, var0 = segment_stats(s, ss, 0, n)
    params[(0, n)] = (mean0, var0)
    while len(segments) < max_segments:
        best_gain = -np.inf
        best_segment_idx, best_k = None, None
        for idx, (i, j) in enumerate(segments):
            k, gain = best_split_gain(s, ss, i, j, penalty=penalty)
            if k is not None and gain > best_gain:
                best_gain, best_k, best_segment_idx = gain, k, idx
        if best_k is None or best_gain <= tol:
            break
        i, j = segments.pop(best_segment_idx)
        left, right = (i, best_k), (best_k, j)
        segments.insert(best_segment_idx, right)
        segments.insert(best_segment_idx, left)
        params[left] = segment_stats(s, ss, left[0], left[1])
        params[right] = segment_stats(s, ss, right[0], right[1])
    segments.sort(key=lambda seg: seg[0])
    return segments, params

# ------------------------
# Load ECG data
# ------------------------
df = pd.read_csv("Hexoskin_42/user_2/ecg_trip4_with_continuoustime.csv")
time = df["continuous_time"].values
signal = df["ECG_1"].values.astype(float)

# Downsample for efficiency
downsample_factor = 20
signal_ds = signal[::downsample_factor]
time_ds = time[::downsample_factor]

# ------------------------
# Apply GGS
# ------------------------
segments, params = greedy_gaussian_segmentation(
    signal_ds,
    max_segments=12,
    penalty=1e-4,
    tol=1e-5
)

# ------------------------
# Plot results
# ------------------------
plt.figure(figsize=(12, 4))
plt.plot(time_ds, signal_ds, label="ECG signal", alpha=0.7)
for (a, b) in segments:
    plt.axvline(time_ds[a], color='k', linestyle='--', alpha=0.6)
    mean, var = params[(a, b)]
    plt.hlines(mean, time_ds[a], time_ds[b - 1], color='red', linewidth=2)
plt.axvline(time_ds[-1], color='k', linestyle='--', alpha=0.6)
plt.title("Greedy Gaussian Segmentation on ECG signal")
plt.xlabel("Time (s)")
plt.ylabel("ECG amplitude")
plt.legend()
plt.show()
