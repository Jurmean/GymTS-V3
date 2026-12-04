#!/bin/bash
set -euo pipefail
python3 - << 'PYEOF'
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import stft, butter, filtfilt, hilbert

df = pd.read_parquet("/data/vibration.parquet")
fs = 100.0
sensors = [f"vib_{i}" for i in range(6)]

best_sensor = None
best_score = -1.0
best_stft = None
for s in sensors:
    x = df[s].to_numpy(dtype=float)
    f, tt, Zxx = stft(x, fs=fs, nperseg=256, noverlap=128)
    P = np.abs(Zxx) ** 2
    band = (f >= 18.0) & (f <= 42.0)
    # Peak narrowband spectral power in [18, 42] Hz (robust against broadband noise dilution)
    band_peak = P[band].max(axis=0)
    med = np.median(band_peak)
    mad = np.median(np.abs(band_peak - med)) * 1.4826
    z = (band_peak - med) / max(mad, 1e-9)
    score = float(np.sort(z)[-10:].mean())
    if score > best_score:
        best_score = score
        best_sensor = s
        best_stft = (f, tt, P, z)

f, tt, P, z = best_stft
hits = np.where(z > 5.0)[0]
if len(hits) < 2:
    hits = np.where(z > np.percentile(z, 85))[0]
t0 = float(tt[hits[0]])
t1 = float(tt[hits[-1]])

x_fault = df[best_sensor].to_numpy(dtype=float)
t_arr = df["t_sec"].to_numpy(dtype=float)
seg = x_fault[(t_arr >= t0) & (t_arr <= t1)]
freqs = np.fft.rfftfreq(len(seg), d=1.0 / fs)
spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
hf_mask = (freqs >= 18.0) & (freqs <= 42.0)
carrier_hz = float(freqs[hf_mask][np.argmax(spec[hf_mask])])

lo = max(15.0, carrier_hz - 9.0)
hi = min(48.0, carrier_hz + 9.0)
b, a = butter(4, [lo / (fs / 2), hi / (fs / 2)], btype="band")
bp = filtfilt(b, a, seg)
env = np.abs(hilbert(bp))
env = env - np.mean(env)
efreqs = np.fft.rfftfreq(len(env), d=1.0 / fs)
espec = np.abs(np.fft.rfft(env * np.hanning(len(env)))) ** 2
m_mask = (efreqs >= 1.2) & (efreqs <= 9.0)
mod_hz = float(efreqs[m_mask][np.argmax(espec[m_mask])])

out = {
    "answers": {
        "faulty_sensor": best_sensor,
        "fault_interval_sec": [round(t0, 2), round(t1, 2)],
        "carrier_freq_hz": round(carrier_hz, 2),
        "modulation_freq_hz": round(mod_hz, 2),
    },
    "notes": f"STFT detected {best_sensor} in [{t0:.1f},{t1:.1f}]s, fc={carrier_hz:.2f}Hz, fm={mod_hz:.2f}Hz",
}
Path("/workspace/answer.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
PYEOF
