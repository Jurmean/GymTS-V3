# Rotating-Machinery Non-Stationary Spectral Fault Diagnosis QA

You are given `180` seconds of `100 Hz` vibration telemetry across 6 sensors (`vib_0`..`vib_5`) in `/data/vibration.parquet` (`t_sec`, `vib_0`..`vib_5`).
All 6 sensors have identical global mean (`0.0`) and variance (`1.0`), and share normal shaft harmonics at `7 Hz` and `14 Hz`.
However, **one sensor** develops a **transient amplitude-modulated (AM) high-frequency fault** during a contiguous time window (carrier frequency in `[18, 42] Hz`, modulated by a lower fault frequency `f_m` in `[1.5, 8.0] Hz`, creating sidebands at `f_c ± f_m`), while its local time-domain variance stays nearly unchanged!

Use Python time-frequency / spectral analysis (e.g. STFT spectrogram, bandpass Hilbert envelope spectrum, and optional diagnostic plots saved to `/workspace/plots/`) to answer the 4 questions and write `/workspace/answer.json`.

## Questions
1. **`faulty_sensor`** *(string)*: Which sensor (`vib_0`..`vib_5`) exhibits the transient high-frequency AM fault?
2. **`fault_interval_sec`** *(`[start_sec, end_sec]`)*: The `[start_sec, end_sec]` window in seconds during which the fault is active.
3. **`carrier_freq_hz`** *(float)*: The fault carrier frequency $f_c$ in Hz.
4. **`modulation_freq_hz`** *(float)*: The amplitude modulation (sideband spacing) frequency $f_m$ in Hz.

## Required Output Format (`/workspace/answer.json`)
```json
{
  "answers": {
    "faulty_sensor": "vib_0",
    "fault_interval_sec": [0.0, 1.0],
    "carrier_freq_hz": 20.0,
    "modulation_freq_hz": 3.0
  },
  "notes": "Brief spectral findings"
}
```
