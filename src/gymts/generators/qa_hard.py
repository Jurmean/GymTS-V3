"""Hard-tier zero-contamination synthetic GymTS-QA families (non-obvious, confounded, multi-table).

Designed so frontier LLMs cannot trivially saturate them with 1-shot textbook code:
4. irregular_sync   - dual-table irregular timestamps, hidden clock offset, corrupted duplicates, impulse outliers
5. spectral_fault   - 100 Hz telemetry with matched time-domain stats hiding transient AM sideband fault (STFT/Hilbert)
6. confounded_panel - 4-table business panel with Simpson's Paradox confounder (requires DiD / panel regression)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gymts.generators.qa_synth import _sha256_file, _write_common_harbor_files


def build_irregular_sync_task(
    out_root: Path,
    seed: int = 20261204,
    split: str = "heldout_test",
    rl_train_allowed: bool = False,
    task_id: str = "qa_synth_irregular_sync",
) -> Path:
    task_dir = out_root / task_id
    data_dir = task_dir / "environment" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    duration_sec = 7200.0
    n_a = 1800
    n_b = 1750
    t_a = np.sort(rng.uniform(0.0, duration_sec, size=n_a))
    t_b_true = np.sort(rng.uniform(0.0, duration_sec, size=n_b))

    gap_start = float(rng.integers(2400, 4200))
    gap_len = float(rng.integers(190, 290))
    t_b_true = t_b_true[(t_b_true < gap_start) | (t_b_true > gap_start + gap_len)]
    n_b = len(t_b_true)

    freqs = rng.uniform(0.002, 0.035, size=18)
    phases = rng.uniform(0, 2 * np.pi, size=18)
    amps = rng.uniform(0.4, 1.4, size=18)

    def signal_fn(ts: np.ndarray) -> np.ndarray:
        out = np.zeros_like(ts, dtype=float)
        for f, ph, a in zip(freqs, phases, amps):
            out += a * np.sin(2.0 * np.pi * f * ts + ph)
        return out

    true_gain = round(float(rng.uniform(1.35, 2.45)), 3)
    true_bias = float(rng.uniform(-4.0, 4.0))
    clock_offset_sec = int(rng.choice([-1, 1]) * rng.integers(38, 145))

    val_a = signal_fn(t_a) + rng.normal(0.0, 0.25, size=n_a)
    val_b = true_gain * signal_fn(t_b_true) + true_bias + rng.normal(0.0, 0.35, size=n_b)

    # Severe impulse spike outliers in val_b (breaks naive OLS & Pearson correlation)
    n_out = int(0.035 * n_b)
    out_idx = rng.choice(n_b, size=n_out, replace=False)
    val_b[out_idx] += rng.choice([-1.0, 1.0], size=n_out) * rng.uniform(45.0, 95.0, size=n_out)

    # Corrupted duplicate packets placed BEFORE valid rows so naive drop_duplicates(keep='first') fails
    n_corrupt_dups = int(rng.integers(28, 65))
    dup_src_idx = rng.choice(n_a, size=n_corrupt_dups, replace=False)
    t0_epoch = pd.Timestamp("2026-06-01 00:00:00")

    df_a_good = pd.DataFrame(
        {
            "recorded_ts": t0_epoch + pd.to_timedelta(t_a, unit="s"),
            "t_sec": t_a,
            "value": val_a,
            "quality_flag": "OK",
        }
    )
    df_a_bad = pd.DataFrame(
        {
            "recorded_ts": t0_epoch + pd.to_timedelta(t_a[dup_src_idx], unit="s"),
            "t_sec": t_a[dup_src_idx],
            "value": rng.uniform(500.0, 999.0, size=n_corrupt_dups),
            "quality_flag": "CORRUPT",
        }
    )
    df_a = pd.concat([df_a_bad, df_a_good], ignore_index=True)
    df_a = df_a.sort_values("recorded_ts", kind="mergesort").reset_index(drop=True)

    t_b_rec = t_b_true + clock_offset_sec
    df_b = pd.DataFrame(
        {
            "recorded_ts": t0_epoch + pd.to_timedelta(t_b_rec, unit="s"),
            "t_sec": t_b_rec,
            "value": val_b,
        }
    )

    true_longest_gap = float(np.max(np.diff(np.sort(t_b_rec))))

    p_a = data_dir / "sensor_a.parquet"
    p_b = data_dir / "sensor_b.parquet"
    df_a.to_parquet(p_a, index=False)
    df_b.to_parquet(p_b, index=False)

    metadata = {
        "schema_version": "1.0",
        "profile": "ts-qa",
        "difficulty": "hard",
        "files": ["sensor_a.parquet", "sensor_b.parquet"],
        "notes": "Two asynchronously sampled telemetry streams measuring the same underlying process.",
    }
    (data_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    qa_spec = {
        "task_id": task_id,
        "questions": {
            "clock_offset_sec": {
                "type": "numeric_tolerance",
                "answer": clock_offset_sec,
                "atol": 3.0,
                "decay_scale": 12.0,
                "weight": 0.35,
            },
            "true_gain_ratio": {
                "type": "numeric_tolerance",
                "answer": true_gain,
                "atol": 0.08,
                "decay_scale": 0.30,
                "weight": 0.30,
            },
            "corrupted_duplicate_count": {
                "type": "numeric_tolerance",
                "answer": n_corrupt_dups,
                "atol": 0.5,
                "decay_scale": 5.0,
                "weight": 0.15,
            },
            "longest_sensor_b_gap_sec": {
                "type": "numeric_tolerance",
                "answer": round(true_longest_gap, 2),
                "atol": 2.0,
                "decay_scale": 15.0,
                "weight": 0.20,
            },
        },
    }

    instruction = """# Irregular Multi-Sensor Clock Synchronization & Robust Calibration QA

Two industrial sensors (`/data/sensor_a.parquet` and `/data/sensor_b.parquet`) observe the same underlying physical process over ~2 hours on **irregular, jittered timestamps**:
- `sensor_a` uses the reference clock (`t_sec`), but its telemetry stream contains duplicate corrupted packets alongside valid packets.
- `sensor_b` has an unknown constant clock offset (`t_sec_b = t_true + clock_offset_sec`, where `clock_offset_sec` is in `[-180, +180]` seconds), a telemetry outage gap, an unknown linear calibration gain (`sensor_b ≈ gain * sensor_a + bias`), and severe impulse spike outliers.

Use Python analysis inside the sandbox to clean, align, and robustly analyze both streams, then write `/workspace/answer.json`.

## Questions
1. **`clock_offset_sec`** *(number)*: The clock offset `t_sec_b - t_true` in seconds (positive means `sensor_b` timestamps are ahead of `sensor_a` reference clock).
2. **`true_gain_ratio`** *(float)*: The robust linear gain slope relating `sensor_b` to aligned clean `sensor_a` values (after correcting clock offset and rejecting outliers).
3. **`corrupted_duplicate_count`** *(integer)*: Number of corrupted duplicate packets in `sensor_a`.
4. **`longest_sensor_b_gap_sec`** *(float)*: Duration in seconds of the longest consecutive time gap between successive observations in `sensor_b`.

## Required Output Format (`/workspace/answer.json`)
```json
{
  "answers": {
    "clock_offset_sec": 0.0,
    "true_gain_ratio": 1.0,
    "corrupted_duplicate_count": 0,
    "longest_sensor_b_gap_sec": 0.0
  },
  "notes": "Brief methodology summary"
}
```
"""

    solve_sh = r"""#!/bin/bash
set -euo pipefail
python3 - << 'PYEOF'
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import HuberRegressor

df_a = pd.read_parquet("/data/sensor_a.parquet")
df_b = pd.read_parquet("/data/sensor_b.parquet")

corrupt_mask = df_a["quality_flag"] != "OK"
corrupt_count = int(corrupt_mask.sum())
a_clean = df_a[~corrupt_mask].sort_values("t_sec").drop_duplicates("t_sec")
b_sorted = df_b.sort_values("t_sec")
longest_gap = float(np.max(np.diff(b_sorted["t_sec"].to_numpy(dtype=float))))

ta = a_clean["t_sec"].to_numpy(dtype=float)
va = a_clean["value"].to_numpy(dtype=float)
tb = b_sorted["t_sec"].to_numpy(dtype=float)
vb = b_sorted["value"].to_numpy(dtype=float)

med_b = np.median(vb)
mad_b = np.median(np.abs(vb - med_b)) * 1.4826
inlier_b = np.abs(vb - med_b) < 6.0 * max(mad_b, 1e-6)
tb_in, vb_in = tb[inlier_b], vb[inlier_b]

best_off, best_rho = 0.0, -2.0
for off in np.arange(-180.0, 181.0, 2.0):
    t_aligned = tb_in - off
    m = (t_aligned >= ta[0]) & (t_aligned <= ta[-1])
    if m.sum() < 100:
        continue
    a_interp = np.interp(t_aligned[m], ta, va)
    rho = float(spearmanr(a_interp, vb_in[m]).statistic)
    if rho > best_rho:
        best_rho = rho
        best_off = float(off)

for off in np.arange(best_off - 3.0, best_off + 3.05, 0.25):
    t_aligned = tb_in - off
    m = (t_aligned >= ta[0]) & (t_aligned <= ta[-1])
    a_interp = np.interp(t_aligned[m], ta, va)
    rho = float(spearmanr(a_interp, vb_in[m]).statistic)
    if rho > best_rho:
        best_rho = rho
        best_off = float(off)

t_aligned = tb_in - best_off
m = (t_aligned >= ta[0]) & (t_aligned <= ta[-1])
a_interp = np.interp(t_aligned[m], ta, va)
reg = HuberRegressor().fit(a_interp.reshape(-1, 1), vb_in[m])
gain = float(reg.coef_[0])

out = {
    "answers": {
        "clock_offset_sec": round(best_off, 2),
        "true_gain_ratio": round(gain, 4),
        "corrupted_duplicate_count": corrupt_count,
        "longest_sensor_b_gap_sec": round(longest_gap, 2),
    },
    "notes": f"Aligned offset={best_off:.2f}s (Spearman={best_rho:.4f}), Huber gain={gain:.4f}",
}
Path("/workspace/answer.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
PYEOF
"""

    provenance = {
        "schema_version": "1.0",
        "source": "synth_irregular_sync_v1",
        "seed": seed,
        "rl_train_allowed": rl_train_allowed,
        "split": split,
        "license": "MIT",
        "files": {"sensor_a.parquet": _sha256_file(p_a), "sensor_b.parquet": _sha256_file(p_b)},
    }
    _write_common_harbor_files(
        task_dir=task_dir,
        task_id=task_id,
        description="Hard multi-sensor irregular timestamp alignment, clock offset estimation, and robust calibration QA.",
        difficulty="hard",
        tags=["gymts:v1.0", "profile:ts-qa", "tier:rl-fast", "difficulty:hard", "domain:sensor-sync"],
        instruction=instruction,
        qa_spec=qa_spec,
        provenance=provenance,
        solve_sh=solve_sh,
        agent_timeout_sec=600.0,
    )
    return task_dir


def build_spectral_fault_task(
    out_root: Path,
    seed: int = 20261205,
    split: str = "heldout_test",
    rl_train_allowed: bool = False,
    task_id: str = "qa_synth_spectral_fault",
) -> Path:
    task_dir = out_root / task_id
    data_dir = task_dir / "environment" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    fs = 100.0
    duration = 180.0
    n = int(fs * duration)
    t = np.arange(n, dtype=float) / fs

    sensors = [f"vib_{i}" for i in range(6)]
    faulty_sensor = str(rng.choice(sensors))
    carrier_hz = float(rng.choice([21.0, 26.0, 31.0, 34.0]))
    mod_hz = float(rng.choice([2.5, 3.5, 4.5, 5.5]))
    t_start = float(rng.integers(55, 115))
    t_end = t_start + float(rng.integers(24, 38))

    cols: dict[str, np.ndarray] = {}
    for s in sensors:
        base = (
            1.4 * np.sin(2 * np.pi * 7.0 * t + rng.uniform(0, 6.28))
            + 0.9 * np.sin(2 * np.pi * 14.0 * t + rng.uniform(0, 6.28))
            + rng.normal(0.0, 1.3, size=n)
        )
        if s == faulty_sensor:
            mask = (t >= t_start) & (t < t_end)
            fault_sig = (
                1.05
                * (1.0 + 0.95 * np.cos(2 * np.pi * mod_hz * t[mask]))
                * np.sin(2 * np.pi * carrier_hz * t[mask])
            )
            sig_var = float(np.var(fault_sig))
            noise_scale = np.sqrt(max(1.3**2 - sig_var, 0.25)) / 1.3
            base[mask] = (
                1.4 * np.sin(2 * np.pi * 7.0 * t[mask])
                + 0.9 * np.sin(2 * np.pi * 14.0 * t[mask])
                + rng.normal(0.0, 1.3 * noise_scale, size=int(mask.sum()))
                + fault_sig
            )
        base = (base - np.mean(base)) / np.std(base)
        cols[s] = base.astype(np.float32)

    df = pd.DataFrame({"t_sec": t.astype(np.float32), **cols})
    pq_path = data_dir / "vibration.parquet"
    df.to_parquet(pq_path, index=False)

    metadata = {
        "schema_version": "1.0",
        "profile": "ts-qa",
        "difficulty": "hard",
        "sampling_rate_hz": fs,
        "duration_sec": duration,
        "sensors": sensors,
    }
    (data_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    qa_spec = {
        "task_id": task_id,
        "questions": {
            "faulty_sensor": {"type": "exact", "answer": faulty_sensor, "weight": 0.30},
            "fault_interval_sec": {"type": "interval_iou", "answer": [t_start, t_end], "weight": 0.30},
            "carrier_freq_hz": {
                "type": "numeric_tolerance",
                "answer": carrier_hz,
                "atol": 1.0,
                "decay_scale": 3.0,
                "weight": 0.20,
            },
            "modulation_freq_hz": {
                "type": "numeric_tolerance",
                "answer": mod_hz,
                "atol": 0.5,
                "decay_scale": 1.5,
                "weight": 0.20,
            },
        },
    }

    instruction = """# Rotating-Machinery Non-Stationary Spectral Fault Diagnosis QA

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
"""

    solve_sh = r"""#!/bin/bash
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
"""

    provenance = {
        "schema_version": "1.0",
        "source": "synth_spectral_fault_v1",
        "seed": seed,
        "rl_train_allowed": rl_train_allowed,
        "split": split,
        "license": "MIT",
        "files": {"vibration.parquet": _sha256_file(pq_path)},
    }
    _write_common_harbor_files(
        task_dir=task_dir,
        task_id=task_id,
        description="Hard 100 Hz rotating-machinery transient AM sideband spectral fault QA.",
        difficulty="hard",
        tags=["gymts:v1.0", "profile:ts-qa", "tier:rl-fast", "difficulty:hard", "domain:industrial-spectral"],
        instruction=instruction,
        qa_spec=qa_spec,
        provenance=provenance,
        solve_sh=solve_sh,
        agent_timeout_sec=600.0,
    )
    return task_dir


def build_confounded_panel_task(
    out_root: Path,
    seed: int = 20261206,
    split: str = "heldout_test",
    rl_train_allowed: bool = False,
    task_id: str = "qa_synth_confounded_panel",
) -> Path:
    task_dir = out_root / task_id
    data_dir = task_dir / "environment" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    n_days = 365
    days = np.arange(n_days, dtype=int)
    dates = pd.date_range("2026-01-01", periods=n_days, freq="1D")
    regions = ["North", "South", "East", "West"]

    stores = []
    for r_idx, reg in enumerate(regions):
        for s_num in range(6):
            stores.append(
                {
                    "store_id": f"store_{r_idx * 6 + s_num:02d}",
                    "region": reg,
                    "base_sales": float(rng.uniform(420.0, 780.0)),
                }
            )
    meta_df = pd.DataFrame(stores)

    degraded_stores = sorted([stores[2]["store_id"], stores[14]["store_id"]])
    decoy_store = stores[7]["store_id"]
    deg_start = int(rng.integers(210, 265))
    true_drop_pct = round(float(rng.uniform(16.0, 24.0)), 1)

    weather_rows = []
    reg_shock_map: dict[str, np.ndarray] = {}
    for reg in regions:
        w = rng.normal(0.0, 1.0, size=n_days)
        if reg == "South":
            w[195:] -= 1.6
        reg_shock_map[reg] = w
        weather_rows.append(
            pd.DataFrame({"date": dates, "day_idx": days, "region": reg, "weather_index": w})
        )
    weather_df = pd.concat(weather_rows, ignore_index=True)

    sales_rows = []
    promo_rows = []
    for st in stores:
        sid = st["store_id"]
        reg = st["region"]
        base = st["base_sales"]
        dow = 1.0 + 0.14 * np.sin(2 * np.pi * days / 7.0)
        promo = (rng.random(n_days) < 0.18).astype(int)
        if sid == decoy_store:
            promo[:180] = (rng.random(180) < 0.72).astype(int)
            promo[180:] = 0
        elif sid in degraded_stores:
            promo[:deg_start] = (rng.random(deg_start) < 0.12).astype(int)
            promo[deg_start:] = (rng.random(n_days - deg_start) < 0.60).astype(int)

        log_sales = (
            np.log(base)
            + np.log(dow)
            + 0.28 * promo
            + 0.08 * reg_shock_map[reg]
            + rng.normal(0.0, 0.035, size=n_days)
        )
        if sid in degraded_stores:
            log_sales[deg_start:] += np.log(1.0 - true_drop_pct / 100.0)

        sales_rows.append(
            pd.DataFrame({"store_id": sid, "date": dates, "day_idx": days, "sales": np.exp(log_sales)})
        )
        promo_rows.append(
            pd.DataFrame({"store_id": sid, "date": dates, "day_idx": days, "is_promo": promo})
        )

    sales_df = pd.concat(sales_rows, ignore_index=True)
    promo_df = pd.concat(promo_rows, ignore_index=True)

    p_sales = data_dir / "sales.parquet"
    p_promo = data_dir / "promos.parquet"
    p_weather = data_dir / "weather.parquet"
    p_meta = data_dir / "store_meta.parquet"
    sales_df.to_parquet(p_sales, index=False)
    promo_df.to_parquet(p_promo, index=False)
    weather_df.to_parquet(p_weather, index=False)
    meta_df.to_parquet(p_meta, index=False)

    metadata = {
        "schema_version": "1.0",
        "profile": "ts-qa",
        "difficulty": "hard",
        "tables": ["sales.parquet", "promos.parquet", "weather.parquet", "store_meta.parquet"],
        "num_stores": len(stores),
        "num_days": n_days,
    }
    (data_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    qa_spec = {
        "task_id": task_id,
        "questions": {
            "true_degraded_stores": {"type": "set_f1", "answer": degraded_stores, "weight": 0.35},
            "degradation_start_day": {
                "type": "numeric_tolerance",
                "answer": deg_start,
                "atol": 6.0,
                "decay_scale": 20.0,
                "weight": 0.25,
            },
            "controlled_drop_pct": {
                "type": "numeric_tolerance",
                "answer": true_drop_pct,
                "atol": 2.0,
                "decay_scale": 6.0,
                "weight": 0.20,
            },
            "most_confounded_decoy_store": {"type": "exact", "answer": decoy_store, "weight": 0.20},
        },
    }

    instruction = """# Confounded Multi-Store Panel Attribution QA (Simpson's Paradox Audit)

You are given 4 daily retail panel tables over `365` days (`day_idx` `0..364`) across `24` stores in `4` regions:
- `/data/sales.parquet` (`store_id`, `date`, `day_idx`, `sales`)
- `/data/promos.parquet` (`store_id`, `date`, `day_idx`, `is_promo`)
- `/data/weather.parquet` (`date`, `day_idx`, `region`, `weather_index`)
- `/data/store_meta.parquet` (`store_id`, `region`, `base_sales`)

Warning: **Naive before-vs-after sales comparisons are heavily confounded** by regional weather shocks and drastic shifts in promotion frequency! Some stores suffered a **true structural sales degradation** starting on the same day in the second half of the year (partially masked by increased promotions), while another store suffered the **largest apparent raw H2-vs-H1 sales drop purely due to confounding (promotions + weather)** with **zero** true structural degradation.

Join all tables and perform controlled panel/regression analysis in Python to answer the 4 questions and write `/workspace/answer.json`.

## Questions
1. **`true_degraded_stores`** *(list of strings)*: All `store_id`s that experienced a genuine structural sales drop after controlling for store baseline, day-of-week seasonality, promotions (`is_promo`), and regional weather (`weather_index`).
2. **`degradation_start_day`** *(integer)*: The `day_idx` when the true structural degradation began.
3. **`controlled_drop_pct`** *(float)*: The average true controlled percentage sales drop (positive number, e.g. `20.0` for a 20% drop) on `true_degraded_stores` after `degradation_start_day`.
4. **`most_confounded_decoy_store`** *(string)*: The store with the largest raw percentage drop in mean sales from H1 (`day_idx < 180`) to H2 (`day_idx >= 180`) among stores that have **no** true structural degradation.

## Required Output Format (`/workspace/answer.json`)
```json
{
  "answers": {
    "true_degraded_stores": [],
    "degradation_start_day": 0,
    "controlled_drop_pct": 0.0,
    "most_confounded_decoy_store": "store_00"
  },
  "notes": "Brief panel attribution summary"
}
```
"""

    solve_sh = r"""#!/bin/bash
set -euo pipefail
python3 - << 'PYEOF'
import json
from pathlib import Path
import numpy as np
import pandas as pd

sales = pd.read_parquet("/data/sales.parquet")
promos = pd.read_parquet("/data/promos.parquet")
weather = pd.read_parquet("/data/weather.parquet")
meta = pd.read_parquet("/data/store_meta.parquet")

df = (
    sales.merge(promos, on=["store_id", "date", "day_idx"])
    .merge(meta[["store_id", "region"]], on="store_id")
    .merge(weather, on=["date", "day_idx", "region"])
)
df["log_sales"] = np.log(df["sales"].to_numpy(dtype=float))
df["dow_sin"] = np.sin(2 * np.pi * df["day_idx"] / 7.0)
df["dow_cos"] = np.cos(2 * np.pi * df["day_idx"] / 7.0)

h1 = df[df["day_idx"] < 180].copy()
store_ids = sorted(df["store_id"].unique())
store_to_i = {s: i for i, s in enumerate(store_ids)}

def design(sub):
    n = len(sub)
    X = np.zeros((n, len(store_ids) + 4), dtype=float)
    for idx, s in enumerate(sub["store_id"]):
        X[idx, store_to_i[s]] = 1.0
    X[:, len(store_ids)] = sub["is_promo"].to_numpy(dtype=float)
    X[:, len(store_ids) + 1] = sub["weather_index"].to_numpy(dtype=float)
    X[:, len(store_ids) + 2] = sub["dow_sin"].to_numpy(dtype=float)
    X[:, len(store_ids) + 3] = sub["dow_cos"].to_numpy(dtype=float)
    return X

beta, *_ = np.linalg.lstsq(design(h1), h1["log_sales"].to_numpy(dtype=float), rcond=None)
df["resid"] = df["log_sales"].to_numpy(dtype=float) - design(df) @ beta

degraded = []
cp_candidates = []
drops = []
for s, grp in df.groupby("store_id"):
    grp = grp.sort_values("day_idx")
    r = grp["resid"].to_numpy(dtype=float)
    cs = np.cumsum(r - np.mean(r))
    cp = int(np.argmax(cs))
    pre_m = float(np.mean(r[:cp])) if cp > 30 else 0.0
    post_m = float(np.mean(r[cp:])) if cp < len(r) - 30 else 0.0
    shift = post_m - pre_m
    if shift < -0.10 and cp >= 180:
        degraded.append(s)
        cp_candidates.append(cp)
        drops.append((1.0 - np.exp(shift)) * 100.0)

deg_start = int(round(float(np.median(cp_candidates))))
drop_pct = float(np.mean(drops))

best_decoy = None
worst_raw = 999.0
for s, grp in df.groupby("store_id"):
    if s in degraded:
        continue
    m1 = float(grp[grp["day_idx"] < 180]["sales"].mean())
    m2 = float(grp[grp["day_idx"] >= 180]["sales"].mean())
    pct = (m2 - m1) / m1
    if pct < worst_raw:
        worst_raw = pct
        best_decoy = s

out = {
    "answers": {
        "true_degraded_stores": sorted(degraded),
        "degradation_start_day": deg_start,
        "controlled_drop_pct": round(drop_pct, 2),
        "most_confounded_decoy_store": best_decoy,
    },
    "notes": f"Controlled panel DiD found degraded={degraded}, start={deg_start}, drop={drop_pct:.2f}%, decoy={best_decoy}",
}
Path("/workspace/answer.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
PYEOF
"""

    provenance = {
        "schema_version": "1.0",
        "source": "synth_confounded_panel_v1",
        "seed": seed,
        "rl_train_allowed": rl_train_allowed,
        "split": split,
        "license": "MIT",
        "files": {
            "sales.parquet": _sha256_file(p_sales),
            "promos.parquet": _sha256_file(p_promo),
            "weather.parquet": _sha256_file(p_weather),
            "store_meta.parquet": _sha256_file(p_meta),
        },
    }
    _write_common_harbor_files(
        task_dir=task_dir,
        task_id=task_id,
        description="Hard 4-table confounded retail panel attribution QA with Simpson's Paradox trap.",
        difficulty="hard",
        tags=["gymts:v1.0", "profile:ts-qa", "tier:rl-fast", "difficulty:hard", "domain:panel-causal"],
        instruction=instruction,
        qa_spec=qa_spec,
        provenance=provenance,
        solve_sh=solve_sh,
        agent_timeout_sec=600.0,
    )
    return task_dir
