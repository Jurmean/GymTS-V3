# Irregular Multi-Sensor Clock Synchronization & Robust Calibration QA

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
