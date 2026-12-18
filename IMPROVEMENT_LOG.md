# Improvement log

Running record of the improvement rounds on the `auto-improve` branch. Each round adds a
dated section: what changed, what was checked, and what comes next. The backlog comes
from the code review of commit 931cb90 (Dec 17, 2026); finding numbers below refer to it.

## 2026-12-18, round 1

Done:
- **Pencil axis (finding 1).** New `tools/pencilproto.py` holds the packet format, sequence
  counting and axis remapping. `record.py --calibrate-axes` finds which chip axis runs along
  the pencil from a 3-second still test (pencil upright, tip down) and saves `axes.json`;
  recordings then use the simulation's frame (z = tip to top). Roll around the pencil is left
  to the model's roll correction.
- **Microphone timing (finding 2).** PDM buffer 1024 → 320 bytes, so one level arrives per
  10 ms sample instead of every 32 ms. Packets without fresh audio repeat the last level
  instead of sending 0. The pen-down hold is now 40 ms of time, not 4 readings.
- **Report step (finding 3).** `build_report.py` no longer crashes without
  `vision_result.gen.json`; it says the blind read hasn't been done. The median shape error
  is computed from `vision_key.gen.json` instead of the hard-coded 0.16.
  `vision_result.example.json` shows the format.
- **Noise floor during long writing (finding 5).** The floor only creeps up while the pen
  is up.
- **Recorder (findings 7, 8, 9).** Time column from the sequence number (host time kept in
  `host_t`); lost samples become gap rows; the file is closed and flushed properly; the
  recorder sends `R` on connect and stops with an error if no samples arrive in 3 s. The
  firmware also resumes streaming on every new connection.
- **Repo setup (findings 13, 14).** `requirements.txt`, `pytest.ini`, tests in `tests/`
  (19 pass locally), GitHub Actions running the tests and compiling the firmware. README:
  run the simulation from `simulation/`, the blind read is manual, axis calibration, letter
  boundaries are given for free in the simulation, the Bluetooth link is open. `align_roll`
  moved from `train.py` to `sim.py` (still imported by `train.py`) so it can be tested
  without torch.

Checked: tests pass locally (scipy replaced by a numpy stand-in on this machine; CI uses
real scipy). Firmware compile is checked only by CI. Nothing tested on hardware.

Not changed: no license file (the owner picks one); the simulation's noise numbers.

## 2026-12-18, round 2

Done:
- **Sensor bias (finding 4).** Checked ST's LSM6DS3 datasheet (table 3): zero-g offset typ.
  ±40 mg, zero-rate level typ. ±10 dps, noise 90 µg/√Hz and 7 mdps/√Hz.
  - Simulation: `add_sensor_noise` now uses those figures (offsets drawn at ~half the
    typical value as 1 sigma). New `remove_gyro_bias` subtracts the still moment's gyro
    reading; `train.py` applies it. Uncalibrated accelerometer offset raised the median
    rebuilt-letter error from 0.14 to 0.19 of letter height (4 writers x 26 letters).
  - Accelerometer calibration: `pencilproto.fit_acc_offset` (sphere fit, pure Python) and
    `record.py --calibrate-acc` (six still poses → `acc_offset.json`, subtracted from every
    recording). With it the simulated error is back to 0.14 (`acc_calibrated=True`, ~5 mg left).
  - Firmware: the still flag tested the raw gyro rate against 3 dps, which a ±10 dps
    offset could make never true. It now uses the spread over the last 100 ms (10-sample
    window) and learns the gyro offset during still moments. A Python model of this
    detector on simulated words with 6–9 dps offsets learned the offset to 0.04 dps and gave
    still flags that segmented every word correctly. (An exponential moving variance was
    tried first: it needed ~60 samples to settle after motion, longer than the pauses.)
  - `train.py`: two new experiments, `no_acc_calibration` and `no_gyro_bias_removal`.
- **Sensor smoothing (finding 10), part.** One 12-byte burst read of gyro + accelerometer
  with block data update on (CTRL3_C = 0x44), so all six values come from one sample.
  A read error now bumps the sequence number so the host logs it as lost. The digital
  low-pass is not changed yet (see Next).
- **Letter segmentation (finding 11).** `tools/segment.py`: a pen-up gap containing ≥ 0.15 s
  of stillness ends a letter. 30/30 random simulated five-letter words segmented within
  5 samples of the truth; tests in `tests/test_segment.py`.
- **Small items (round 1 Next list, item 6).** `reconstruct_tip` lost its unused `pen` argument;
  `train.py` uses CUDA when present.
- **CI.** New `experiments` workflow retrains on every PR that touches `sim.py`/`train.py`
  and puts the accuracy table in the run summary.
- Report text now names the LSM6DS3TR-C.

Checked: 29 tests pass locally (numpy stand-in for scipy here) and in CI; the firmware
compiles in CI (so the library's `readRegisterRegion`/`writeRegister` are usable). The
`experiments` run (about 40 min on a CPU runner) gave 99.2% for the main model with the
datasheet noise, unchanged from before; dropping the accelerometer calibration or the gyro
offset removal changes nothing for the trained model (99.3%), so their value is in the
shape rebuild. README updated with these numbers. Nothing tested on hardware.

## Next (in order)

1. **Gyro digital low-pass.** Confirm the LSM6DS3TR-C's CTRL1_XL / CTRL4_C / CTRL6_C bits in
   the TR-C datasheet (the ST site wasn't reachable from here) before setting the filters;
   the Seeed library's `accelBandWidth` setting was written for the older LSM6DS3.
2. **Bluetooth privacy (finding 6).** Require bonding with LE Secure Connections where
   ArduinoBLE supports it on this core.
3. **Battery (finding 12).** Blink instead of a solid LED; sleep the IMU and microphone while
   disconnected.
4. **Segmenter in the pipeline.** Use `segment.py` to cut a simulated word stream and train
   or test on the cut letters, to see how much imperfect cuts cost.
5. Retune `PEN_ON_DB` / `PEN_OFF_DB` and the still thresholds once real recordings exist
   (needs the hardware).
