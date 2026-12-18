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

## Next (in order)

1. **Sensor bias (finding 4).** Estimate gyro bias at boot and during still moments in the
   firmware and subtract it before the stillness test, or test stillness on short-window
   variance. Then change `sim.add_sensor_noise` to LSM6DS3TR-C levels (datasheet: about
   ±40 mg, ±10 dps typical offset) and its docstring, rerun `train.py`, and update the
   README numbers. The report text still says LSM6DSOX/BMI270.
2. **Sensor smoothing (finding 10).** Turn on the chip's digital low-pass at 104 Hz, or read
   the FIFO, and burst-read all 12 data bytes in one I2C transaction.
3. **Bluetooth privacy (finding 6).** Require bonding with LE Secure Connections where
   ArduinoBLE supports it on this core.
4. **Letter segmentation (finding 11).** A segmenter on the still flag plus pen-up gaps, with
   a test on a simulated stream of several letters.
5. **Battery (finding 12).** Blink instead of a solid LED; sleep the IMU and microphone while
   disconnected.
6. Small items: `reconstruct_tip` takes an unused `pen` argument; `train.py` could use CUDA.
7. Retune `PEN_ON_DB` / `PEN_OFF_DB` once real recordings exist (needs the hardware).
