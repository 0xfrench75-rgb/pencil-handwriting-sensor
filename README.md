# Pencil Handwriting Sensor (PencilCap)

A motion-sensing cap for the top of an ordinary pencil. It streams motion and
pen-on-paper data over Bluetooth, so an AI can turn what you write into text, commands,
or drawings.

```
firmware/pencilcap/   Arduino firmware for the Seeed XIAO nRF52840 Sense
tools/record.py       Records the Bluetooth stream to CSV (for training data)
tools/pencilproto.py  Packet format, sequence counting, axis and offset calibration
tools/segment.py      Splits a recording into letters
simulation/           Physics simulation + AI recognition experiments
tests/                Checks that run without hardware (pytest)
```

## Hardware

- Seeed XIAO nRF52840 Sense (called "Seeed XIAO BLE Sense - nRF52840" in the Arduino board menu). Its onboard LSM6DS3TR-C motion sensor and PDM microphone are used.
- Small LiPo battery (40–100 mAh) on the BAT+/BAT− pads
- Optional: a tactile button from **D1** to **GND**, used to mark data while recording
- Mount the board on the pencil's top end, with the USB-C port pointing away from the tip

## Flashing

1. In the Arduino IDE, add this Boards Manager URL:
   `https://files.seeedstudio.com/arduino/package_seeeduino_boards_index.json`
2. Install the board package **Seeed nRF52 mbed-enabled Boards** (tested with 2.9.3).
3. Install the libraries **ArduinoBLE** (2.1.1) and **Seeed Arduino LSM6DS3** (2.0.8).
4. Open `firmware/pencilcap/pencilcap.ino`, select **XIAO nRF52840 Sense**, and upload.

Or from the command line:

```bash
arduino-cli compile --fqbn Seeeduino:mbed:xiaonRF52840Sense firmware/pencilcap
```

LED: blue blink = waiting for a connection, green = connected, red = pen on paper.
Fast red blink = motion sensor not found, slow red blink = Bluetooth failed to start.

## Data stream

The firmware uses the Nordic UART Service, and the device is named `PencilCap`.
It sends one 16-byte packet per sample at 100 Hz:

| Bytes | Content |
|---|---|
| 0 | `0xA5` sync |
| 1 | sequence number (detects lost samples) |
| 2–13 | int16 accel x/y/z (±4 g, 0.122 mg/LSB), gyro x/y/z (±500 dps, 17.5 mdps/LSB) |
| 14 | flags: bit0 pen on paper, bit1 pencil still, bit2 button held |

The motion values are raw, offsets included. The firmware reads all six in one I2C
transaction, so they come from the same sensor sample. "Still" means the readings barely
varied over the last 100 ms; the firmware learns the gyro's zero-rate offset (up to about
±10 dps on this chip) during those moments, so the flag works whatever the offset.
| 15 | microphone scratch level above the noise floor, 0.5 dB steps |

Send one byte to the RX characteristic: `P` pauses, `R` resumes, `Z` re-learns the
microphone noise floor. A new connection always starts streaming.

The microphone level is measured over 10 ms, one value per sample. Only that loudness
number leaves the pencil, never audio.

### Recording

```bash
pip install bleak
python tools/record.py --calibrate-acc       # once per board: six still poses
python tools/record.py --calibrate-axes      # once per board
python tools/record.py --label A --seconds 20 --out A_001.csv
```

**Calibrate the accelerometer offset.** Straight from the factory, the LSM6DS3TR-C's
accelerometer can be off by about 40 mg per axis. `--calibrate-acc` asks you to hold the
cap still in six poses (each face down in turn), fits a sphere through the six readings,
and saves the offset to `acc_offset.json`; recordings subtract it. In the simulation this
cuts the median shape error of a rebuilt letter from 0.19 to 0.14 of the letter height.

**Then calibrate the axes.** The simulation and the model expect z to run along the
pencil, from the tip to the top. On the board, the chip's z axis is perpendicular to the
board, so with the board mounted lengthwise the pencil runs along one of the chip's other
axes. `--calibrate-axes` asks you to hold the pencil upright, tip down, for 3 seconds, finds
the axis that reads gravity, and saves the mapping to `axes.json`. Recordings then use the
simulation's frame. How the cap is turned around the pencil doesn't matter: the model's
roll correction removes it.

The CSV's `t` column is the device's own clock (sample number × 10 ms), which stays even
when Bluetooth delivers samples in bursts. `host_t` is when each sample reached the
computer. Lost samples appear as rows with only `t` filled in, so a gap is visible
instead of silently stretched over.

## Simulation results

`simulation/` models a virtual writer, how the pencil tilts in the hand, and a noisy
motion sensor on the top. It then tests two ways to read the writing. Run it from inside
`simulation/` (the scripts read and write files there), about 4 minutes:

```bash
pip install -r requirements.txt
cd simulation
python train.py && python vision_test.py && python figures.py && python build_report.py
```

The blind read in Approach B is a manual step: someone (a person or a vision model) reads
`vision_blind.png` without looking at `vision_key.gen.json`, and the score goes into
`vision_result.gen.json` (copy `vision_result.example.json`). Until then `report.html`
says the read hasn't been done. The median shape error is computed from the key.

The simulated sensor uses the LSM6DS3TR-C's datasheet figures (offsets of about ±40 mg
and ±10 dps, noise of 90 µg/√Hz and 7 mdps/√Hz). The `experiments` workflow re-runs the
training on every pull request that changes the simulation (Dec 18 run, mean of 3 seeds):

- **Trained AI on raw motion:** 99.2% of capital letters correct for writers it never saw.
  The key step is correcting for how the cap is rotated on the pencil, using gravity
  while the pencil is still. Without it, accuracy is 91.6% (72.6% with only 5 training
  writers). Training on 2, 5 and 10 writers gives 82.5%, 95.4% and 99.1%. The sensor
  offsets barely matter here (99.3% without the accelerometer calibration or the gyro
  offset removal), and neither does 10x the sensor noise (99.0%); they matter for
  rebuilding the shape below.
- **Rebuild the shape, then let a vision model read it:** 75–90% read correctly in manual
  blind reads.

These are upper bounds. Simulated writers all use the same letter shapes and stroke order,
and every simulated letter is cut out exactly, with a still moment before and after it.

### Finding the letters in a stream

`tools/segment.py` splits a continuous recording into letters: a pen-up gap with a still
moment of at least 0.15 s ends a letter, while the air moves between strokes of one letter
don't. On simulated five-letter words it found every letter boundary within 5 samples in
30 of 30 words. Real writers don't always pause between letters, so expect it to do worse
on real data.

## Tests

```bash
pip install numpy scipy pytest
pytest
```

They check the packet format against the firmware's layout, sequence counting across the
255→0 wrap, the axis calibration, the report step on a fresh clone, that the roll
correction really removes the cap's rotation, that the reconstruction stays close on
clean simulated data, the accelerometer offset fit, and letter segmentation on simulated
words. GitHub Actions runs them, and compiles the firmware, on every pull
request.

## Status

- The firmware compiles (checked in CI). It has **not been tested on real hardware yet.**
- The pen-on-paper thresholds (`PEN_ON_DB`, `PEN_OFF_DB`) are guesses. It's also unproven that
  the microphone hears the scratch clearly from the top of the pencil.
- The Bluetooth link has no pairing or encryption yet, so anyone nearby can connect and
  read the motion stream. Fine for a bench prototype, not for carrying around.
- Next steps: record real data with `tools/record.py`, retrain the model on it, and add the
  companion app that sends rebuilt strokes to GPT-6.3 Astra.

## Related work

- [metanav/Handwriting_Recognition_IMU](https://github.com/metanav/Handwriting_Recognition_IMU): IMU pen, on-device recognition of digits
- [krishk97/Smart_Pen](https://github.com/krishk97/Smart_Pen): Arduino Nano + IMU pen with deep-learning character recognition
- [BTS-MicroNet/BTS-magic-wand](https://github.com/BTS-MicroNet/BTS-magic-wand): IMU pen + TFLite Micro for Hangul letters
- [Omni Pen (Fab Academy 2026)](https://fabacademy.org/2026/labs/aalto/students/tomi-nieminen/final-project.html): XIAO nRF52840 Sense pen, clip-on idea
- [Handwriting-Assistant (UbiComp 2022)](https://yafengnju.github.io/YinPaper/UbiComp2022Bu.pdf): sensor in a cap on the tail of an ordinary pen
- [IMU-based online handwriting recognition (arXiv 2105.12434)](https://arxiv.org/abs/2105.12434)
