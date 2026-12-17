# Pencil Handwriting Sensor (PencilCap)

A motion-sensing cap for the top of an ordinary pencil. It streams motion and
pen-on-paper data over Bluetooth, so an AI can turn what you write into text, commands,
or drawings.

```
firmware/pencilcap/   Arduino firmware for the Seeed XIAO nRF52840 Sense
tools/record.py       Records the Bluetooth stream to CSV (for training data)
simulation/           Physics simulation + AI recognition experiments
```

## Hardware

- Seeed XIAO nRF52840 Sense. Its onboard LSM6DS3TR-C motion sensor and PDM microphone are used.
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
| 15 | microphone scratch level above the noise floor, 0.5 dB steps |

Send one byte to the RX characteristic: `P` pauses, `R` resumes, `Z` re-learns the
microphone noise floor.

```bash
pip install bleak
python tools/record.py --label A --seconds 20 --out A_001.csv
```

## Simulation results

`simulation/` models a virtual writer, how the pencil tilts in the hand, and a noisy
motion sensor on the top. It then tests two ways to read the writing. Run it with
`pip install numpy scipy matplotlib torch`, then
`python train.py && python vision_test.py && python figures.py && python build_report.py`
(about 4 minutes).

- **Trained AI on raw motion:** 99% of capital letters correct for writers it never saw.
  The key step is correcting for how the cap is rotated on the pencil, using gravity
  while the pencil is still. Without it, accuracy is 92%.
- **Rebuild the shape, then let a vision model read it:** 75–90% read correctly in blind tests.

These are upper bounds. Simulated writers all use the same letter shapes and stroke order.

## Status

- The firmware compiles. It has **not been tested on real hardware yet.**
- The pen-on-paper thresholds (`PEN_ON_DB`, `PEN_OFF_DB`) are guesses. It's also unproven that
  the microphone hears the scratch clearly from the top of the pencil.
- Next steps: record real data with `tools/record.py`, retrain the model on it, and add the
  companion app that sends rebuilt strokes to GPT-6.3 Astra.

## Related work

- [metanav/Handwriting_Recognition_IMU](https://github.com/metanav/Handwriting_Recognition_IMU): IMU pen, on-device recognition of digits
- [krishk97/Smart_Pen](https://github.com/krishk97/Smart_Pen): Arduino Nano + IMU pen with deep-learning character recognition
- [BTS-MicroNet/BTS-magic-wand](https://github.com/BTS-MicroNet/BTS-magic-wand): IMU pen + TFLite Micro for Hangul letters
- [Omni Pen (Fab Academy 2026)](https://fabacademy.org/2026/labs/aalto/students/tomi-nieminen/final-project.html): XIAO nRF52840 Sense pen, clip-on idea
- [Handwriting-Assistant (UbiComp 2022)](https://yafengnju.github.io/YinPaper/UbiComp2022Bu.pdf): sensor in a cap on the tail of an ordinary pen
- [IMU-based online handwriting recognition (arXiv 2105.12434)](https://arxiv.org/abs/2105.12434)
