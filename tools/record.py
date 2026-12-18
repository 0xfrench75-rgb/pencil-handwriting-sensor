"""Record PencilCap data over Bluetooth into a CSV file.

    pip install bleak
    python tools/record.py --calibrate-axes          # once per board: pencil upright, tip down
    python tools/record.py --label A --out data/A_001.csv

Values are converted to the units the simulation uses: accelerometer in m/s²
(specific force, gravity included) and gyroscope in rad/s. With an axis file (made by
--calibrate-axes, default `axes.json`), the axes are also turned into the simulation's
frame, where z runs along the pencil from the tip to the top.

CSV columns:
    t        seconds on the device clock (sample index x 10 ms), steady even when
             Bluetooth delivers samples in bursts
    host_t   time on this computer when the sample arrived
    seq      raw 8-bit sequence number
    ax..gz   motion in the pencil frame (or raw chip axes if no axis file)
    pen, still, button, mic_db, label
Samples lost over the air become rows with empty values at their own `t`, so a later
resampling step can see the gap instead of stretching over it.
"""
import argparse
import asyncio
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pencilproto as pp  # noqa: E402

NUS_RX = "6e400002-b5a3-f393-e0a9-e50e24dcca9e"
NUS_TX = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"
HEADER = ["t", "host_t", "seq", "ax", "ay", "az", "gx", "gy", "gz", "pen", "still", "button", "mic_db", "label"]
NO_DATA_TIMEOUT_S = 3.0


def sample_row(index, sample, host_t, label, axis_map):
    acc = pp.apply_axis_map(axis_map, sample.acc)
    gyr = pp.apply_axis_map(axis_map, sample.gyr)
    return [f"{index * pp.SAMPLE_PERIOD_S:.2f}", f"{host_t:.4f}", sample.seq, *(f"{v:.4f}" for v in acc + gyr),
            sample.pen, sample.still, sample.button, sample.mic_db, label]


def gap_rows(first_missing_index, count, label):
    """Placeholder rows for samples lost over the air: only t and label are filled in."""
    return [[f"{(first_missing_index + i) * pp.SAMPLE_PERIOD_S:.2f}"] + [""] * (len(HEADER) - 2) + [label]
            for i in range(count)]


async def find_device():
    from bleak import BleakScanner

    print("Scanning for PencilCap...")
    dev = await BleakScanner.find_device_by_name("PencilCap", timeout=15)
    if dev is None:
        raise SystemExit("PencilCap not found. Is it powered and blinking blue?")
    return dev


async def stream(dev, seconds, on_sample, progress=None):
    """Connect, make sure streaming is on, and feed every sample to on_sample(sample, host_t)."""
    from bleak import BleakClient

    buf = bytearray()
    count = {"n": 0}

    def on_data(_, data: bytearray):
        buf.extend(data)
        now = time.time()
        for s in pp.take_packets(buf):
            count["n"] += 1
            on_sample(s, now)

    async with BleakClient(dev) as client:
        await client.start_notify(NUS_TX, on_data)
        # A pause ('P') from an earlier session survives a reconnect on older firmware,
        # so always ask the device to resume.
        await client.write_gatt_char(NUS_RX, b"R", response=False)
        t0 = time.time()
        while time.time() - t0 < seconds:
            await asyncio.sleep(1)
            if count["n"] == 0 and time.time() - t0 >= NO_DATA_TIMEOUT_S:
                raise SystemExit("Connected, but no samples arrived. Try power-cycling the PencilCap.")
            if progress:
                progress()
        await client.stop_notify(NUS_TX)


async def record(args):
    axis_map = pp.IDENTITY
    if args.axes and os.path.exists(args.axes):
        axis_map = pp.load_axis_map(args.axes)
        print(f"Using axis map from {args.axes}")
    else:
        print(f"No axis file ({args.axes}); writing raw chip axes. Run --calibrate-axes first "
              "so the data matches the simulation's frame.")
    dev = await find_device()
    tracker = pp.SeqTracker()
    stats = {"n": 0, "pen": 0}

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)

        def on_sample(s, host_t):
            index, missing = tracker.update(s.seq)
            if missing:
                w.writerows(gap_rows(index - missing, missing, args.label))
            w.writerow(sample_row(index, s, host_t, args.label, axis_map))
            stats["n"] += 1
            stats["pen"] += s.pen

        def progress():
            f.flush()
            print(f"  {stats['n']} samples, {tracker.lost} lost, pen down {stats['pen']}")

        print(f"Recording to {args.out} for {args.seconds}s. Write now.")
        await stream(dev, args.seconds, on_sample, progress)
    print(f"Done: {stats['n']} samples, {tracker.lost} lost.")


async def calibrate_axes(args):
    dev = await find_device()
    sums, n = [0.0, 0.0, 0.0], 0

    def on_sample(s, _):
        nonlocal n
        for i in range(3):
            sums[i] += s.acc[i]
        n += 1

    print("Hold the pencil upright, tip down on the table, and keep it still...")
    await stream(dev, 3, on_sample)
    if n == 0:
        raise SystemExit("No samples arrived.")
    mean = [v / n for v in sums]
    m = pp.axis_map_from_still(mean)
    pp.save_axis_map(args.axes, m, mean)
    z = pp.apply_axis_map(m, mean)
    print(f"Raw reading {tuple(round(v, 2) for v in mean)} m/s². Saved {args.axes}.")
    print(f"Check: z now reads {z[2]:.2f} m/s² (should be about +9.8).")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Record PencilCap data to CSV.")
    p.add_argument("--out", default="recording.csv")
    p.add_argument("--label", default="")
    p.add_argument("--seconds", type=float, default=10)
    p.add_argument("--axes", default="axes.json", help="axis map file written by --calibrate-axes")
    p.add_argument("--calibrate-axes", action="store_true",
                   help="find which chip axis runs along the pencil and save it to --axes")
    a = p.parse_args()
    asyncio.run(calibrate_axes(a) if a.calibrate_axes else record(a))
