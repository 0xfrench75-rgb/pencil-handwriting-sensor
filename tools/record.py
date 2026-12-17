"""Record PencilCap data over Bluetooth into a CSV file.

    pip install bleak
    python tools/record.py --label A --out data/A_001.csv

Values are converted to the same units the simulation uses: accelerometer in m/s²
(specific force, gravity included) and gyroscope in rad/s.
"""
import argparse
import asyncio
import csv
import math
import struct
import time

from bleak import BleakClient, BleakScanner

NUS_TX = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"
ACC_TO_MS2 = 0.122e-3 * 9.80665
GYR_TO_RADS = 17.5e-3 * math.pi / 180


async def main(args):
    print("Scanning for PencilCap...")
    dev = await BleakScanner.find_device_by_name("PencilCap", timeout=15)
    if dev is None:
        raise SystemExit("PencilCap not found. Is it powered and blinking blue?")

    buf = bytearray()
    stats = dict(n=0, lost=0, last_seq=None, pen=0)
    f = open(args.out, "w", newline="")
    w = csv.writer(f)
    w.writerow(["t", "seq", "ax", "ay", "az", "gx", "gy", "gz", "pen", "still", "button", "mic_db", "label"])

    def on_data(_, data: bytearray):
        buf.extend(data)
        while len(buf) >= 16:
            if buf[0] != 0xA5:
                del buf[0]
                continue
            seq = buf[1]
            raw = struct.unpack_from("<6h", buf, 2)
            flags, mic = buf[14], buf[15]
            del buf[:16]
            if stats["last_seq"] is not None:
                stats["lost"] += (seq - stats["last_seq"] - 1) % 256
            stats["last_seq"] = seq
            stats["n"] += 1
            stats["pen"] += flags & 1
            acc = [v * ACC_TO_MS2 for v in raw[:3]]
            gyr = [v * GYR_TO_RADS for v in raw[3:]]
            w.writerow([f"{time.time():.4f}", seq, *(f"{v:.4f}" for v in acc + gyr),
                        flags & 1, (flags >> 1) & 1, (flags >> 2) & 1, mic / 2, args.label])

    async with BleakClient(dev) as client:
        await client.start_notify(NUS_TX, on_data)
        print(f"Recording to {args.out} for {args.seconds}s. Write now.")
        t0 = time.time()
        while time.time() - t0 < args.seconds:
            await asyncio.sleep(1)
            print(f"  {stats['n']} samples, {stats['lost']} lost, pen down {stats['pen']}")
        await client.stop_notify(NUS_TX)
    f.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="recording.csv")
    p.add_argument("--label", default="")
    p.add_argument("--seconds", type=float, default=10)
    asyncio.run(main(p.parse_args()))
