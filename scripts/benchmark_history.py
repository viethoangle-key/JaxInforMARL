"""Inspect update intervals in short W&B offline benchmark logs."""
import argparse
import statistics
import struct
from pathlib import Path

from wandb.proto.wandb_internal_pb2 import Record


def records(path):
    # Read complete records from a single 32 KiB W&B block at a time.
    with path.open("rb") as stream:
        if stream.read(7)[:4] != b":W&B":
            raise ValueError(f"Invalid W&B file: {path}")
        payload = bytearray()
        while True:
            remaining = 32768 - stream.tell() % 32768
            if remaining < 7:
                stream.read(remaining)
            header = stream.read(7)
            if not header:
                break
            _, size, kind = struct.unpack("<IHB", header)
            data = stream.read(size)
            if kind not in (1, 2, 3, 4) or len(data) != size:
                raise ValueError(f"Unsupported or incomplete W&B record: {path}")
            payload.extend(data)
            if kind in (1, 4):
                yield Record.FromString(bytes(payload))
                payload.clear()


def summarize(path):
    # Compare callback timestamps inside one run, excluding startup and evaluation.
    times = []
    samples = []
    for record in records(path):
        if record.HasField("history"):
            row = {item.key or ".".join(item.nested_key): item.value_json for item in record.history.item}
            if "env_step" in row:
                times.append(float(row["_timestamp"]))
        if record.HasField("stats"):
            stats = {item.key: item.value_json for item in record.stats.item}
            if "gpu.0.gpu" in stats:
                samples.append((record.stats.timestamp.ToNanoseconds() / 1e9, stats))

    if len(times) < 2:
        raise ValueError("At least two logged updates are required")
    intervals = [b - a for a, b in zip(times, times[1:])]
    print(path.name, len(intervals), "intervals (s)", [round(x, 2) for x in intervals])
    print(f"Mean {statistics.mean(intervals):.3f}s, median {statistics.median(intervals):.3f}s")

    # Restrict GPU samples to the same interval as the update timings.
    for key in ("gpu.0.gpu", "gpu.0.powerWatts", "gpu.0.temp", "gpu.0.enforcedPowerLimitWatts"):
        values = [float(row[key]) for t, row in samples if times[0] <= t <= times[-1] and key in row]
        if values:
            print(key, len(values), f"mean {statistics.mean(values):.2f}, range {min(values)}–{max(values)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    for log in parser.parse_args().logs:
        summarize(log)
