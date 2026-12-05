"""Poll all visible NVIDIA GPUs and reserve persistently low-load devices.

Reservations coordinate this search's workers only; they do not lock out other
users. Every job is assigned afresh, and running jobs are never preempted.
"""
import csv
from datetime import datetime, timezone
import json
import os
import subprocess
import threading
import time


def query_gpus():
    result = subprocess.run([
        "nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=15)
    devices = []
    for row in csv.reader(result.stdout.splitlines()):
        try:
            index, free, util = (int(value.strip()) for value in row)
        except ValueError:
            continue  # Unavailable/N/A readings must not imply idle hardware.
        if free >= 0 and 0 <= util <= 100:
            devices.append(dict(index=str(index), free_mib=free, utilization=util))
    return devices


class GpuPool:
    def __init__(self, status_path, *, min_free_gb=40, max_util=10,
                 idle_seconds=60, poll_seconds=10, query=query_gpus, clock=time.monotonic):
        self.status_path = status_path
        self.min_free_mib = min_free_gb * 1024
        self.max_util = max_util
        self.idle_seconds = idle_seconds
        self.poll_seconds = poll_seconds
        self.query, self.clock = query, clock
        self.lock = threading.Lock()
        self.reserved = set()
        self.idle_since = {}
        self.devices = []
        self.last_poll = float("-inf")
        self.last_notice = float("-inf")

    def write_status(self, now, error=None):
        state = dict(updated_utc=datetime.now(timezone.utc).isoformat(),
                     policy=dict(min_free_gb=self.min_free_mib / 1024, max_util=self.max_util,
                                 idle_seconds=self.idle_seconds, poll_seconds=self.poll_seconds),
                     reserved_gpus=sorted(self.reserved), error=error, devices=[])
        for device in self.devices:
            since = self.idle_since.get(device["index"])
            state["devices"].append(dict(device, low_load_seconds=0 if since is None else round(now - since, 1)))
        temporary = self.status_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.replace(temporary, self.status_path)

    def try_acquire(self):
        with self.lock:
            now = self.clock()
            if now - self.last_poll >= self.poll_seconds:
                self.last_poll = now
                try:
                    self.devices = self.query()
                except (OSError, subprocess.SubprocessError) as error:
                    self.devices = []
                    self.idle_since.clear()
                    self.write_status(now, str(error))
                    if now - self.last_notice >= 60:
                        print("GPU WAIT: monitoring unavailable; retrying:", str(error), flush=True)
                        self.last_notice = now
                    return None
                present = {d["index"] for d in self.devices}
                self.idle_since = {k: v for k, v in self.idle_since.items() if k in present}
                for device in self.devices:
                    index = device["index"]
                    low = (index not in self.reserved and device["free_mib"] >= self.min_free_mib
                           and device["utilization"] <= self.max_util)
                    if low:
                        self.idle_since.setdefault(index, now)
                    else:
                        self.idle_since.pop(index, None)
                self.write_status(now)
            candidates = [d for d in self.devices if d["index"] in self.idle_since
                          and d["index"] not in self.reserved
                          and now - self.idle_since[d["index"]] >= self.idle_seconds]
            if candidates:
                selected = min(candidates, key=lambda d: (d["utilization"], -d["free_mib"], int(d["index"])))
                index = selected["index"]
                self.reserved.add(index)
                self.idle_since.pop(index, None)
                self.write_status(now)
                print("GPU ASSIGNED", index, "free_MiB", selected["free_mib"], flush=True)
                return index
            if now - self.last_notice >= 60:
                print("GPU WAIT: waiting for sustained low load and sufficient free memory", flush=True)
                self.last_notice = now
            return None

    def release(self, gpu):
        with self.lock:
            self.reserved.discard(gpu)
            self.idle_since.pop(gpu, None)
            # Re-query after this job exits; never reuse its stale idle sample.
            self.last_poll = float("-inf")
            self.write_status(self.clock())
