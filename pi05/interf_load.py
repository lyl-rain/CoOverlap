#!/usr/bin/env python3
"""A fixed interference load for the period replays — the task book's §2.1 "加入固定干扰", §3 "干扰条件化计划",
§4.3 (CPU compute, CPU memory bandwidth pressure, camera preprocessing / transfer) and §5.4 (the camera as a fixed
device load that changes neither the VLM's views nor its input rate).

A separate process, so that it is to a replay what another tenant of the board is: the replay tool is not touched.
It runs one load until the file --stop appears, or --seconds have passed, or its parent process is gone, and writes
what it did, once a second, to --out/interf.csv — the work of that second and the CPU time of the load's processes —
so that two windows can be shown to have run under the same load. --out/ready appears once the load is at its
steady state; interf_summary.json at its end.

  cpu      --threads processes, each busy all the time on a core of its own (--cores, in turn); the other cores stay
            free. Processes, not threads: Python threads would share one interpreter lock and take one core in all
  mem      --threads processes, each copying between two arrays of --mib MiB again and again (read one, write the
            other): the CPU's traffic to the memory the GPU reads and writes too
  camera   every --period-ms: --frames frames of --width x --height copied from pinned host memory to the GPU and
            preprocessed there — to float, resized to 224 x 224, normalized — in this process's own CUDA context

Usage: interf_load.py --type cpu|mem|camera --out DIR [--stop FILE] [--threads N] [--cores 2,3,5,6,9,10] [--mib 256]
                      [--period-ms 33.3] [--frames 3] [--width 1920] [--height 1080] [--seconds S]
interf.csv, one line a second: t_s (since the load's start), seconds (the length of that interval), work (the
interval's: rounds of arithmetic for cpu, bytes for mem, bursts for camera), work_per_s, cpu_s (the load's
processes' CPU time of the interval), note (cpu and mem: the least and the most CPU time of one process of the
interval; camera: the bursts' duration in us, median and max, and the longest time from one burst to the next).
The levels a batch runs with are that batch's decision; this file only makes them and records them.
"""
import argparse
import csv
import ctypes
import json
import multiprocessing
import os
import pathlib
import signal
import statistics
import sys
import time

import numpy as np

ROUND = 20000   # the cpu load: arithmetic operations between two looks at the stop file


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--type", required=True, choices=("cpu", "mem", "camera"))
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--stop", type=pathlib.Path, help="the load ends when this file exists (default: --out/stop)")
    p.add_argument("--threads", type=int, default=6, help="cpu and mem: the load's processes")
    p.add_argument("--cores", default="2,3,5,6,9,10", help="cpu: the cores the processes are pinned to, in turn")
    p.add_argument("--mib", type=int, default=256, help="mem: each process copies between two arrays of this size")
    p.add_argument("--period-ms", type=float, default=33.3, help="camera: one burst every so many ms")
    p.add_argument("--frames", type=int, default=3, help="camera: frames a burst")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--seconds", type=float, default=0,
                   help="end after so many seconds, stopped or not (0: only --stop or a lost parent ends the load)")
    return p.parse_args()


def die_with_parent():
    """The load must not outlive the process that started it, on the shared board above all: Linux ends it with its
    parent (PR_SET_PDEATHSIG); everywhere a process of the load also looks at its parent between two rounds."""
    parent = os.getppid()
    if sys.platform == "linux":
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0)   # PR_SET_PDEATHSIG, SIGTERM
    if parent == 1:
        sys.exit("the process that started the load is gone")
    return parent


def running(stop, parent):
    return not stop.exists() and os.getppid() == parent


def pin(core):
    if core is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {core})


def report(work, cpu, done):
    """A process tells what it has done: its work, and its own CPU time since it started."""
    with work.get_lock():
        work.value += done
        cpu.value = time.process_time()


def cpu_child(stop, work, cpu, core):
    """One busy process on one core: fixed pieces of arithmetic until the stop file appears."""
    parent = die_with_parent()
    pin(core)
    while running(stop, parent):
        x = 0
        for _ in range(ROUND):
            x = (x * 31 + 7) % 1000003
        report(work, cpu, ROUND)


def mem_child(stop, work, cpu, mib):
    """One process copying between two arrays of mib MiB again and again: read one, write the other."""
    parent = die_with_parent()
    source = np.ones(mib << 20, dtype=np.uint8)
    target = np.zeros_like(source)
    while running(stop, parent):
        np.copyto(target, source)
        report(work, cpu, 2 * source.nbytes)


class Children:
    """The load's processes: what each has done and how long it has run on a CPU."""

    def __init__(self, args):
        context = multiprocessing.get_context("spawn")
        self.processes, self.works, self.cpus = [], [], []
        cores = [int(x) for x in args.cores.split(",") if x]
        body = cpu_child if args.type == "cpu" else mem_child
        for i in range(args.threads):
            work, cpu = context.Value("q", 0), context.Value("d", 0.0)
            extra = {"core": cores[i % len(cores)]} if args.type == "cpu" else {"mib": args.mib}
            self.processes.append(context.Process(target=body, args=(args.stop, work, cpu), kwargs=extra, daemon=True))
            self.works.append(work)
            self.cpus.append(cpu)
        for process in self.processes:
            process.start()

    def state(self):
        """(the work of all the processes, [each one's CPU time in seconds])."""
        return [sum(work.value for work in self.works), [cpu.value for cpu in self.cpus]]

    def dead(self):
        """The exit codes of the processes that are not running any more: none while the load is whole."""
        return [p.exitcode for p in self.processes if p.exitcode is not None]


class Camera:
    """A camera's fixed load: every period, frames from host memory to the GPU, there preprocessed."""

    def __init__(self, args):
        import torch

        self.torch = torch
        self.period_ns = int(args.period_ms * 1e6)
        torch.manual_seed(0)
        self.host = [torch.randint(0, 256, (args.height, args.width, 3), dtype=torch.uint8).pin_memory()
                     for _ in range(args.frames)]
        self.device = [torch.empty_like(frame, device="cuda") for frame in self.host]
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
        self.cpu_base = time.thread_time()
        self.last = None
        self.bursts = 0   # the bursts since the load was ready

    def burst(self):
        """The frames of one burst, copied and preprocessed: how long it took, in us, and the ms since the last one."""
        torch = self.torch
        began = time.perf_counter()
        gap = (began - self.last) * 1e3 if self.last else float("nan")
        self.last = began
        for frame_host, frame_device in zip(self.host, self.device):
            frame_device.copy_(frame_host, non_blocking=True)
            x = frame_device.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
            x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            x.sub_(self.mean).div_(self.std)
        torch.cuda.synchronize()
        self.bursts += 1
        return (time.perf_counter() - began) * 1e6, gap

    def state(self):
        return [self.bursts, [time.thread_time() - self.cpu_base]]


def main():
    args = parse_args()
    parent = die_with_parent()
    args.out.mkdir(parents=True, exist_ok=True)
    args.stop = args.stop or (args.out / "stop")
    for name in ("stop", "ready"):
        (args.out / name).unlink(missing_ok=True)
    began = time.perf_counter()
    load = Children(args) if args.type in ("cpu", "mem") else Camera(args)
    bursts, gaps = [], []   # camera: the duration of each burst, us, and the ms from the one before it
    if args.type == "camera":
        load.burst()   # the first burst untimed: the kernels are compiled and the memory mapped
        load.bursts = 0
    else:             # every process on its CPU before the load is called ready
        for _ in range(40):
            dead = load.dead()
            if dead or all(cpu > 0.1 for cpu in load.state()[1]):
                break
            time.sleep(0.25)
        if dead or any(cpu <= 0.1 for cpu in load.state()[1]):
            sys.exit(f"the load's processes did not start: exit codes {dead}, CPU time {load.state()[1]}")
    settings = {k: str(v) for k, v in vars(args).items() if k not in ("stop", "out")}
    settings["rounds"] = ROUND if args.type == "cpu" else None
    (args.out / "interf_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    (args.out / "ready").write_text(f"{time.perf_counter():.6f}\n")
    print(f"interference {args.type} ready after {time.perf_counter() - began:.1f} s: {settings}", flush=True)
    last_work, last_cpu = load.state()
    last_cpu_sum = sum(last_cpu)
    last_log = time.perf_counter()
    next_log = last_log + 1.0
    next_burst = time.perf_counter_ns() + load.period_ns if args.type == "camera" else 0
    rows, died = 0, None   # died: the processes that ended before the stop file, if one does
    with open(args.out / "interf.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t_s", "seconds", "work", "work_per_s", "cpu_s", "note"])
        while not args.stop.exists() and os.getppid() == parent and \
                (not args.seconds or time.perf_counter() - began < args.seconds):
            if args.type == "camera":
                now = time.perf_counter_ns()
                if now < next_burst:
                    time.sleep((next_burst - now) / 1e9)
                took, gap = load.burst()
                bursts.append(took)
                gaps.append(gap)
                if time.perf_counter_ns() > next_burst:   # a burst that overran its release: the next is not piled on it
                    next_burst = time.perf_counter_ns()
                next_burst += load.period_ns
            else:
                time.sleep(0.05)
                if not args.stop.exists() and load.dead():   # a process ended while the load should run: the load
                    died = load.dead()                       # is not what the window is named for; it ends, and says so
                    break
            now = time.perf_counter()
            if now < next_log:
                continue
            work, cpus = load.state()
            seconds = now - last_log
            note = (f"burst us median {statistics.median(bursts):.0f} max {max(bursts):.0f}; gap ms max "
                    f"{max(gaps):.1f}" if bursts else
                    f"per process min {min(a - b for a, b in zip(cpus, last_cpu)):.2f} max "
                    f"{max(a - b for a, b in zip(cpus, last_cpu)):.2f} s" if cpus else "")
            writer.writerow([f"{now - began:.3f}", f"{seconds:.3f}", work - last_work, f"{(work - last_work) / seconds:.3g}",
                             f"{sum(cpus) - last_cpu_sum:.3f}", note])
            f.flush()
            bursts.clear()
            gaps.clear()
            last_work, last_cpu, last_cpu_sum, last_log, next_log = work, cpus, sum(cpus), now, now + 1.0
            rows += 1
    ended = args.stop.exists()
    dead = died if died is not None else []   # after the stop file a process may end well: that is not a loss
    work, cpus = load.state()
    (args.out / "stop").touch()
    for process in getattr(load, "processes", []):
        process.join(timeout=5)
        if process.is_alive():
            process.terminate()
    summary = {"type": args.type, "seconds": round(time.perf_counter() - began, 2),
               "ended_by": "a lost process" if died is not None else "stop file" if ended else "the time limit",
               "work": work, "cpu_s": round(sum(cpus), 3), "cpu_s_per_process": [round(c, 3) for c in cpus],
               "rows": rows, "whole": not dead, "ended_processes": dead}
    (args.out / "interf_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"interference {args.type} ended after {summary['seconds']} s by {summary['ended_by']}: {summary}", flush=True)
    if dead:
        sys.exit(1)


if __name__ == "__main__":
    main()
