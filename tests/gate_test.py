# Isolated test of the timed start gate (2026-12-09): fresh waiting streams every iteration, as pair_run does.
# Usage: gate_test.py [library]
import pathlib, sys, time
import torch
sys.path.insert(0, "/home/lyl/CoOverlap/pi05")
from partition import StartGate
lib = sys.argv[1] if len(sys.argv) > 1 else "/home/lyl/CoOverlap/build/libsmid_witness.so"
gate = StartGate(lib)
x = torch.randn(2048, 2048, device="cuda"); y = x @ x; torch.cuda.synchronize()
print("library", pathlib.Path(lib).name, "delay_ns", gate.delay_ns, flush=True)
for it in range(5):
    a, b = torch.cuda.Stream(), torch.cuda.Stream()
    t_arm = time.perf_counter()
    gate.arm([a, b])
    st1, st2, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(4))
    with torch.cuda.stream(a):
        st1.record(a); y = x @ x; e1.record(a)
    with torch.cuda.stream(b):
        st2.record(b); w = x @ x; e2.record(b)
    torch.cuda.synchronize()
    go = gate.go
    print(f"iteration {it}: arm->done {(time.perf_counter() - t_arm) * 1e3:6.1f} ms wall; s1 picked up "
          f"{go.elapsed_time(st1):6.3f} ms after go, s2 {go.elapsed_time(st2):6.3f}; done {go.elapsed_time(e1):.2f} / "
          f"{go.elapsed_time(e2):.2f}", flush=True)
t0 = time.perf_counter()
gate.arm([])
torch.cuda.synchronize()
print(f"armed with nothing waiting: {(time.perf_counter() - t0) * 1e3:.1f} ms wall (the gate's own bound)", flush=True)
print("gate test ok", flush=True)
