# Does a stream that waits on a not-yet-recorded event block until the event is recorded? (2026-12-09)
# Prints GPU timestamps relative to the late record: >= 0 means the streams did wait.
import sys, time
import torch
x = torch.randn(2048, 2048, device="cuda"); y = x @ x; torch.cuda.synchronize()
for it in range(4):
    s1, s2, g = torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.Stream()
    go = torch.cuda.Event(enable_timing=True)
    s1.wait_event(go)
    s2.wait_event(go)
    st1, st2, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(4))
    with torch.cuda.stream(s1):
        st1.record(s1); y = x @ x; e1.record(s1)
    with torch.cuda.stream(s2):
        st2.record(s2); w = x @ x; e2.record(s2)
    time.sleep(0.3)   # the work is enqueued; the event is recorded only now
    go.record(g)
    torch.cuda.synchronize()
    print(f"iteration {it}: s1 picked up {go.elapsed_time(st1):7.3f} ms after the record, done {go.elapsed_time(e1):7.3f}; "
          f"s2 picked up {go.elapsed_time(st2):7.3f}, done {go.elapsed_time(e2):7.3f}", flush=True)
print("wait_event test ok", flush=True)
