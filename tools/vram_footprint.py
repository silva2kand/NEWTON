"""What does a probe engine actually hold on the card, and what does it
release when it exits? Sampling nvidia-smi through one full run, with the
engine's every raw stdout line captured, so the layer/cache fields the
harness would need are visible if the engine emits them."""

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import exit_probe

RECORD = Path(r"C:\Users\Silva\.capy\work\vram_footprint_record.json")


def gpu():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    ).stdout.strip().splitlines()[0]
    used, free = out.split(",")
    return int(used), int(free)


def main():
    before = gpu()
    samples = []
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            try:
                used, free = gpu()
                samples.append({"t": round(time.time() - t0, 1), "used_mib": used, "free_mib": free})
            except Exception:
                pass
            stop.wait(1.5)

    t0 = time.time()
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()

    raw_lines = []
    process, lines = exit_probe.spawn_engine(exit_probe.ORIGINAL_DIR / exit_probe.SHARDS[0], [])
    deadline = time.time() + exit_probe.READY_SECS
    stderr_tail = ""
    try:
        while True:
            line, stderr_tail = exit_probe.read_out_line(lines, deadline, stderr_tail)
            if line is None:
                break
            if line:
                raw_lines.append(line)
            if line and line.startswith("READY"):
                break
        process.stdin.write("VRAM 512\n")
        process.stdin.flush()
        ids = ",".join(str(5000 + (i % 40000)) for i in range(exit_probe.PROMPT_TOKENS))
        process.stdin.write(f"GEN {exit_probe.MAX_NEW} temperature=0.7 {ids}\n")
        process.stdin.flush()
        gen_deadline = time.time() + 600
        while True:
            line, stderr_tail = exit_probe.read_out_line(lines, gen_deadline, stderr_tail)
            if line is None:
                break
            if line:
                raw_lines.append(line)
            if line and line.startswith("DONE"):
                break
    finally:
        try:
            process.stdin.write("QUIT\n")
            process.stdin.flush()
            process.wait(timeout=15)
        except Exception:
            process.kill()
    exited = time.time()
    time.sleep(3)
    stop.set()
    thread.join(timeout=5)
    after = gpu()

    interesting = [line for line in raw_lines
                   if not line.startswith(("T ", "PP ", "RESUME"))]
    record = {
        "gpu_before": {"used_mib": before[0], "free_mib": before[1]},
        "gpu_after_exit": {"used_mib": after[0], "free_mib": after[1]},
        "peak_used_mib": max(s["used_mib"] for s in samples) if samples else None,
        "peak_free_low_mib": min(s["free_mib"] for s in samples) if samples else None,
        "samples": samples,
        "raw_non_token_lines": interesting,
        "stderr_tail": stderr_tail[-800:],
        "run_seconds": round(exited - t0, 1),
    }
    RECORD.write_text(json.dumps(record, indent=2))
    print("before", record["gpu_before"], "after", record["gpu_after_exit"],
          "peak used", record["peak_used_mib"], "min free", record["peak_free_low_mib"])
    for line in interesting:
        print("LINE:", line[:220])


if __name__ == "__main__":
    main()
