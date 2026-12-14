"""The clean paired experiment: same probe engine, same flags, same
prompt; the card state is the only variable.

  A. card free  -- strata's model evicted from the card (measured before
                   every run; if it has refaulted, the run is skipped)
  B. card held  -- strata's model loaded and resident before every run
                   (a one-token request to the launcher's API refaults it)

Per run: nvidia-smi peak used / min free, the engine's own VRAM guard
line (dxgi free, arena MiB), expert residency share with its basis, TTFT
and decode. The point is to test whether VRAM availability moves decode
at all, with the layer plan out of the picture (a probe run has no plan:
the engine places its own elastic expert cache).
"""

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import exit_probe

RECORD = Path(r"C:\Users\Silva\.capy\work\paired_card_experiment.json")
API = "http://127.0.0.1:18080/v1/chat/completions"


def gpu_used():
    line = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    ).stdout.strip().splitlines()[0]
    used, free = (int(p) for p in line.split(","))
    return used, free


def strata_resident():
    """Force strata's model back onto the card and wait until it is."""
    payload = json.dumps({
        "model": "qwen4-35b-a3b-compact",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 8,
    })
    subprocess.run(
        ["curl", "-s", "-m", "600", "-X", "POST", API,
         "-H", "Content-Type: application/json", "-d", payload],
        capture_output=True, text=True,
    )
    deadline = time.time() + 120
    while time.time() < deadline:
        used, free = gpu_used()
        if used > 11000:
            return used, free
        time.sleep(5)
    return gpu_used()


def log(message):
    print(f"[paired] {message}", flush=True)


def main():
    record = {
        "what": (
            "card free vs card held, same probe engine and flags; the "
            "engine's own VRAM guard line and nvidia-smi sampled per run"
        ),
        "date": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
        "runs": [],
    }

    schedule = [("free", 1), ("free", 2), ("free", 3),
                ("held", 1), ("held", 2), ("held", 3)]
    for kind, index in schedule:
        if kind == "held":
            used, free = strata_resident()
            log(f"held-{index}: strata resident, used={used} MiB free={free} MiB")
            if used < 11000:
                log(f"held-{index}: strata did not become resident; recorded as skipped")
                record["runs"].append({"label": f"held-{index}",
                                       "skipped": "strata not resident",
                                       "vram_used_before": used})
                continue
        else:
            used, free = gpu_used()
            log(f"free-{index}: card used={used} MiB free={free} MiB")

        run = exit_probe.run_gen(
            exit_probe.ORIGINAL_DIR / exit_probe.SHARDS[0], [],
            f"{kind}-{index}", collect_ids=True,
        )
        run["card_state"] = kind
        run["vram_used_before_mib"] = used
        run["vram_free_before_mib"] = free
        record["runs"].append(run)
        RECORD.write_text(json.dumps(record, indent=2))
        log(f"{kind}-{index}: decode {run.get('decode_tok_s')} tok/s, "
            f"residency {run.get('expert_residency_share')}, "
            f"arena {run.get('vram_arena_mib')} MiB, "
            f"peak used {run.get('vram_peak_used_mib')} MiB, "
            f"ttft {run.get('ttft_ms')} ms, err {run.get('error')}")

    good = [r for r in record["runs"] if r.get("decode_tok_s") and "error" not in r]
    for kind in ("free", "held"):
        values = [r["decode_tok_s"] for r in good if r["card_state"] == kind]
        if values:
            record.setdefault("summary", {})[kind] = {
                "decode_tok_s": values,
                "median": round(sorted(values)[len(values) // 2], 2) if len(values) % 2 else
                          round(sum(sorted(values)[len(values) // 2 - 1:len(values) // 2 + 1]) / 2, 2),
                "residency": [r.get("expert_residency_share") for r in good
                              if r["card_state"] == kind],
                "arena_mib": [r.get("vram_arena_mib") for r in good
                              if r["card_state"] == kind],
            }
    RECORD.write_text(json.dumps(record, indent=2))
    log(f"record written: {RECORD}")
    log(f"summary: {record.get('summary')}")


if __name__ == "__main__":
    main()
