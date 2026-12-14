"""The fair high-offload decode: strata-q4-lite stopped in a DSH-idle
window, so the engine sees the card's real free VRAM at load and the
resident tier is non-empty. One fresh-engine run on the real pack,
2048-token prompt, the same deadlines as every other record."""

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import exit_probe

RECORD = Path(r"C:\Users\Silva\.capy\work\fair_decode_record.json")
STRATA_PID = 34088


def vram_free_mib():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    ).stdout.strip().splitlines()
    return int(out[0])


def log(message):
    print(f"[fair-decode] {message}", flush=True)


def main():
    before = vram_free_mib()
    log(f"vram_free before stop: {before} MiB")
    stopped = subprocess.run(
        ["taskkill", "/PID", str(STRATA_PID), "/F"],
        capture_output=True, text=True,
    )
    log(f"taskkill exit {stopped.returncode}: {stopped.stdout.strip()} {stopped.stderr.strip()}")
    time.sleep(5)
    after = vram_free_mib()
    log(f"vram_free after stop: {after} MiB")

    record = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
        "dsh_idle_note": (
            "launch-compact-long.server.log quiet for 95 minutes "
            "(last write 09:00:01Z, this run 10:35Z); no timer-based "
            "watchdog restarts strata-q4-lite -- DSH's orchestrator "
            "brings it back on demand"
        ),
        "vram_free_before_stop_mib": before,
        "vram_free_after_stop_mib": after,
        "strata_pid": STRATA_PID,
        "runs": [],
    }

    runs = []
    for index in (1, 2):
        run = exit_probe.run_gen(
            exit_probe.ORIGINAL_DIR / exit_probe.SHARDS[0],
            [], f"fair-high-offload-{index}",
        )
        if "error" in run:
            log(f"run {index} errored ({run['error']}); retrying once")
            run = exit_probe.run_gen(
                exit_probe.ORIGINAL_DIR / exit_probe.SHARDS[0],
                [], f"fair-high-offload-{index}-retry",
            )
        runs.append(run)
        record["runs"] = runs
        RECORD.write_text(json.dumps(record, indent=2))
        log(f"interim record written (run {index})")

    good = [r for r in runs if "ttft_ms" in r and "error" not in r]
    if good:
        record["decode_tok_s"] = [r.get("decode_tok_s") for r in good]
        record["expert_cache_hit_rate"] = [r.get("expert_cache_hit_rate") for r in good]
        record["layers_offloaded"] = [
            round(r["experts_total"] * r["expert_cache_hit_rate"])
            for r in good if r.get("expert_cache_hit_rate")
        ]
    record["runs"] = runs
    RECORD.write_text(json.dumps(record, indent=2))
    log(f"record written: {RECORD}")


if __name__ == "__main__":
    main()
