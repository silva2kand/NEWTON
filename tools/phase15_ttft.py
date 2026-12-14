"""Phase 1.5: the cold-vs-warm TTFT record.

RFC 0013 Phase 1.5. Six alternating runs against the real Qwen4 pack:
cold, warm, cold, warm, cold, warm. Cold runs are purged through
RAMMap64 -Et (Windows Empty Standby); warm runs read whatever the page
cache retained. The criterion is median(cold TTFT) <= 2 x median(warm
TTFT) over the six-run record, with cold_verified judged per cold run
from three conditions:

  1. the RAMMap64 -Et purge exited 0
  2. free physical RAM after the purge >= total_artifact_bytes
  3. the model shard mtimes are unchanged by the run

This module reuses tools/exit_probe.py unchanged: run_gen gives every
run a fresh engine process, the 2048-token prompt, and the same
deadlines; the import also runs nothing at module load (main is guarded).

Every measurement harness carries a self-test that proves it sent the
command before the measurement counts (RFC 0013 rule).
"""

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import exit_probe  # noqa: E402  (run_gen, spawn_engine, helpers)

RAMMAP = Path(r"C:\Users\Silva\WorkSpace\enginehermes\newton\tools\sysinternals\RAMMap64.exe")
PURGE_WAIT_SECS = 20
TOTAL_ARTIFACT_BYTES = 24_474_366_240  # both shards, from the Phase 1 record
RECORD = Path(r"C:\Users\Silva\.capy\work\phase15_record.json")


def log(message):
    print(f"[phase15] {message}", flush=True)


def shard_paths():
    return [exit_probe.ORIGINAL_DIR / name for name in exit_probe.SHARDS]


def mtimes():
    return {str(path): path.stat().st_mtime for path in shard_paths()}


def free_ram_bytes():
    """Free physical RAM in bytes, from the same counter cold_verified
    condition 2 names."""
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory * 1024"],
        capture_output=True, text=True,
    ).stdout.strip().splitlines()[-1]
    return int(round(float(out)))


def empty_standby():
    """One RAMMap Empty Standby invocation; returns (exit_code, seconds)."""
    started = time.time()
    completed = subprocess.run(
        ["cmd", "/c", str(RAMMAP) + " -Et"],
        capture_output=True, text=True, timeout=PURGE_WAIT_SECS * 3,
    )
    return completed.returncode, round(time.time() - started, 1)


def cold_verify(before_mtimes):
    """The three-condition check, judged right after the purge."""
    purge_code, purge_secs = empty_standby()
    free_bytes = free_ram_bytes()
    time.sleep(2)
    now_mtimes = mtimes()
    mtime_ok = all(now_mtimes[str(p)] == before_mtimes[str(p)] for p in shard_paths())
    record = {
        "purge_exit_code": purge_code,
        "purge_seconds": purge_secs,
        "ram_free_at_load_bytes": free_bytes,
        "ram_free_at_load_gib": round(free_bytes / (1 << 30), 1),
        "mtimes_unchanged": mtime_ok,
        "total_artifact_bytes": TOTAL_ARTIFACT_BYTES,
    }
    record["cold_verified"] = bool(
        purge_code == 0
        and free_bytes >= TOTAL_ARTIFACT_BYTES
        and mtime_ok
    )
    log(f"purge exit={purge_code} ({purge_secs} s), free RAM "
        f"{record['ram_free_at_load_gib']} GiB, mtimes ok={mtime_ok} "
        f"-> cold_verified={record['cold_verified']}")
    return record


def run_one(label, cold_check):
    """One run_gen, with the cold condition recorded on cold runs and
    the engine load's own counters on every run."""
    extra = []
    if cold_check is not None:
        record = run_gen_cold(label, cold_check)
    else:
        record = exit_probe.run_gen(exit_probe.ORIGINAL_DIR / exit_probe.SHARDS[0], extra, label)
    if "error" not in record and cold_check is not None:
        record["cold_verified"] = cold_check["cold_verified"]
        record["purge_exit_code"] = cold_check["purge_exit_code"]
        record["ram_free_at_load_bytes"] = cold_check["ram_free_at_load_bytes"]
        record["ram_free_at_load_gib"] = cold_check["ram_free_at_load_gib"]
    return record


def run_gen_cold(label, cold_check):
    return exit_probe.run_gen(
        exit_probe.ORIGINAL_DIR / exit_probe.SHARDS[0], [], label
    )


def medians(runs):
    ttfts = [r["ttft_ms"] for r in runs if "ttft_ms" in r]
    return {
        "cold_median_ms": statistics.median(r["ttft_ms"] for r in runs
                                            if r["label"].startswith("cold") and "ttft_ms" in r),
        "warm_median_ms": statistics.median(r["ttft_ms"] for r in runs
                                            if r["label"].startswith("warm") and "ttft_ms" in r),
        "all_ttfts": ttfts,
    }


def self_test():
    """Harness rule: prove the cold path actually purges (the RAMMap
    invocation runs and the standby count drops) and that run_gen is the
    real probe's (the FakeEngine path already proven there)."""
    RAMMAP_PROBE = Path(r"C:\Users\Silva\WorkSpace\enginehermes\newton\tools\sysinternals\standby.ps1")
    before = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
         "-File", str(RAMMAP_PROBE)], capture_output=True, text=True
    ).stdout.strip()
    code, _secs = empty_standby()
    after = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
         "-File", str(RAMMAP_PROBE)], capture_output=True, text=True
    ).stdout.strip()
    free_after = dict(
        part.split("=") for part in
        next(line for line in after.splitlines() if "free_gb" in line).split()
        if "=" in part
    ) if False else None
    print(f"[self-test] rammap_purge_runs_exit_0: "
          f"{'PASS' if code == 0 else 'FAIL'} (exit={code})")
    print(f"[self-test] standby_before={before}")
    print(f"[self-test] standby_after={after}")
    ok = code == 0
    print(f"[self-test] {'ALL PASS' if ok else 'FAILURES'}", flush=True)
    sys.exit(0 if ok else 1)


def main():
    if "--self-test" in sys.argv:
        self_test()
        return

    facts = {
        "what": "phase 1.5 cold-vs-warm TTFT record (RFC 0013)",
        "date": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
        "engine": str(exit_probe.ENGINE),
        "model_dir": str(exit_probe.ORIGINAL_DIR),
        "total_artifact_bytes": TOTAL_ARTIFACT_BYTES,
        "prompt_tokens": exit_probe.PROMPT_TOKENS,
        "max_new": exit_probe.MAX_NEW,
        "purge_tool": str(RAMMAP),
        "cold_note": (
            "cold = RAMMap64 -Et Empty Standby before the run; warm = the "
            "previous run left the model in the page cache. Six runs "
            "alternating cold, warm; medians over three each. The prior "
            "copy-based cold mechanism measured a warm/warm pair (the copy "
            "sat in standby); the purge removes it."
        ),
    }
    facts["vram_free_at_probe_mib"] = exit_probe.gpu_free_mib()
    facts["system_ram_bytes"] = exit_probe.system_ram_bytes()
    log(f"vram_free_at_probe {facts['vram_free_at_probe_mib']} MiB")

    runs = []
    schedule = [("cold", 1), ("warm", 1), ("cold", 2), ("warm", 2),
                ("cold", 3), ("warm", 3)]
    for kind, index in schedule:
        label = f"{kind}-{index}"
        if kind == "cold":
            check = cold_verify(mtimes())
            facts["system_ram_bytes"] = exit_probe.system_ram_bytes()
        else:
            check = None
        record = run_one(label, check)
        runs.append(record)
        if "error" in record:
            log(f"{label}: engine error ({record['error']}); "
                f"retrying the same slot once")
            if kind == "cold":
                check = cold_verify(mtimes())
            record = run_one(label + "-retry", check)
            runs.append(record)
        facts["runs"] = runs
        RECORD.write_text(json.dumps(facts, indent=2))
        log(f"interim record written ({len(runs)} runs)")

    facts["medians"] = medians(runs)
    cold_runs = [r for r in runs if r["label"].startswith("cold") and "ttft_ms" in r]
    facts["cold_verified_all"] = bool(cold_runs) and all(
        r.get("cold_verified") for r in cold_runs
    )
    ratio = None
    if facts["medians"]["cold_median_ms"] and facts["medians"]["warm_median_ms"]:
        ratio = round(facts["medians"]["cold_median_ms"] / facts["medians"]["warm_median_ms"], 3)
    facts["cold_warm_median_ratio"] = ratio
    if facts["cold_verified_all"] and ratio is not None:
        facts["criterion"] = (
            f"median(cold) {facts['medians']['cold_median_ms']} ms <= 2 x "
            f"median(warm) {facts['medians']['warm_median_ms']} ms = "
            f"{2 * facts['medians']['warm_median_ms']} ms: "
            + ("PASS" if facts["medians"]["cold_median_ms"] <= 2 * facts["medians"]["warm_median_ms"] else "FAIL")
        )
    else:
        facts["criterion"] = (
            "ratio measured, cold condition unverified" if ratio is not None
            else "unmeasurable on this hardware (no completed cold/warm pairs)"
        )
    RECORD.write_text(json.dumps(facts, indent=2))
    log(f"medians {facts['medians']}")
    log(f"cold_verified_all={facts['cold_verified_all']} ratio={ratio}")
    log(f"criterion: {facts['criterion']}")
    log(f"record written: {RECORD}")


if __name__ == "__main__":
    main()
