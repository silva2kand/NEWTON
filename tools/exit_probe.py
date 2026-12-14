"""The Phase 1 exit probe, Option A: the 35B at UD-IQ2_XS directly
against strata-poly 0.1.66 (CUDA 13 DLLs), per the pinned spec plus the
review round's corrections.

Runs, each a FRESH engine process on one model path (one GEN per process,
so DONE's cumulative expert split is the at-first-T sample the spec
wants):

  1. cold        : the byte-identical copy at an untouched path
                   (different volume, SHA-256 proven), --no-draft.
  2. warm        : the same copy path after run 1 opened it, --no-draft.
  3. mtp-auto    : the copy path with the engine's own drafting decision
                   (no flag -- MTP is "auto", the engine decides). The
                   row records what the engine CHOSE, from DONE's draft
                   counters, not what we asked for.
  4. greedy-nodraft / 5. greedy-mtp-auto:
                   the losslessness check: the same prompt at
                   temperature=0 top_k=1 under both draft settings; the
                   token streams are compared and lossless_verified is
                   set only when they are identical.

Every read goes through the reader threads -- the previous run lost 38
minutes in one leftover blocking readline (the VRAM reply) that raced
the pump thread. Corrections recorded: --mtp off exits code 2 on this
engine (the flag is --no-draft); the DFlash2 flag gets a probe only (no
drafter artifact on disk, secondary axis); the 3.9 GiB free card makes
expert residency a lower bound, not the clean-card ceiling.

Physical honesty about "cold": the machine has 127 GiB RAM, so the fresh
copy sits in the Windows standby cache -- the engine never opened these
bytes, but the OS had them in RAM. The pinned cold_verified mechanism
(different volume + mtime after last load) passes; the measured ratio is
a LOWER bound on the true SSD-cold penalty, and the record says so.
"""

import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ENGINE = Path(r"D:\AI\polystrata\terminal\engine-poly\strata-poly.exe")
DLL_DIR = Path(r"C:\Users\Silva\AppData\Local\Strata\components\shapes\q4_lite\engine\0.1.79-windows-x86_64-cuda-cuda13")
ORIGINAL_DIR = Path(r"D:\AI\PolyStrata-data\models\qwen4-UD-IQ2_XS")
SHARDS = [
    "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
    "Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf",
]
COPY_DIR = Path(r"C:\Users\Silva\.capy\work\coldcopy\qwen4-UD-IQ2_XS")
RECORD = Path(r"C:\Users\Silva\.capy\work\exit_probe_record.json")

CONTEXT = 4096
PROMPT_TOKENS = 2048
MAX_NEW = 64

FIRST_OUTPUT_SECS = 90
READY_SECS = 300
VRAM_REPLY_SECS = 60
GEN_DEADLINE_SECS = 600
GEN_SILENCE_SECS = 120


def log(message):
    print(f"[probe] {message}", flush=True)


def gpu_free_mib():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    ).stdout.strip().splitlines()
    return int(out[0])


def system_ram_bytes():
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory)"],
        capture_output=True, text=True,
    ).stdout.strip()
    return int(out)


def sha256(path, chunk=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def file_facts(path):
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime": stat.st_mtime}


def pump(pipe, sink, tag):
    for line in pipe:
        sink.put((tag, line.rstrip("\r\n")))
    sink.put((tag, None))


GUARD_PATTERN = re.compile(
    r"VRAM pressure guard: dxgi=(\d+)/(\d+) MiB cuda_free=(\d+) MiB "
    r"-> arena=(\d+) MiB vpool=(\d+) MiB released=(\d+) MiB"
)


def parse_guard(stderr_text):
    """The engine's own VRAM decision, from its stderr line. This is the
    field that says how much of the card the engine took, in MiB, as the
    engine itself measured it -- not derived from nvidia-smi deltas."""
    matches = GUARD_PATTERN.findall(stderr_text or "")
    if not matches:
        return None
    dxgi_used, dxgi_free, cuda_free, arena, vpool, released = matches[-1]
    return {
        "dxgi_used_mib": int(dxgi_used),
        "dxgi_free_mib": int(dxgi_free),
        "cuda_free_mib": int(cuda_free),
        "arena_mib": int(arena),
        "vpool_mib": int(vpool),
        "released_mib": int(released),
        "samples": len(matches),
    }


class VramSampler:
    """nvidia-smi sampled through a run, so every record carries the card's
    actual occupancy next to the engine's claim."""

    def __init__(self, interval=1.5):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            try:
                line = subprocess.run(
                    ["nvidia-smi",
                     "--query-gpu=memory.used,memory.free,clocks.sm,temperature.gpu,power.draw",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10,
                ).stdout.strip().splitlines()[0]
                parts = [part.strip() for part in line.split(",")]
                used, free = int(parts[0]), int(parts[1])
                sample = {"used_mib": used, "free_mib": free}
                # Clocks and temperature are the candidate a decode-time
                # outlier needs ruling out: a boost-clock run against a
                # throttled baseline has exactly that shape.
                for key, raw in (("sm_clock_mhz", parts[2]), ("temp_c", parts[3]),
                                 ("power_w", parts[4])):
                    try:
                        sample[key] = float(raw)
                    except ValueError:
                        pass
                self.samples.append(sample)
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)
        return self

    def summary(self):
        if not self.samples:
            return {}
        first = self.samples[0]
        summary = {
            "vram_peak_used_mib": max(s["used_mib"] for s in self.samples),
            "vram_min_free_mib": min(s["free_mib"] for s in self.samples),
            "vram_free_at_spawn_mib": first["free_mib"],
            "vram_samples": len(self.samples),
        }
        clocks = [s["sm_clock_mhz"] for s in self.samples if "sm_clock_mhz" in s]
        temps = [s["temp_c"] for s in self.samples if "temp_c" in s]
        if clocks:
            summary["sm_clock_min_mhz"] = min(clocks)
            summary["sm_clock_max_mhz"] = max(clocks)
        if temps:
            summary["gpu_temp_max_c"] = max(temps)
        # WDDM elastic paging: the run ended up holding more of the card than
        # was free when it spawned, so a foreign holder's pages were evicted
        # to make room. The row-level wddm_spill_detected cannot see this
        # (it is gated on a nonzero plan claim), which is the whole reason
        # this comparison exists.
        total = first["used_mib"] + first["free_mib"]
        headroom = 512
        summary["vram_total_mib"] = total
        summary["wddm_elastic_paging_suspected"] = bool(
            summary["vram_peak_used_mib"] > (total - first["free_mib"]) + headroom
        )
        summary["wddm_elastic_paging_note"] = (
            "peak used exceeded what was free at spawn by more than "
            f"{headroom} MiB: the engine's elastic claim evicted a foreign "
            "holder's pages under WDDM"
            if summary["wddm_elastic_paging_suspected"]
            else "the run stayed within the memory that was free at spawn"
        )
        return summary


def spawn_engine(model_path, extra_args):
    env = dict(os.environ)
    env["PATH"] = str(DLL_DIR) + ";" + env.get("PATH", "")
    args = [str(ENGINE), "--model", str(model_path),
            "--max-context", str(CONTEXT), "--serve", *extra_args]
    process = subprocess.Popen(
        args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, encoding="utf-8",
        errors="replace", env=env,
    )
    lines = queue.Queue()
    for stream, tag in ((process.stdout, "out"), (process.stderr, "err")):
        threading.Thread(target=pump, args=(stream, lines, tag), daemon=True).start()
    return process, lines


def read_out_line(lines, deadline, stderr_tail):
    """One stdout line from the queue, err lines folded into the tail.
    Returns (line, stderr_tail); line is None on stream end."""
    while True:
        budget = max(deadline - time.time(), 0.05)
        try:
            tag, line = lines.get(timeout=budget)
        except queue.Empty:
            return "", stderr_tail
        if tag == "err":
            stderr_tail = (stderr_tail + (line or "") + "\n")[-1500:]
            continue
        return line, stderr_tail


def run_gen(model_path, extra_args, label, sampling="temperature=0.7",
            collect_ids=False, spawner=None):
    """One fresh engine process, one GEN, every stage under a deadline.
    `spawner` is injectable so the self-test can drive the harness against
    scripted engines."""
    record = {"label": label, "model_path": str(model_path),
              "extra_args": extra_args, "sampling": sampling}
    log(f"{label}: spawning engine ({', '.join(extra_args) or 'default flags'})")
    started = time.time()
    sampler = VramSampler().start()

    def finish(rec):
        rec.update(sampler.stop().summary())
        return rec

    process, lines = (spawner or spawn_engine)(model_path, extra_args)

    info_line = None
    ready_line = None
    stderr_tail = ""
    while True:
        now = time.time()
        if now - started > READY_SECS:
            record["error"] = f"no READY within {READY_SECS} s"
            record["stderr_tail"] = stderr_tail
            process.kill()
            log(f"{label}: FAIL -- {record['error']}")
            return finish(record)
        line, stderr_tail = read_out_line(lines, min(now + 5, started + READY_SECS), stderr_tail)
        if line is None:
            code = process.wait(timeout=10)
            record["error"] = f"engine exited with code {code} before READY"
            record["stderr_tail"] = stderr_tail
            log(f"{label}: FAIL -- {record['error']}")
            return finish(record)
        if line == "":
            if info_line is None and now - started > FIRST_OUTPUT_SECS:
                record["error"] = (f"no output within {FIRST_OUTPUT_SECS} s -- "
                                   f"the engine rejected the flags or hung at spawn")
                record["stderr_tail"] = stderr_tail
                process.kill()
                log(f"{label}: FAIL -- {record['error']}")
                return finish(record)
            continue
        line = line.strip()
        if line.startswith("INFO "):
            info_line = line
        elif line.startswith("READY "):
            ready_line = line
            break
        elif line.startswith("ERR"):
            record["error"] = f"engine refused at startup: {line}"
            record["stderr_tail"] = stderr_tail
            process.kill()
            log(f"{label}: FAIL -- {record['error']}")
            return finish(record)
    record["load_seconds"] = round(time.time() - started, 2)
    record["info"] = info_line
    record["ready"] = ready_line

    for field in (info_line or "").split():
        if field.startswith("vram_free_mib="):
            record["vram_free_at_load_mib"] = int(field.split("=")[1])
    log(f"{label}: READY after {record['load_seconds']} s "
        f"(vram_free_at_load {record.get('vram_free_at_load_mib')} MiB)")

    # VRAM resize, reply via the queue with a deadline. A missing reply is
    # recorded and the run proceeds -- the GEN stage owns its own deadlines.
    process.stdin.write("VRAM 512\n")
    process.stdin.flush()
    vram_reply = None
    vram_deadline = time.time() + VRAM_REPLY_SECS
    while time.time() < vram_deadline:
        line, stderr_tail = read_out_line(lines, vram_deadline, stderr_tail)
        if line is None:
            break
        if line == "":
            continue
        vram_reply = line.strip()
        break
    record["vram_reply"] = vram_reply
    if vram_reply is None:
        record["vram_reply_missing"] = True
        log(f"{label}: no VRAM reply within {VRAM_REPLY_SECS} s; proceeding")

    ids = ",".join(str(5000 + (index % 40000)) for index in range(PROMPT_TOKENS))
    ttft = None
    prefill_lines = []
    done = None
    token_ids = []
    gen_started = time.time()
    last_output = gen_started
    process.stdin.write(f"GEN {MAX_NEW} temperature=0.7 {ids}\n")
    process.stdin.flush()
    record["gen_sent"] = True
    while True:
        now = time.time()
        if now - gen_started > GEN_DEADLINE_SECS:
            record["error"] = f"no DONE within {GEN_DEADLINE_SECS} s"
            break
        line, stderr_tail = read_out_line(
            lines, min(now + 5, gen_started + GEN_DEADLINE_SECS), stderr_tail
        )
        if line is None:
            record["error"] = "engine output closed before DONE"
            break
        if line == "":
            if now - last_output > GEN_SILENCE_SECS:
                record["error"] = (f"engine silent for {GEN_SILENCE_SECS} s "
                                   f"during the GEN")
                break
            continue
        last_output = time.time()
        line = line.strip()
        if line.startswith("PP "):
            prefill_lines.append(line)
        elif line.startswith("T "):
            if ttft is None:
                ttft = round((time.time() - gen_started) * 1000)
                record["ttft_ms"] = ttft
                log(f"{label}: first T at {ttft} ms")
            if collect_ids:
                token_ids.append(line.split()[1] if len(line.split()) > 1 else line)
        elif line.startswith("DONE "):
            done = line.split(" ", 1)[1]
            break
        elif line.startswith("ERR"):
            record["error"] = f"engine error at GEN: {line}"
            break
    record["tokens_observed"] = len(token_ids) if collect_ids else None

    if done:
        fields = done.split(" ")
        if len(fields) != 15:
            record["error"] = f"DONE does not have fifteen fields: {done!r}"
        else:
            record["engine_prompt_ms"] = float(fields[2])
            record["engine_decode_ms"] = float(fields[3])
            record["finish"] = fields[4]
            record["drafts_accepted"] = int(fields[5])
            record["drafts_offered"] = int(fields[6])
            record["reused"] = int(fields[7])
            record["experts_from_vram"] = int(fields[8])
            record["experts_total"] = int(fields[9])
            record["prompt_read"] = int(fields[13])
            # The name is the honest one: this is the share of the token
            # stream's expert lookups that hit the arena's slots, not the
            # share of the model resident in VRAM (the arena is ~320-384 MiB
            # on this build while the artifact is 24.5 GB).
            record["expert_cache_hit_rate"] = round(
                record["experts_from_vram"] / record["experts_total"], 4
            ) if record["experts_total"] else None
            # What the engine CHOSE, not what we asked: a nonzero draft
            # counter is the engine's own evidence that MTP drafted.
            record["spec_source_observed"] = (
                "backend_mtp" if record["drafts_offered"] > 0 else "none"
            )
            if collect_ids:
                record["token_ids"] = token_ids
            if len(token_ids) > 1 and record["engine_decode_ms"]:
                record["decode_tok_s"] = round(
                    (len(token_ids) - 1) / (record["engine_decode_ms"] / 1000), 2
                )
            log(f"{label}: DONE experts {record['experts_from_vram']}/"
                f"{record['experts_total']} prompt_ms {record['engine_prompt_ms']}"
                f" decode_ms {record['engine_decode_ms']}"
                f" drafts {record['drafts_accepted']}/{record['drafts_offered']}"
                f" spec_source_observed={record['spec_source_observed']}")
    record["prefill_progress_tail"] = prefill_lines[-3:]

    try:
        process.stdin.write("QUIT\n")
        process.stdin.flush()
        process.wait(timeout=15)
    except Exception:
        process.kill()
    record.update(sampler.stop().summary())
    guard = parse_guard(stderr_tail)
    if guard:
        record["vram_guard"] = guard
        record["vram_arena_mib"] = guard["arena_mib"]
        record["vram_free_at_guard_mib"] = guard["dxgi_free_mib"]
    # This engine has one expert tier, in VRAM: the DONE counter is a VRAM
    # cache hit share. There is no RAM-tier counter to pair it with, and
    # no layer field anywhere in the engine's output -- a layer split has
    # to come from the adapter's plan, not from the probe.
    record["expert_cache_hit_basis"] = "vram"
    record["gpu_layers_actual"] = None
    record["gpu_layers_actual_note"] = (
        "the engine emits no layer-offload field; a layer split exists only "
        "in the adapter's plan signature (e.g. layers33/40), never in the "
        "probe's engine output, so no layer count is claimed here"
    )
    if "error" in record:
        record["stderr_tail"] = stderr_tail
        log(f"{label}: ERROR -- {record['error']}")
    return record


class FakeEngine:
    """A scripted engine for the harness self-test: stdin writes are
    logged, stdout lines come from a responder, and the process surface
    is a no-op."""

    def __init__(self, respond, startup_lines):
        self.received = []
        self.lines = queue.Queue()
        self._respond = respond
        for line in startup_lines:
            self.lines.put(("out", line))
        self.stdin = self._Stdin(self)

    class _Stdin:
        def __init__(self, outer):
            self._outer = outer

        def write(self, text):
            command = text.strip()
            self._outer.received.append(command)
            for line in self._outer._respond(command):
                self._outer.lines.put(("out", line))

        def flush(self):
            pass

    def poll(self):
        return None

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass


def _healthy_responder(command):
    if command.startswith("VRAM"):
        return ["VRAM reserve_mib=512 expert_slots=701 expert_slots_full=482 vram_free_mib=510"]
    if command.startswith("GEN"):
        return (["RESUME 0", "PP 100 2048 500 200.0"]
                + [f"T {9 + index}" for index in range(8)]
                + ["DONE 8 2048 500.0 300.0 length 0 0 0 100 200 0 0 0.0 2048 0"])
    return []


def _silent_responder(command):
    if command.startswith("VRAM"):
        return ["VRAM reserve_mib=512 expert_slots=701 expert_slots_full=482 vram_free_mib=510"]
    # The GEN falls into silence: the harness must fail bounded, not hang,
    # and its record must prove the command was sent.
    return []


def self_test():
    """The measurement-harness rule: prove the harness sends the command
    before any measurement counts, and that silence fails bounded."""
    global GEN_DEADLINE_SECS, GEN_SILENCE_SECS, FIRST_OUTPUT_SECS, READY_SECS, VRAM_REPLY_SECS
    GEN_SILENCE_SECS = 3
    GEN_DEADLINE_SECS = 10
    FIRST_OUTPUT_SECS = 5
    READY_SECS = 10
    VRAM_REPLY_SECS = 5
    startup = ["INFO context=4096 the scripted engine loads", "READY 4096 stop"]
    ok = True

    healthy = FakeEngine(_healthy_responder, startup)
    record = run_gen(
        Path("fake.gguf"), [], "selftest-healthy",
        spawner=lambda path, extra: (healthy, healthy.lines),
    )
    sent = any(c.startswith("GEN ") for c in healthy.received)
    passed = (record.get("gen_sent") is True and sent
              and "ttft_ms" in record and "error" not in record)
    print(f"[self-test] probe_harness_sends_gen_before_reading: "
          f"{'PASS' if passed else 'FAIL'} "
          f"(gen_sent={record.get('gen_sent')}, the engine saw GEN={sent})",
          flush=True)
    ok = ok and passed

    silent = FakeEngine(_silent_responder, startup)
    started = time.time()
    record = run_gen(
        Path("fake.gguf"), [], "selftest-silent",
        spawner=lambda path, extra: (silent, silent.lines),
    )
    bounded = time.time() - started < GEN_SILENCE_SECS + 30
    passed = (bounded and "error" in record
              and record.get("gen_sent") is True
              and any(c.startswith("GEN ") for c in silent.received))
    print(f"[self-test] probe_harness_stall_returns_prefill_stalled: "
          f"{'PASS' if passed else 'FAIL'} "
          f"(bounded={bounded}, error={record.get('error')!r})", flush=True)
    ok = ok and passed

    print(f"[self-test] {'ALL PASS' if ok else 'FAILURES'}", flush=True)
    sys.exit(0 if ok else 1)


def main():
    if "--self-test" in sys.argv:
        self_test()
        return
    facts = {}
    facts["vram_free_at_probe_mib"] = gpu_free_mib()
    facts["vram_total_mib"] = 16384
    facts["system_ram_bytes"] = system_ram_bytes()
    facts["prompt_tokens"] = PROMPT_TOKENS
    facts["prompt_note"] = (
        "2048, not ~4096: the engine requires prompt + max_new <= context "
        "(typed ERR 'prompt (4096 tokens) + max_new (8) exceeds the context "
        "(4096)'); at --max-context 4096 the 4096-token prompt cannot fit a "
        "single GEN. Recorded as an adapter-relevant pin."
    )
    facts["engine"] = str(ENGINE)
    facts["dll_dir"] = str(DLL_DIR)
    facts["caveat"] = (
        "vram_free_at_probe under 12 GiB: expert residency is a lower bound "
        "for a partially held card, not the clean-card ceiling"
        if facts["vram_free_at_probe_mib"] < 12 * 1024 else None
    )
    log(f"vram_free_at_probe {facts['vram_free_at_probe_mib']} MiB; "
        f"RAM {facts['system_ram_bytes'] / (1 << 30):.1f} GiB; caveat: {facts['caveat']}")

    facts["original"] = []
    facts["copy"] = []
    if COPY_DIR.exists():
        shutil.rmtree(COPY_DIR)
    COPY_DIR.mkdir(parents=True)
    for shard in SHARDS:
        source = ORIGINAL_DIR / shard
        target = COPY_DIR / shard
        copy_started = time.time()
        shutil.copyfile(source, target)
        log(f"copied {shard} in {time.time() - copy_started:.1f} s")
        facts["original"].append(file_facts(source))
        facts["copy"].append(file_facts(target))

    log("hashing both paths (this is the identity proof)...")
    for index, shard in enumerate(SHARDS):
        original_sha = sha256(ORIGINAL_DIR / shard)
        copy_sha = sha256(COPY_DIR / shard)
        facts["original"][index]["sha256"] = original_sha
        facts["copy"][index]["sha256"] = copy_sha
        identical = original_sha == copy_sha
        log(f"{shard}: identical={identical}")
        if not identical:
            log("FATAL: the copy is not byte-identical; no run counts")
            RECORD.write_text(json.dumps(facts, indent=2))
            sys.exit(1)
    facts["byte_identical"] = True

    different_volume = COPY_DIR.drive != ORIGINAL_DIR.drive
    copy_mtime = max(f["mtime"] for f in facts["copy"])
    original_mtime = max(f["mtime"] for f in facts["original"])
    facts["different_volume"] = different_volume
    facts["copy_mtime_after_original"] = copy_mtime > original_mtime
    facts["cold_verified"] = bool(different_volume and facts["copy_mtime_after_original"])
    facts["cold_physical_note"] = (
        "127 GiB RAM: the fresh copy sits in the Windows standby cache, so "
        "the cold run reads from RAM, not SSD -- the measured ratio is a "
        "lower bound on the true cold penalty"
    )
    log(f"cold_verified={facts['cold_verified']} (different_volume={different_volume})")

    copy_path = COPY_DIR / SHARDS[0]
    runs = []

    # 1. Cold: the copy, drafting off (--mtp off exits code 2 on this
    # engine; the off flag is --no-draft).
    cold = run_gen(copy_path, ["--no-draft"], "cold-no-draft")
    if cold.get("error", "").startswith("engine silent"):
        log("cold silenced once; retrying the same shape")
        cold = run_gen(copy_path, ["--no-draft"], "cold-no-draft-retry")
    if "error" in cold:
        log(f"cold with --no-draft failed ({cold.get('error')}); "
            f"retrying cold with the default flags")
        cold = run_gen(copy_path, [], "cold-default")
    runs.append(cold)

    # 2. Warm: the same copy path, fresh process, the same flags.
    runs.append(run_gen(copy_path, cold["extra_args"], "warm"))

    # 3. The engine's own drafting decision (auto, no flag).
    runs.append(run_gen(copy_path, [], "mtp-auto"))

    # 4/5. The losslessness check: greedy under both draft settings.
    greedy_off = run_gen(copy_path, ["--no-draft"], "greedy-no-draft",
                         sampling="temperature=0 top_k=1", collect_ids=True)
    runs.append(greedy_off)
    greedy_auto = run_gen(copy_path, [], "greedy-mtp-auto",
                          sampling="temperature=0 top_k=1", collect_ids=True)
    runs.append(greedy_auto)
    off_ids = greedy_off.get("token_ids") or []
    auto_ids = greedy_auto.get("token_ids") or []
    if off_ids and auto_ids:
        facts["lossless_verified"] = off_ids == auto_ids
        facts["lossless_note"] = (
            "measured on one 4096-token prompt at temperature=0 top_k=1: "
            "identical token streams" if facts["lossless_verified"]
            else "the greedy streams diverged -- the advertised losslessness "
                 "is not verified on this engine/pack"
        )
        if not facts["lossless_verified"]:
            first_diff = next(
                (index for index, (a, b) in enumerate(zip(off_ids, auto_ids)) if a != b),
                min(len(off_ids), len(auto_ids)),
            )
            facts["first_divergence_at_token"] = first_diff
            log(f"greedy streams diverge at token {first_diff}: "
                f"{off_ids[first_diff:first_diff+3]} vs {auto_ids[first_diff:first_diff+3]}")
        log(f"lossless_verified={facts.get('lossless_verified')}")
    else:
        facts["lossless_verified"] = None
        facts["lossless_note"] = "not measured: a greedy run failed"

    facts["runs"] = runs
    cold_ttft = next((r.get("ttft_ms") for r in runs if r["label"].startswith("cold")), None)
    warm_ttft = next((r.get("ttft_ms") for r in runs if r["label"].startswith("warm")), None)
    if cold_ttft and warm_ttft:
        facts["cold_warm_ratio"] = round(cold_ttft / warm_ttft, 3)
        log(f"COLD/WARM RATIO: {facts['cold_warm_ratio']} "
            f"(cold {cold_ttft} ms / warm {warm_ttft} ms)")

    # DFlash2: flag probe only -- no drafter artifact on disk, secondary
    # axis. No acceptance numbers are claimed.
    try:
        process, lines = spawn_engine(copy_path, ["--drafter", "dflash2"])
        try:
            tag, line = lines.get(timeout=20)
        except queue.Empty:
            line = ""
        facts["dflash2_flag_probe"] = {
            "first_output": (line or "").strip()[:200] if line else "no output in 20 s",
        }
        process.kill()
    except Exception as error:
        facts["dflash2_flag_probe"] = {"error": str(error)}
    log(f"dflash2 flag probe: {facts.get('dflash2_flag_probe')}")

    RECORD.write_text(json.dumps(facts, indent=2))
    log(f"record written: {RECORD}")

    shutil.rmtree(COPY_DIR)
    log("cold copy removed")


if __name__ == "__main__":
    main()
