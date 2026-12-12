"""Phase 0 perception sidecar.

A minimal CPU process that serves /embed for a pre-processed tensor. It is a
sibling of the llama.cpp backend: Newton owns the process, the port and the
claim. Production runs one process. The stop test passes `--test-worker` to add
one real child, so that test kills a tree, not one process.

Production loads a real Universal Brain Model checkpoint with the
`universal-brain` package:

    pip install torch universal-brain
    universal_brain.load_encoder("/path/to/checkpoint", device="eeg")

The path is a downloaded release folder (`config.json` + `model.safetensors`)
or a pretraining run checkpoint. The sidecar refuses to start without that
path and a license record. The record is JSON:

    { "revision": "...", "license": "CC BY-NC 4.0",
      "source_url": "...", "weights_sha256": "..." }

`weights_sha256` is optional and only for a single-file checkpoint.

The deterministic JSON projection is a test fixture. It needs `--spike` plus
`NEWTON_PERCEPTION_ALLOW_SPIKE=1`. Newton never sets that flag.
"""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

EMBED_DIM = 64
MODEL_DIM = {"xtiny": 128, "tiny": 192}


def fail(message: str) -> None:
    # The Rust parent reads the first stdout line. An ERROR line is a typed
    # start failure, not a crash with no text.
    print(f"ERROR: {message}", flush=True)
    raise SystemExit(2)


def read_json(path: str, label: str) -> dict:
    if not os.path.exists(path):
        raise ValueError(f"the {label} is missing: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"the {label} is not a JSON object: {path}")
    return data


def load_license(path: str, weights_path: str) -> dict:
    data = read_json(path, "license record")
    license_text = str(data.get("license", ""))
    if "cc by-nc" not in license_text.lower():
        raise ValueError(
            "the license record is not CC BY-NC; Newton does not load these weights"
        )
    if not str(data.get("revision", "")).strip():
        raise ValueError("the license record has no revision")
    if not str(data.get("source_url", "")).strip():
        raise ValueError("the license record has no source URL")
    expected = data.get("weights_sha256")
    if expected:
        if not os.path.isfile(weights_path):
            raise ValueError(
                "weights_sha256 needs a single weights file, not a checkpoint folder"
            )
        digest = hashlib.sha256()
        with open(weights_path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest().lower() != str(expected).lower():
            raise ValueError("the weights file does not match weights_sha256")
    return data


def spike_projection(seed: str, input_dim: int) -> list[list[float]]:
    """Test-only stand-in. It is never used without the spike gate."""
    rows = []
    for row in range(EMBED_DIM):
        digest = hashlib.sha256(f"{seed}:{row}".encode()).digest()
        values = []
        for column in range(input_dim):
            byte = digest[column % len(digest)]
            values.append((byte / 255.0) * 2.0 - 1.0)
        rows.append(values)
    return rows


class Encoder:
    def __init__(self, model: str, module, license_record: dict | None, device: str):
        self.model = model
        self.module = module
        self.mode = "spike" if module is None else "weights"
        self.license = license_record
        self.device = device
        self.dim = EMBED_DIM if module is None else MODEL_DIM[model]

    def embed(self, values, shape=None, positions=None) -> list[float]:
        if self.module is None:
            matrix = spike_projection(self.model, len(values))
            if len(values) != len(matrix[0]):
                raise ValueError("the spike tensor changed width")
            return [round(sum(a * b for a, b in zip(row, values)), 6) for row in matrix]

        import torch

        if shape is not None:
            expected = 1
            for dim in shape:
                expected *= int(dim)
            if expected != len(values):
                raise ValueError(
                    f"tensor has {len(values)} values, shape {shape} needs {expected}"
                )
            tensor = torch.tensor(values, dtype=torch.float32).reshape(*shape)
        else:
            tensor = torch.tensor(values, dtype=torch.float32).reshape(1, 1, -1)

        # The processor returns x as (windows, channels, samples) and
        # channel_positions as (windows, channels, features). The processor
        # expands a single position row to the window count; do the same.
        kwargs = {"x": tensor}
        if self.device != "fmri":
            if tensor.dim() != 3:
                raise ValueError("x must be (windows, channels, samples)")
            if not positions:
                raise ValueError(
                    f"channel_positions is required for the {self.device} input"
                )
            rows = torch.tensor(positions, dtype=torch.float32)
            if rows.dim() == 2:
                rows = rows.unsqueeze(0).expand(tensor.shape[0], -1, -1)
            if (
                rows.dim() != 3
                or rows.shape[0] != tensor.shape[0]
                or rows.shape[1] != tensor.shape[1]
            ):
                raise ValueError(
                    "channel_positions must be (channels, features) or "
                    "(windows, channels, features) that match x"
                )
            kwargs["channel_positions"] = rows
        with torch.no_grad():
            tokens = self.module(**kwargs)
        return tokens.mean(dim=1).reshape(-1).tolist()


class Handler(BaseHTTPRequestHandler):
    encoder: Encoder
    delay_ms: int

    def log_message(self, format, *args):  # noqa: A002 - stdlib signature
        pass

    def _send(self, status: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            payload = {
                "ok": True,
                "model": self.encoder.model,
                "mode": self.encoder.mode,
                "device": self.encoder.device,
                "dim": self.encoder.dim,
                "pid": os.getpid(),
            }
            if self.encoder.license:
                payload["license"] = {
                    "revision": self.encoder.license.get("revision"),
                    "license": self.encoder.license.get("license"),
                    "source_url": self.encoder.license.get("source_url"),
                }
            self._send(200, payload)
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/embed":
            self._send(404, {"error": "not found"})
            return
        length = int(self.headers.get("content-length", "0"))
        raw = self.rfile.read(length)
        try:
            request = json.loads(raw or b"{}")
            tensor = request.get("tensor")
            if not isinstance(tensor, list) or not tensor:
                raise ValueError("tensor must be a non-empty list of numbers")
            if self.delay_ms:
                time.sleep(self.delay_ms / 1000.0)
            embedding = self.encoder.embed(
                [float(value) for value in tensor],
                request.get("shape"),
                request.get("channel_positions"),
            )
        except Exception as error:  # noqa: BLE001 - reply with a typed error
            self._send(400, {"error": str(error)})
            return
        self._send(
            200,
            {
                "model": self.encoder.model,
                "mode": self.encoder.mode,
                "dim": len(embedding),
                "embedding": embedding,
            },
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["xtiny", "tiny"], required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--device", choices=["eeg", "meg", "ieeg", "fmri", "fnirs"], default="eeg"
    )
    parser.add_argument("--weights", default=None)
    parser.add_argument("--license", default=None)
    parser.add_argument("--embed-delay-ms", type=int, default=0)
    parser.add_argument(
        "--spike",
        action="store_true",
        help="test-only deterministic encoder; needs NEWTON_PERCEPTION_ALLOW_SPIKE=1",
    )
    parser.add_argument(
        "--test-worker",
        action="store_true",
        help="test-only: add one sleeping child so the stop test kills a tree",
    )
    args = parser.parse_args()

    if args.spike:
        if os.environ.get("NEWTON_PERCEPTION_ALLOW_SPIKE") != "1":
            fail("--spike is for tests only; set NEWTON_PERCEPTION_ALLOW_SPIKE=1")
        encoder = Encoder(args.model, None, None, args.device)
    elif args.test_worker:
        fail("--test-worker is for tests only; it needs --spike")
    else:
        if not args.weights:
            fail("--weights is required; it points to a UBM checkpoint")
        if not args.license:
            fail("--license is required; it is the CC BY-NC record for these weights")
        try:
            license_record = load_license(args.license, args.weights)
        except Exception as error:  # noqa: BLE001 - refuse before the load
            fail(str(error))
        if not os.path.exists(args.weights):
            fail(f"the UBM checkpoint is missing: {args.weights}")
        if os.path.isfile(args.weights) and args.weights.lower().endswith(".json"):
            fail(
                "the weights path is a JSON file, not a UBM checkpoint; "
                "the JSON projection is a test fixture only"
            )
        try:
            import torch  # noqa: F401 - the loader needs it at import time
        except ImportError as error:
            fail(
                "PyTorch is not installed; the UBM loader needs a CPU torch "
                f"({error}). Install it with 'pip install torch'."
            )
        try:
            from universal_brain import load_encoder
        except ImportError as error:
            fail(
                "the universal-brain package is not installed; install it with "
                f"'pip install universal-brain' ({error})."
            )
        try:
            module = load_encoder(args.weights, device=args.device)
        except Exception as error:  # noqa: BLE001 - the checkpoint is the user's
            fail(
                f"cannot load the UBM checkpoint at '{args.weights}': {error}"
            )
        encoder = Encoder(args.model, module, license_record, args.device)

    Handler.encoder = encoder
    Handler.delay_ms = args.embed_delay_ms

    # Production runs one process. Only the stop test adds a real child.
    worker = None
    if args.test_worker:
        worker = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(600)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    child_pid = worker.pid if worker is not None else 0

    def stop(_signum, _frame):
        try:
            if worker is not None:
                worker.kill()
        finally:
            os._exit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(
        f"READY pid={os.getpid()} child_pid={child_pid} port={args.port} model={args.model}",
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        if worker is not None:
            worker.kill()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
