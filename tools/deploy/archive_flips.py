"""The deploy's archive flips: two typed verdicts, written once.

Rerun-safe by construction:
  * The store refuses to rewrite an already-archived model's reason (the
    first decision stands byte-identical), so rerunning the deploy cannot
    rewrite the decision's timestamp or arithmetic.
  * The measured_at in each payload is FIXED, not now(): the script is the
    record's timestamp, and the server stores it verbatim.
  * The server finalizes the reason's arithmetic: weights_bytes is the
    artifact's actual size and usable_vram_bytes is card_total - headroom
    on a fresh probe, never the busy card's free reading. The numbers in
    this file are the claim; the stored reason carries the check's truth.

Usage: python tools\\deploy\\archive_flips.py [--base http://127.0.0.1:8422]
Exits 0 when both flips are in place (whether they happened now or on a
previous run), 1 when anything is off.
"""

import argparse
import json
import sys
import urllib.request

# Fixed, not now(): 2026-12-13T14:32:00Z, the moment this decision was
# written into the deploy script. Every rerun sends the same value.
FLIP_MEASURED_AT = 1_797_172_320

FLIPS = [
    {
        # Model 3: the IQ3_S quant of Qwen4-35B-A3B-Uncensored (id 3,
        # 19,568,091,840 bytes on disk = 18.22 GiB). The card's usable VRAM
        # is ~14.4 GiB (16 total minus the scheduler's 1.6 GiB headroom
        # rule). The server replaces both numbers with the check's own
        # arithmetic at write time.
        "match": {"name_contains": "Qwen4-35B-A3B-Uncensored", "quantization": "IQ3_S"},
        "label": "model 3 (IQ3_S, 18.2 GiB)",
        "reason": {
            "kind": "does_not_fit_hardware",
            "weights_bytes": 19_534_297_600,
            "usable_vram_bytes": 14_384_062_464,
            "measured_at": FLIP_MEASURED_AT,
        },
    },
    {
        # Model 1: the Hf test fixture (the model's name is "Hf"; its
        # quantization field is F16). It fits trivially; it must not answer
        # a production model list.
        "match": {"name_contains": "Hf"},
        "label": "model 1 (Hf fixture)",
        "reason": {"kind": "internal_fixture"},
    },
]


def matches(model, match):
    for key, value in match.items():
        if key == "name_contains":
            if value not in model.get("name", ""):
                return False
        elif model.get(key) != value:
            return False
    return True


def get_json(base, path):
    with urllib.request.urlopen(base + path, timeout=30) as response:
        return json.load(response)


def post_json(base, path, body):
    request = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8422")
    args = parser.parse_args()

    models = get_json(args.base, "/v1/newton/models")
    print(f"[flips] {len(models)} models registered", flush=True)

    for flip in FLIPS:
        candidates = [model for model in models if matches(model, flip["match"])]
        if len(candidates) != 1:
            print(
                f"[flips] FAIL: {flip['label']} matched "
                f"{len(candidates)} models with {flip['match']}: "
                f"{[m['name'] for m in candidates]}",
                flush=True,
            )
            return 1
        model = candidates[0]
        if model.get("archived"):
            print(
                f"[flips] {flip['label']} (id {model['id']}) is already "
                "archived; the first reason stands",
                flush=True,
            )
            continue
        result = post_json(
            args.base,
            f"/v1/newton/models/{model['id']}/archive",
            {"reason": flip["reason"]},
        )
        stored = result.get("reason", {})
        print(
            f"[flips] archived {flip['label']} (id {model['id']}, "
            f"{model['name']}): kind={stored.get('kind')} "
            f"weights_bytes={stored.get('weights_bytes')} "
            f"usable_vram_bytes={stored.get('usable_vram_bytes')} "
            f"measured_at={stored.get('measured_at')} "
            f"profiles_deactivated={result.get('profiles_deactivated')}",
            flush=True,
        )

    models = get_json(args.base, "/v1/newton/models")
    for flip in FLIPS:
        candidates = [model for model in models if matches(model, flip["match"])]
        if len(candidates) != 1 or not candidates[0].get("archived"):
            print(f"[flips] FAIL: {flip['label']} is not archived after the flip", flush=True)
            return 1
    print("[flips] both verdicts are in place", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
