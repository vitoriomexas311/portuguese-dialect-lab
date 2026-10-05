"""Tiny Metal arithmetic availability check, not a speech/model benchmark."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import mlx.core as mx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve prior probe evidence")
    started = time.monotonic()
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError("This probe requires an actual MLX GPU default device")
    x = mx.ones((64, 64), dtype=mx.float32)
    product = x @ x
    mx.eval(product)
    total = float(mx.sum(product).item())
    assert total == 262144.0
    result = {"status": "passed", "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "default_device": str(mx.default_device()), "metal_available": mx.metal.is_available(),
              "operation": "64x64 float32 ones matrix product, followed by exact sum check",
              "observed_sum": total, "elapsed_seconds": time.monotonic()-started,
              "macOS": platform.mac_ver()[0], "architecture": platform.machine(),
              "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "packages": {name: importlib.metadata.version(name) for name in ("mlx", "mlx-metal", "mlx-qwen3-asr", "numpy")},
              "scope": "Tiny arithmetic availability only: no speech model loaded, no audio read, no ASR/dialect/translation quality or model throughput measured"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
