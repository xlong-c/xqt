"""Launch one pinned SM89 attention call for external Nsight Compute profiling."""

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

import torch

from benchmark_sageattention_sm89 import _PINNED, _SEED, parse_shape, sha256
from xqt.kernels.ops.attention import vc_attention


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=("sage", "vc"))
    parser.add_argument(
        "artifact", type=Path, help="Sage checkout or VC shared library"
    )
    parser.add_argument("--shape", type=parse_shape, default=(7, 73397))
    args = parser.parse_args()
    artifact = args.artifact.resolve(strict=True)
    if torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("Requires SM89")
    if args.route == "sage":
        git = ["git", "-C", str(artifact)]
        if (
            subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
            != _PINNED
        ):
            raise RuntimeError("Unexpected Sage revision")
        subprocess.run([*git, "diff", "--quiet", "HEAD", "--"], check=True)
        sys.path.insert(0, str(artifact))
        sage = importlib.import_module("sageattention")
        for suffix in ("_qattn_sm89", "_fused"):
            module = importlib.import_module(f"sageattention.{suffix}")
            binary = Path(module.__file__).resolve(strict=True)
            if not binary.is_relative_to(artifact):
                raise RuntimeError(f"Unexpected Sage binary origin: {binary}")
            print(f"{suffix} sha256={sha256(binary)}", flush=True)
    else:
        print(f"VC sha256={sha256(artifact)}", flush=True)
    heads, length = args.shape
    gen = torch.Generator(device="cuda").manual_seed(_SEED)
    with torch.inference_mode():
        q, k, v = [
            torch.randn(
                (1, heads, length, 128),
                device="cuda",
                dtype=torch.bfloat16,
                generator=gen,
            )
            for _ in range(3)
        ]
        torch.cuda.synchronize()
        out = (
            sage.sageattn(q, k, v)
            if args.route == "sage"
            else vc_attention(q, k, v, library=artifact)
        )
        if not torch.isfinite(out).all().item():
            raise RuntimeError("Nonfinite output")


if __name__ == "__main__":
    main()
