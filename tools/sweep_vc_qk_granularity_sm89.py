"""Screen INT8 Q/K scale granularity with fixed piecewise ExpCast and channelwise V."""

import argparse
import json
import math

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmark_sageattention_sm89 import parse_shape
from diagnose_vc_attention_sm89_accuracy import approximate_weights, simulated_quant


@torch.inference_mode()
def screen(
    heads, length, seed, *, online_tile_ablation=False, probability_shift_ablation=False
):
    shape = (1, heads, length, 128)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q, k, v = [
        torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=gen)
        for _ in range(3)
    ]
    indices = torch.linspace(0, length - 1, min(length, 128), device=q.device).long()
    with sdpa_kernel(SDPBackend.MATH):
        ref = F.scaled_dot_product_attention(
            q.index_select(2, indices).float(), k.float(), v.float()
        )[0]
    routes = {
        "tile_q_tile_k": (0, 0),
        "token_q_tile_k": (1, 0),
        "tile_q_token_k": (0, 1),
        "token_q_token_k": (1, 1),
        "unquantized_qk": (2, 2),
    }
    if online_tile_ablation:
        routes = {f"online_{tile}": (1, 1) for tile in (32, 64, 128)}
    if probability_shift_ablation:
        routes = {f"shift_{shift}": (1, 1) for shift in (0, 4, 5, 6, 7)}
        routes.update({"expcast_small_bias": (1, 1), "expcast_small_tail": (1, 1)})
    sums = torch.zeros(len(routes), device=q.device, dtype=torch.float64)
    for h in range(heads):

        def quant_options(t):
            rows = F.pad(t[0, h].float(), (0, 0, 0, -length % 32))
            tiles = rows.view(-1, 32, 128)
            return (
                simulated_quant(tiles, (-2, -1), int8=True).flatten(0, 1),
                simulated_quant(rows, -1, int8=True),
                rows,
            )

        qs, ks = quant_options(q), quant_options(k)
        vv = simulated_quant(v[0, h].float(), 0)
        shared_scores = (
            (qs[1][indices] @ ks[1].T) * 128**-0.5
            if online_tile_ablation or probability_shift_ablation
            else None
        )
        for i, (route, (q_mode, k_mode)) in enumerate(routes.items()):
            online_tile = (
                int(route.removeprefix("online_")) if online_tile_ablation else 32
            )
            scores = (
                shared_scores
                if shared_scores is not None
                else (qs[q_mode][indices] @ ks[k_mode].T) * 128**-0.5
            )
            scores = F.pad(
                scores[:, :length], (0, -length % online_tile), value=-torch.inf
            )
            result = (
                approximate_weights(
                    scores,
                    length,
                    route if route.startswith("expcast_") else "expcast_piecewise",
                    tile_size=online_tile,
                    probability_shift=int(route.removeprefix("shift_"))
                    if route.startswith("shift_")
                    else 0,
                )
                @ vv
            )
            error = result.bfloat16().float() - ref[h]
            sums[i] += error.square().sum(dtype=torch.float64)
    norm = ref.square().sum(dtype=torch.float64).item()
    relative_l2 = {
        k: math.sqrt(s / norm) for k, s in zip(routes, sums.tolist(), strict=True)
    }
    if not all(map(math.isfinite, relative_l2.values())):
        raise RuntimeError(f"Nonfinite simulated error for {shape}, seed {seed}")
    return {"shape": shape, "seed": seed, "relative_l2": relative_l2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=parse_shape, required=True, action="append")
    parser.add_argument("--seed", type=int, required=True, action="append")
    ablation = parser.add_mutually_exclusive_group()
    ablation.add_argument("--online-tile-ablation", action="store_true")
    ablation.add_argument("--probability-shift-ablation", action="store_true")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    results = [
        screen(
            h,
            s,
            seed,
            online_tile_ablation=args.online_tile_ablation,
            probability_shift_ablation=args.probability_shift_ablation,
        )
        for seed in args.seed
        for h, s in args.shape
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
