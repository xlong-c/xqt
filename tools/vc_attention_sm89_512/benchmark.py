"""Probe sampled K channel centering without a dedicated preparation launch."""
import argparse
import json
from pathlib import Path
from statistics import median
import shutil
import subprocess
import sys
from time import perf_counter_ns

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.cpp_extension import load

from sampled_prepare import pack_one

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
sys.path.insert(0, str(RUN.parent))
from benchmark_xqt_sage_attention_sm89 import load_reference, sha256
from grouped_prepare import pack_one as original_pack


def build_local(sage_root):
    cache = ROOT / 'build/xqt-vc-attention/reproduce-512'
    cache.mkdir(parents=True, exist_ok=True)
    shutil.copytree(sage_root / 'csrc', cache / 'csrc', dirs_exist_ok=True)
    subprocess.run(['git', 'apply', '--unidiff-zero', '--directory', str(cache.relative_to(ROOT)),
                    str(RUN / 'expcast_sm89.patch')], cwd=ROOT, check=True)
    source = cache / 'csrc/qattn/expcast_probe.cu'
    shutil.copyfile(RUN / source.name, source)
    return load(name='xqt_vc_attention_sm89_512_probe', sources=[str(source)],
                build_directory=str(cache), extra_cflags=['-O3', '-std=c++20'],
                extra_cuda_cflags=['-O3', '-std=c++20', '--use_fast_math', '-lineinfo',
                                   '-U__CUDA_NO_HALF_OPERATORS__', '-U__CUDA_NO_HALF_CONVERSIONS__'])


def math_reference(q, k, v):
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(q.float(), k.float(), v.float())


def elapsed(fn, n):
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    cpu_start = perf_counter_ns()
    for _ in range(n):
        fn()
    submit = (perf_counter_ns() - cpu_start) / (1000 * n)
    end.record()
    end.synchronize()
    return 1000 * start.elapsed_time(end) / n, submit


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = fn()
    return graph, out


@torch.inference_mode()
def benchmark(probe, sage, seed, amplitude):
    rng = torch.Generator(device='cuda').manual_seed(seed)
    q, k, v = [torch.randn((1, 8, 512, 128), device='cuda', dtype=torch.bfloat16, generator=rng)
               for _ in range(3)]
    direction = torch.linspace(-1, 1, 128, dtype=torch.float32, device='cuda')
    k.copy_(k + amplitude * direction)
    def pack(samples):
        return pack_one(q, k, v, 64, 16, 8, 2, key_tile=128, q_per_cta=16, center_samples=samples)

    def vc(samples=0):
        buffers = pack(samples)
        probe.forward(*buffers, 30, 1, False)
        return buffers[3]

    def flash():
        return F.scaled_dot_product_attention(q, k, v)

    buffers = pack(0)
    original = original_pack(q, k, v, 64, 16, 8, 2, key_tile=128, q_per_cta=16)
    # Outputs have not been computed yet. Compare all prepared tensors.
    for i in (0, 1, 2, 4, 5, 6, 7):
        assert torch.equal(buffers[i].view(torch.uint8), original[i].view(torch.uint8))
    probe.forward(*buffers, 30, 0, True)
    reference = math_reference(q, k, v)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        routes = {'flash': flash, 'center_0': vc, 'center_8': lambda: vc(8), 'center_16': lambda: vc(16)}
        outs = {name: op() for name, op in routes.items()}
        outs['sage'] = sage.sageattn(q, k, v)
        accuracy = {name: ((out.float() - reference).norm() / reference.norm()).item()
                    for name, out in outs.items()}
        graphs = {}
        for name, op in routes.items():
            graph, out = capture(op)
            graph.replay()
            assert torch.equal(out, outs[name]), name
            graphs[name] = (graph, out)
        saved_k = k.clone()
        k.copy_(k + 0.25 * direction)
        for name, (graph, out) in graphs.items():
            graph.replay()
            assert torch.equal(out, routes[name]()), name
        k.copy_(saved_k)
        times = {name: [] for name in graphs}
        names = list(graphs)
        for turn in range(15):
            start = turn % len(names)
            for name in names[start:] + names[:start]:
                times[name].append(elapsed(graphs[name][0].replay, 400))
    return {'seed': seed, 'key_offset_amplitude': amplitude, 'relative_l2': accuracy, 'rounds': times,
            'graph_median_us': {name: median(e[0] for e in values) for name, values in times.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--amplitude', type=float, required=True)
    parser.add_argument('--sage-root', type=Path,
                        default=ROOT / 'build/xqt-sageattention/upstream-v2.2.0')
    args = parser.parse_args()
    sage_root = args.sage_root.resolve(strict=True)
    sage, upstream = load_reference(sage_root)
    probe = build_local(sage_root)
    data = benchmark(probe, sage, args.seed, args.amplitude)
    data.update(upstream=upstream, binary_sha256=sha256(Path(probe.__file__)),
                packing_sha256=sha256(RUN / 'sampled_prepare.py'))
    print(json.dumps(data, indent=2))


if __name__ == '__main__':
    main()
