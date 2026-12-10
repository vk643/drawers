"""One-layer B1/H4 FP32 routing and tied sparse delta microbenchmark."""
import argparse
import ctypes as C
import os
import hashlib
import json
import math
import platform
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

import torch

HERE = Path(__file__).resolve().parent
from drawers import Model

NS = (256, 1024, 4096, 16384, 65536, 1048576)
H = 4
K = 16
WIDTH = 32


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


def binary(z, pairs, bits):
    head = torch.arange(H, device=z.device)[:, None, None]
    u = z[head, pairs[..., 0]] - z[head, pairs[..., 1]]
    power = 2 ** torch.arange(bits - 1, -1, -1, device=z.device)
    home = ((u > 0) * power).sum(-1)
    small, j = u.abs().topk(2, largest=False)
    a, b = power[j].unbind(-1)
    ids = torch.stack((home, home ^ a, home ^ b, home ^ a ^ b), -1)
    ids = (ids + (1 << bits) * torch.arange(4, device=z.device)[:, None]).flatten(-2)
    a, b = small.unbind(-1)
    w = torch.stack((torch.zeros_like(a), -a, -b, -(a + b)), -1).softmax(-1).flatten(-2)
    return ids, w / w.norm(dim=-1, keepdim=True)


def product(factors, n):
    left, right = factors.unbind(0)
    lv, li = left.topk(K)
    rv, ri = right.topk(K)
    score, index = (lv[..., None] + rv[..., None, :]).flatten(-2).topk(K)
    ids = li.gather(-1, index // K)*n + ri.gather(-1, index % K)
    w = score.softmax(-1)
    return ids, w / w.norm(dim=-1, keepdim=True)


def sparse_delta(state, index, weights, v, beta):
    ids, w = index.flatten(), weights[..., None]
    old = state.index_select(0, ids).view(H, K, WIDTH)
    before = (old * w).sum(-2)
    new = old + w * (beta * (v - before))[:, None, :]
    state.index_copy_(0, ids, new.flatten(0, 1))
    return (new * w).sum(-2)


def compile_cpu(directory):
    source = HERE/"router.cc"
    out = directory / "router.so"
    mac = platform.system() == "Darwin"
    link_flag = "-dynamiclib" if mac else "-shared"
    flags = []
    if mac:
        sdk = os.environ.get("SDKROOT") or subprocess.check_output(
            ["xcrun", "--show-sdk-path"], text=True).strip()
        flags = ["-isysroot", sdk]
        libcxx = Path(sdk) / "usr/include/c++/v1"
        if (libcxx / "algorithm").is_file():
            flags.extend(("-isystem", str(libcxx)))
    subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17", "-ffp-contract=off",
                    "-fPIC", *flags, link_flag, str(source), "-o", str(out)], check=True)
    lib = C.CDLL(str(out))
    p = C.c_void_p
    lib.binary_select.argtypes = [p, p, C.c_int, C.c_int, p, p]
    lib.product_select.argtypes = [p, C.c_int, C.c_int, p, p]
    for f in (lib.binary_select, lib.product_select):
        f.restype = None
    return lib


def timed(functions, device, quick):
    warm, loops, repeats = (2, 4, 3) if quick else (20, 64, 9)
    samples = {key: [] for key in functions}
    for fn in functions.values():
        for i in range(warm):
            fn(i)
        sync(device)
    for rep in range(repeats):
        order = list(functions.items())
        if rep % 2:
            order.reverse()
        for key, fn in order:
            sync(device)
            start = time.perf_counter_ns()
            for i in range(loops):
                fn((rep*loops+i) % 256)
            sync(device)
            samples[key].append((time.perf_counter_ns()-start)/loops/1e3)
    return {key: {"median_us": statistics.median(v), "iqr_us": statistics.quantiles(v, n=4)[2] -
                  statistics.quantiles(v, n=4)[0], "round_us":v} for key, v in samples.items()}


def same_route(first, second):
    a, x = first
    b, y = second
    a, ia = a.sort(-1)
    b, ib = b.sort(-1)
    assert torch.equal(a, b)
    torch.testing.assert_close(x.gather(-1, ia), y.gather(-1, ib), rtol=2e-5, atol=1e-6)
    assert not (a.diff(dim=-1) == 0).any()


@torch.inference_mode()
def measure(device, n, lib, quick):
    g = torch.Generator().manual_seed(60611)
    def normal(*shape):
        return torch.randn(*shape, generator=g).to(device)
    bits = (n//4).bit_length()-1
    side = math.isqrt(n)
    assert side**2 == n and 4*2**bits == n
    anchors = torch.combinations(torch.arange(32), 2)
    draws = torch.stack([torch.randperm(len(anchors), generator=g)[:bits] for _ in range(H*4)])
    pairs = anchors[draws].view(H, 4, bits, 2).to(device)
    bank = normal(2, H, 16, side) * .25
    projection = normal(128, 128)*.088
    hidden, value = normal(256,128), normal(256,H,WIDTH)
    beta = normal(H,1).sigmoid()
    def project(h):
        z = (projection@h).view(H,32)
        return z/(z.abs().mean(-1,keepdim=True)+1e-6)
    def factor(z):
        return torch.bmm(z.view(H,2,16).transpose(0,1).reshape(2*H,1,16),bank.view(2*H,16,side)).reshape(2,H,side)
    z = [project(x) for x in hidden]
    packed = [factor(x) for x in z]
    if device == "cpu":
        di, dw, pi, pw = [torch.empty(H,K,dtype=d) for d in (torch.long,torch.float32)*2]

        def draw(x):
            lib.binary_select(x.data_ptr(),pairs.data_ptr(),H,bits,di.data_ptr(),dw.data_ptr())
            return di,dw

        def pk(x):
            lib.product_select(x.data_ptr(),H,side,pi.data_ptr(),pw.data_ptr())
            return pi,pw
    else:
        draw = lambda x: binary(x,pairs,bits)
        pk = lambda x: product(x,side)
    for u,f in zip(z[:4],packed[:4]):
        same_route(draw(u),binary(u,pairs,bits))
        left,right = f.unbind(0)
        scores, ids = (left[...,None]+right[...,None,:]).flatten(-2).topk(K)
        w = scores.softmax(-1)
        same_route(pk(f),(ids,w/w.norm(dim=-1,keepdim=True)))
    offsets = n*torch.arange(H,device=device)[:,None]
    routes = {route: [(ids+offsets,w.clone()) for ids,w in map(fn,inputs)]
              for route,fn,inputs in (("drawers",draw,z),("pk",pk,packed))}
    state = torch.zeros(H*n,WIDTH,device=device)
    functions = {"projection_common":lambda i:project(hidden[i]), "pk_factor_matmul":lambda i:factor(z[i]),
                 "drawers_selector":lambda i:draw(z[i]), "pk_selector":lambda i:pk(packed[i])}
    for name in routes:
        functions[name+"_sparse_state"] = lambda i,name=name: sparse_delta(state,*routes[name][i],value[i],beta)
    timing = timed(functions, device, quick)
    return {"device":device,"N":n,"bits_per_table":bits,"pk_bank_side":side,
            "state_bytes":state.numel()*state.element_size(),"timing":timing,
            "reference_routes_per_head":4}


@torch.inference_mode()
def measure_decoder(device, cells, batch, quick):
    probes = 8 if quick else 32
    rng = torch.Generator().manual_seed(60611)
    tokens = torch.randint(0, 4353, (batch, 256), generator=rng).to(device)
    functions = {}
    params = {}
    for route in ("drawers", "pk"):
        torch.manual_seed(0)
        model = Model(cells, route).to(device).eval()
        params[route] = sum(p.numel() for p in model.parameters())
        state = model.initial_state(batch)
        x = tokens[:, :probes]
        reference = model(x)
        incremental = torch.stack([model.step(t.contiguous(), state) for t in x.unbind(1)], 1)
        torch.testing.assert_close(incremental, reference, rtol=2e-4, atol=2e-5)
        if not torch.equal(incremental.argmax(-1), reference.argmax(-1)):
            raise AssertionError("parallel and incremental predictions differ")
        state = model.initial_state(batch)
        functions[route] = lambda i, model=model, state=state: model.step(tokens[:, i], state)
    return {"N": cells, "batch": batch, "parity_tokens": probes, "parameters": params,
            "timing": timed(functions, device, quick)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    parser.add_argument("--sizes", nargs="+", type=int, choices=NS, default=(256, 1024, 4096))
    parser.add_argument("--full-decode", action="store_true")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--state-cap-mib", type=int, default=512)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS backend unavailable")
    if min(args.threads, args.batch, args.state_cap_mib) < 1:
        parser.error("threads, batch and state cap must be positive")
    torch.set_num_threads(args.threads)
    results, decoder = [], []
    with tempfile.TemporaryDirectory() as work:
        lib = compile_cpu(Path(work)) if args.device == "cpu" else None
        for n in args.sizes:
            state_bytes = H * n * WIDTH * 4
            if state_bytes > args.state_cap_mib * 2**20:
                results.append({"N": n, "skipped": "component state cap exceeded"})
                continue
            row = measure(args.device, n, lib, args.quick)
            results.append(row)
            if args.full_decode:
                if n > 4096 or 4 * args.batch * state_bytes > args.state_cap_mib * 2**20:
                    decoder.append({"N": n, "skipped": "full model limited to 4096 cells and state cap"})
                else:
                    decoder.append(measure_decoder(args.device, n, args.batch, args.quick))
    result = {"device": args.device, "platform": platform.platform(),
              "torch": torch.__version__, "fp32": True, "threads": args.threads,
              "component_batch": 1, "heads": H, "value_width": WIDTH, "touches": K,
              "temperature": 1, "quick": args.quick, "component": results, "full_decode": decoder,
              "source_sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()
                                 for f in ("router.cc", "decode.py")}}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
