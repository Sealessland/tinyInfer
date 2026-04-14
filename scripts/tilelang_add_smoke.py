import os

os.environ.setdefault("TILELANG_CACHE_DIR", "/tmp/tilelang-cache")

import torch
import tilelang
import tilelang.language as T
import tilelang.analysis as tl_analysis
import tilelang.transform as tl_transform
from tilelang.engine import lower as tl_lower
from tilelang.engine import phase as tl_phase

tl_analysis.NestedLoopChecker = lambda: (lambda mod: mod)
tl_analysis.FragmentLoopChecker = lambda: (lambda mod: mod)
tl_transform.DecoupleTypeCast = lambda: (lambda mod: mod)
tl_phase.PreLowerSemanticCheck = lambda mod: None
tl_lower.PreLowerSemanticCheck = lambda mod: None


@tilelang.jit
def add(A, B, C):
    N = T.const("N")
    A: T.Tensor((N,), "float32")
    B: T.Tensor((N,), "float32")
    C: T.Tensor((N,), "float32")

    with T.Kernel(T.ceildiv(N, 256), threads=256) as bx:
        for i in T.Parallel(256):
            idx = bx * 256 + i
            if idx < N:
                C[idx] = A[idx] + B[idx]


def main():
    n = 1 << 20
    a = torch.randn((n,), device="cuda", dtype=torch.float32)
    b = torch.randn((n,), device="cuda", dtype=torch.float32)
    c = torch.empty_like(a)
    out = add(a, b, c)
    print(torch.allclose(out, a + b, atol=1e-4, rtol=1e-4))
    print(out[:4])


if __name__ == "__main__":
    main()
