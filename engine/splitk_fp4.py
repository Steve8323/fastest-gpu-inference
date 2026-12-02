"""NVFP4 port of FlashInfer's low-M split-K block-scaled GEMM (Sm100BlockScaledSplitKGemmKernel, shipped for MXFP8 only).
The kernel's shared wrapper already recasts Uint8-packed FP4 to Float4E2M1FN; only the constructor's MXFP8 check is
bypassed. Measured (gemm/k2): the result is bit-identical to mm_fp4 and lands ROW-MAJOR [M, N] in the buffer passed as out_t.
M (tokens) <= 32; K % (256 * S) == 0; S in (2, 4)."""
import math
import torch

_CACHE = {}


def _kernel_cls():
    from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100_splitk import Sm100BlockScaledSplitKGemmKernel as SK

    class NVFP4SplitK(SK):
        def __init__(self, sf_vec_size, mma_tiler_mn, split_k_slices, enable_pdl=True):
            super().__init__(32, mma_tiler_mn, split_k_slices, enable_pdl)   # MXFP8-only check bypassed
            self.sf_vec_size = sf_vec_size
    return NVFP4SplitK


def tile_for(M): return (128, 8 if M <= 8 else 16 if M <= 16 else 32)


def mm_fp4_splitk(xq, wq, xsf, wsf, alpha, out_t, S):
    """xq [M, K/2] uint8, wq [N, K/2] uint8 (fp4_quantize layouts), xsf/wsf swizzled 128x4 scales, alpha [1] fp32.
    Writes out_t [N, M] (bf16, contiguous) = (x @ W^T)^T * alpha."""
    import cutlass
    from flashinfer.gemm.gemm_mm_fp4_cute_dsl import _compile_block_scaled_gemm
    M = xq.shape[0]; N = wq.shape[0]; K = xq.shape[1] * 2
    assert M <= 32 and K % (256 * S) == 0, (M, K, S)
    tile = tile_for(M)
    sf_m, sf_n, sf_k = (N + 127) // 128, (M + 127) // 128, (K // 16 + 3) // 4
    key = ('nvfp4_splitk', tile, S)
    cls = _kernel_cls()
    compiled, _ = _compile_block_scaled_gemm(
        _CACHE, key, lambda: cls(16, tile, S, True), ab_cutlass_dtype=cutlass.Uint8, sf_dtype=cutlass.Float8E4M3FN,
        c_cutlass_dtype=cutlass.BFloat16, ab_assumed_align=16, cluster_shape_mn=(1, 1), swap_ab=True,
        sf_m=sf_m, sf_n=sf_n, sf_k=sf_k, batch_size=1, cluster_shape_k=S)
    compiled(wq.view(torch.uint8), xq.view(torch.uint8), out_t.t(), sf_m, sf_n, sf_k, wsf.data_ptr(), xsf.data_ptr(), alpha)
    return out_t


def mm_fp4_splitk_rowmajor(xq, wq, xsf, wsf, alpha, M, N, S=2):
    out = torch.empty(M * N, dtype=torch.bfloat16, device=xq.device)
    mm_fp4_splitk(xq, wq, xsf, wsf, alpha, out.view(N, M), S)
    return out.view(M, N)
