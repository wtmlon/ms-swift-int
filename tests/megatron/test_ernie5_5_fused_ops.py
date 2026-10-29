# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='Triton kernels need CUDA')


def _situ_eager(x, beta, linear_beta, compute_dtype=torch.float32):
    gate, up = x.to(compute_dtype).chunk(2, dim=-1)
    gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    if linear_beta is not None:
        up = linear_beta * torch.tanh(up / linear_beta)
    return (gate * up).to(x.dtype)


@pytest.mark.parametrize('linear_beta', [25.0, None])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
def test_fused_situ_glu_matches_eager(linear_beta, dtype):
    from mcore_bridge.model.gpts.ernie_fused_ops import fused_situ_glu
    torch.manual_seed(0)
    # N = 2048 as the ERNIE5.5 experts; 3 rows exercise a partial last block of neither axis.
    x = (torch.randn(257, 4096, device='cuda') * 4).to(dtype)
    grad = torch.randn(257, 2048, device='cuda').to(dtype)
    x_ref = x.clone().requires_grad_(True)
    out_ref = _situ_eager(x_ref, 4.0, linear_beta)
    out_ref.backward(grad)
    x_fused = x.clone().requires_grad_(True)
    out = fused_situ_glu(x_fused, 4.0, linear_beta)
    out.backward(grad)
    assert out.dtype == dtype
    torch.testing.assert_close(out, out_ref, rtol=0, atol=0)
    torch.testing.assert_close(x_fused.grad, x_ref.grad, rtol=0, atol=0)


def test_situ_activation_uses_fused_kernel_on_cuda():
    from mcore_bridge.model.gpts.ernie5_5 import ErnieSiTUActivation
    from types import SimpleNamespace
    act = ErnieSiTUActivation(SimpleNamespace(ernie_situ_beta=4.0, ernie_situ_linear_beta=25.0))
    x = torch.randn(4, 3, 64, device='cuda', dtype=torch.bfloat16)
    torch.testing.assert_close(act(x), _situ_eager(x, 4.0, 25.0), rtol=0, atol=0)
    # Non-contiguous input takes the eager path.
    x_nc = torch.randn(64, 12, device='cuda', dtype=torch.bfloat16).T
    torch.testing.assert_close(act(x_nc), _situ_eager(x_nc, 4.0, 25.0), rtol=0, atol=0)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
def test_fused_multimax_matches_eager(dtype):
    from mcore_bridge.model.gpts.ernie5_5 import apply_multimax
    from mcore_bridge.model.gpts.ernie_fused_ops import fused_multimax
    torch.manual_seed(0)
    logits = (torch.randn(3, 2, 10001, device='cuda') * 8).to(dtype)
    # Include exact hits on the thresholds (relu' = 0 there).
    logits.view(-1)[:4] = torch.tensor([-6., -2., 3., 7.], dtype=dtype)
    grad = torch.randn_like(logits)
    ranges = torch.tensor([-6., 7., -2., 3.], device='cuda', dtype=torch.bfloat16)
    ts = torch.tensor([0.5, -0.25, 0.01, -0.02], device='cuda', dtype=torch.bfloat16)

    def run(fn):
        x = logits.clone().requires_grad_(True)
        r, t = ranges.clone().requires_grad_(True), ts.clone().requires_grad_(True)
        out = fn(x, r, t)
        out.backward(grad)
        return out, x.grad, r.grad, t.grad

    out_ref, gx_ref, gr_ref, gt_ref = run(lambda x, r, t: apply_multimax(x, r, t, compute_in_fp32=True))
    out, gx, gr, gt = run(fused_multimax)
    assert out.dtype == dtype and gr.dtype == ranges.dtype and gt.dtype == ts.dtype
    torch.testing.assert_close(out, out_ref, rtol=0, atol=0)
    if dtype == torch.bfloat16:
        torch.testing.assert_close(gx, gx_ref, rtol=0, atol=0)
    else:
        torch.testing.assert_close(gx, gx_ref, rtol=1e-6, atol=1e-6)
    # The scalar grads are bf16 sums over 60k elements; compare them in fp32 against the eager fp32 sums.
    torch.testing.assert_close(gr.float(), gr_ref.float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(gt.float(), gt_ref.float(), rtol=1e-2, atol=1e-2)


def _full_width_topk(indexer, q_idx, k_idx, w_idx, rows, doc_start, global_start, budget, window_size, chunk):
    # The previous selection: every chunk scores all global columns.
    cols = torch.arange(k_idx.shape[0], device=q_idx.device)
    chosen, scores = [], []
    for start in range(0, rows.shape[0], chunk):
        end = min(start + chunk, rows.shape[0])
        logits = indexer.scores(q_idx[start:end], k_idx, w_idx[start:end], q_offset=global_start + start)
        remote = (cols[None] <= rows[start:end, None] - window_size) & (cols[None] >= doc_start[start:end, None])
        logits = logits.masked_fill(~remote.unsqueeze(0), float('-inf'))
        picked_scores, picked = torch.topk(logits, min(budget, cols.shape[0]), dim=-1)
        chosen.append(torch.where(torch.isfinite(picked_scores), picked, -1))
        scores.append(picked_scores)
    return torch.cat(chosen, dim=1), torch.cat(scores, dim=1)


@pytest.mark.parametrize('global_start', [0, 2048, 6144])
def test_remote_topk_column_slice_matches_full_width(global_start):
    from mcore_bridge.model.gpts.ernie5_5 import ErnieDSAIndexer, ErnieMQACoreAttention
    from types import MethodType, SimpleNamespace
    torch.manual_seed(0)
    s_local, s_global, heads, dim, budget, window_size, chunk = 2048, 8192, 64, 128, 256, 128, 512
    bounds = torch.tensor([0, 1000, 2600, 2700, 6500, 8192], device='cuda')
    rows = torch.arange(global_start, global_start + s_local, device='cuda')
    doc_start = bounds[torch.bucketize(rows, bounds[1:], right=True).clamp_max(bounds.shape[0] - 2)]
    q_idx = torch.randn(s_local, 1, heads, dim, device='cuda', dtype=torch.bfloat16)
    k_idx = torch.randn(s_global, 1, dim, device='cuda', dtype=torch.bfloat16)
    w_idx = torch.rand(s_local, 1, heads, device='cuda', dtype=torch.bfloat16)
    indexer = SimpleNamespace(n_heads=heads, head_dim=dim)
    indexer.scores = MethodType(ErnieDSAIndexer.scores, indexer)
    stub = SimpleNamespace(
        indexer=indexer, config=SimpleNamespace(ernie_dsa_dims={'topk': budget}, csa_window_size=window_size))
    chosen, scores = ErnieMQACoreAttention.select_remote_topk(stub, q_idx, k_idx, w_idx, rows, doc_start, global_start,
                                                              s_global)
    chosen_ref, scores_ref = _full_width_topk(indexer, q_idx, k_idx, w_idx, rows, doc_start, global_start, budget,
                                              window_size, chunk)
    assert chosen.shape == chosen_ref.shape and scores.shape == scores_ref.shape
    # Same scores in the same (descending) order; the indices agree as sets (ties may permute).
    torch.testing.assert_close(scores, scores_ref, rtol=0, atol=0)
    torch.testing.assert_close(chosen.sort(-1).values, chosen_ref.sort(-1).values, rtol=0, atol=0)
    assert (chosen >= 0).any()


@pytest.mark.parametrize('inverse', [False, True])
@pytest.mark.parametrize('shape', [(64, 512), (1, 512), (None, 64)])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
def test_fused_thd_cp_local_rope_matches_unfused(inverse, shape, dtype):
    from mcore_bridge.model.gpts.ernie_fused_ops import fused_thd_cp_local_rope
    from megatron.core.models.common.embeddings import RotaryEmbedding
    from megatron.core.transformer.experimental_attention_variant.csa_utils import cp_utils
    from types import SimpleNamespace
    torch.manual_seed(0)
    heads, dim = shape
    pos_dim, rows, global_start = 64, 300, 1900
    cu_seqlens = torch.tensor([0, 1000, 2050, 2100, 4096], device='cuda', dtype=torch.int32)
    freqs = RotaryEmbedding(pos_dim, rotary_percent=1.0, rotary_base=10000)(4096, packed_seq=True)
    # (t, h, d) query, (t, 1, d) kv, (t, d) single-head; the eager helper's input layouts.
    x_shape = (rows, dim) if heads is None else (rows, heads, dim)
    x = (torch.randn(x_shape, device='cuda') * 3).to(dtype)
    grad = torch.randn(x_shape, device='cuda').to(dtype)
    unfused = getattr(cp_utils.apply_thd_cp_local_rope_unfused, 'unfused', cp_utils.apply_thd_cp_local_rope_unfused)
    config = SimpleNamespace(rotary_interleaved=False)

    def run(fn):
        xi = x.clone().requires_grad_(True)
        out = fn(xi)
        out.backward(grad)
        return out, xi.grad

    out_ref, gx_ref = run(
        lambda t: unfused(t, freqs, dim - pos_dim, pos_dim, cu_seqlens, global_start, config, inverse=inverse))
    out, gx = run(
        lambda t: fused_thd_cp_local_rope(t, freqs, dim - pos_dim, pos_dim, cu_seqlens, global_start, inverse=inverse))
    assert out.shape == out_ref.shape and out.dtype == dtype
    torch.testing.assert_close(out, out_ref, rtol=0, atol=0)
    torch.testing.assert_close(gx, gx_ref, rtol=0, atol=0)


def test_thd_cp_local_rope_patch_dispatch():
    from mcore_bridge.model.gpts import ernie5_5
    from megatron.core.transformer.experimental_attention_variant.csa_utils import cp_utils
    from types import SimpleNamespace
    assert cp_utils.apply_thd_cp_local_rope_unfused.unfused is not None
    x = torch.randn(8, 1, 128, device='cuda', dtype=torch.bfloat16)
    freqs = torch.rand(16, 1, 1, 64, device='cuda')
    cu = torch.tensor([0, 16], device='cuda', dtype=torch.int32)
    cfg = ernie5_5.Ernie5_5Config.__new__(ernie5_5.Ernie5_5Config)
    cfg.rotary_interleaved = False
    patched = cp_utils.apply_thd_cp_local_rope_unfused
    ref = patched.unfused(x, freqs, 64, 64, cu, 4, SimpleNamespace(rotary_interleaved=False))
    torch.testing.assert_close(patched(x, freqs, 64, 64, cu, 4, cfg), ref, rtol=0, atol=0)
    # Non-Ernie configs keep the mcore path.
    torch.testing.assert_close(patched(x, freqs, 64, 64, cu, 4, SimpleNamespace(rotary_interleaved=False)), ref)
