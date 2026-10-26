# Copyright (c) ModelScope Contributors. All rights reserved.
"""Sparse DSA indexer loss of the ERNIE5-v2 latent-MQA layers against a plain torch KL.

Checks the cuDNN target (FlashMLA ``lse_indexer`` + score recompute) and the cuDNN indexer
backward, including the context-parallel case where the local query rows are a slice of the
global row (the loss is divided by the global row count).
"""
import pytest
import torch
from types import SimpleNamespace

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10, reason='needs an SM100 GPU')

HEADS, DIM, LATENT, VALUE = 64, 576, 512, 512
INDEX_HEADS, INDEX_DIM = 64, 128
BUDGET, WINDOW = 2048, 128


def _inputs(l_local=256, s_global=4096, seed=0):
    from mcore_bridge.model.gpts.ernie5_v2 import _ErnieFlashMQA
    gen = torch.Generator(device='cuda').manual_seed(seed)

    def randn(*shape, std=1.):
        return (torch.randn(*shape, generator=gen, device='cuda') * std).bfloat16()

    query = randn(l_local, 1, HEADS, DIM, std=0.5).requires_grad_()
    key = randn(s_global, 1, DIM, std=0.5).requires_grad_()
    sink = torch.zeros(HEADS, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    perm = torch.stack([torch.randperm(s_global, generator=gen, device='cuda') for _ in range(l_local)])
    chosen, window = perm[:, :BUDGET].clone(), perm[:, BUDGET:BUDGET + WINDOW]
    # Short candidate sets (early rows of a document) leave -1 slots at the tail.
    counts = torch.randint(BUDGET // 4, BUDGET + 1, (l_local, ), generator=gen, device='cuda')
    counts[::3] = BUDGET
    chosen[torch.arange(BUDGET, device='cuda')[None] >= counts[:, None]] = -1
    indices = torch.cat([chosen, window], dim=-1)[None].int()
    scale = (448 + 64)**-0.5
    out, lse_indexer = _ErnieFlashMQA.apply(query, key, sink, indices, scale, VALUE, BUDGET)

    q_idx = randn(l_local, 1, INDEX_HEADS, INDEX_DIM).requires_grad_()
    k_idx = randn(s_global, 1, INDEX_DIM).requires_grad_()
    # Projection weights with the indexer's n_heads**-0.5 * head_dim**-0.5 baked in.
    w_idx = randn(l_local, 1, INDEX_HEADS, std=INDEX_HEADS**-0.5 * INDEX_DIM**-0.5).requires_grad_()
    return query, key, out, lse_indexer, chosen[None], q_idx, k_idx, w_idx, scale, s_global


def _index_logits(q_idx, k_idx, w_idx, chosen):
    """``D**-0.5 * sum_h w'_h relu(q_h . k)`` at the chosen columns, w' = w * D**0.5."""
    q, k, w = q_idx[:, 0].float(), k_idx[:, 0].float(), w_idx[:, 0].float() * INDEX_DIM**0.5
    k_sel = k[chosen[0].clamp(min=0)]  # [l, topk, d]
    scores = torch.einsum('lhd,ltd->lht', q, k_sel).relu()
    return ((scores * w[..., None]).sum(1) * INDEX_DIM**-0.5)[None]


def _torch_target(query, key, chosen, scale):
    q, k = query[:, 0].float(), key[:, 0].float()
    valid = chosen[0] >= 0
    logits = torch.einsum('lhd,ltd->lht', q, k[chosen[0].clamp(min=0)]) * scale
    logits = logits.masked_fill(~valid[:, None], float('-inf'))
    target = torch.softmax(logits, dim=-1).sum(1)
    target = torch.where(valid, target, 0.)
    return (target / target.sum(-1, keepdim=True).clamp(min=1e-10))[None]


def _run(l_local, s_global, grad_scale=None, coeff=0.01):
    from mcore_bridge.model.gpts.ernie5_v2 import ErnieMQACoreAttention, _ErnieIndexerLoss
    query, key, out, lse_indexer, chosen, q_idx, k_idx, w_idx, scale, s_global = _inputs(l_local, s_global)
    with torch.no_grad():
        chosen_scores = _index_logits(q_idx, k_idx, w_idx, chosen).masked_fill(chosen < 0, float('-inf'))
    module = SimpleNamespace(
        config=SimpleNamespace(num_layers=43, mtp_num_layers=1),
        loss_layer_number=None,
        indexer=SimpleNamespace(head_dim=INDEX_DIM))
    _ErnieIndexerLoss.set_loss_scale(grad_scale)
    try:
        result = ErnieMQACoreAttention._indexer_loss(module, out, query, key, lse_indexer, chosen, chosen_scores, q_idx,
                                                     k_idx, w_idx, scale, s_global, None, coeff)
        result.backward(torch.zeros_like(result))
    finally:
        _ErnieIndexerLoss.set_loss_scale(None)
    grads = [t.grad.float() for t in (q_idx, k_idx, w_idx)]

    target = _torch_target(query.detach(), key.detach(), chosen, scale)
    q_ref, k_ref, w_ref = (t.detach().clone().requires_grad_() for t in (q_idx, k_idx, w_idx))
    logits = _index_logits(q_ref, k_ref, w_ref, chosen).masked_fill(chosen < 0, -1e30)
    log_p = torch.log(torch.where(chosen >= 0, torch.softmax(logits, -1), 0.) + 1e-10)
    kl = target * (torch.log(target + 1e-10) - log_p)
    loss = kl.sum() / s_global * coeff * (1. if grad_scale is None else grad_scale)
    loss.backward()
    return target, grads, [t.grad.float() for t in (q_ref, k_ref, w_ref)]


def _assert_close(actual, expected, rtol):
    err = (actual - expected).norm() / expected.norm().clamp(min=1e-30)
    assert err < rtol, f'relative error {err:.3e}'


@pytest.mark.parametrize('l_local,grad_scale', [(256, None), (256, 2.)])
def test_indexer_loss_matches_torch_kl(l_local, grad_scale):
    target, grads, ref_grads = _run(l_local, 4096, grad_scale)
    assert torch.allclose(target.sum(-1), torch.ones_like(target.sum(-1)), atol=1e-3)
    for actual, expected in zip(grads, ref_grads):
        _assert_close(actual, expected, 2e-2)


def test_indexer_target_matches_head_sum_softmax():
    from cudnn.deepseek_sparse_attention.score_recompute import sparse_attn_score_recompute_wrapper
    query, key, _, lse_indexer, chosen, *_rest, scale, _ = _inputs()
    with torch.no_grad():
        target = sparse_attn_score_recompute_wrapper(
            query.detach().permute(1, 0, 2, 3).contiguous(),
            key.detach().transpose(0, 1).contiguous(),
            lse_indexer.float().contiguous(), chosen.int().contiguous(), scale)['target']
        target = torch.where(chosen >= 0, target, 0.)
        target = target / target.sum(-1, keepdim=True).clamp(min=1e-10)
    _assert_close(target, _torch_target(query.detach(), key.detach(), chosen, scale), 1e-2)
