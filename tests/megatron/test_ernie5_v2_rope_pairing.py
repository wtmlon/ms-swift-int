# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
from mcore_bridge.model.gpts.ernie5_v2 import Ernie5V2Config, _ernie_deinterleave, _ernie_half_rope
from types import SimpleNamespace


def _adjacent_rope(x, positions, theta, rotary_dim):
    # Independent reference: rotate each channel pair (2k, 2k+1) by positions * theta^(-2k/d).
    inv = 1.0 / (theta**(torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim))
    angles = (positions.double()[..., None] * inv).unsqueeze(-2)
    pairs = torch.view_as_complex(x.double().reshape(*x.shape[:-1], -1, 2).contiguous())
    return torch.view_as_real(pairs * torch.polar(torch.ones_like(angles), angles)).flatten(-2)


def test_adjacent_pairing_matches_pairwise_rotation():
    torch.manual_seed(0)
    s, b, h, d = 7, 2, 3, 64
    positions = torch.arange(s)[:, None].expand(s, b)
    q, k = torch.randn(s, b, h, d), torch.randn(s, b, 1, d)
    q_out = _ernie_half_rope(_ernie_deinterleave(q), positions, 8e6, d)
    k_out = _ernie_half_rope(_ernie_deinterleave(k), positions, 8e6, d)
    q_ref, k_ref = _adjacent_rope(q, positions, 8e6, d), _adjacent_rope(k, positions, 8e6, d)
    # Output stays in paddlefleet's halved layout (mla_output_remove_interleaving=False).
    torch.testing.assert_close(q_out.double(), _ernie_deinterleave(q_ref), rtol=1e-5, atol=1e-5)
    scores = torch.einsum('sbhd,tbxd->bhst', q_out.double(), k_out.double())
    scores_ref = torch.einsum('sbhd,tbxd->bhst', q_ref, k_ref)
    torch.testing.assert_close(scores, scores_ref, rtol=1e-5, atol=1e-4)
    # The default (k, k+half) pairing is a different rotation.
    default = torch.einsum('sbhd,tbxd->bhst',
                           _ernie_half_rope(q, positions, 8e6, d).double(),
                           _ernie_half_rope(k, positions, 8e6, d).double())
    assert not torch.allclose(default, scores_ref, rtol=1e-3, atol=1e-3)


def _config_stub(**kwargs):
    return SimpleNamespace(
        ernie_hidden_act='silu', context_parallel_size=1, ernie_router_bias_update_rate=0., dsa_indexer_loss_coeff=0.,
        **kwargs)


@pytest.mark.parametrize('attention,layer_types', [('mha', ['hca', 'mla']), ('mqa_dsa', ['hca', 'hca'])])
def test_adjacent_pairing_requires_latent_mqa_layers(attention, layer_types):
    config = _config_stub(
        ernie_mqa_rope_adjacent_pairing=True, ernie_hybrid_mla_attention=attention, ernie_layer_types=layer_types)
    with pytest.raises(ValueError, match='mqa_latent_rope_adjacent_pairing'):
        Ernie5V2Config.__post_init__(config)


def test_mla_layers_require_latent_mqa():
    config = _config_stub(
        ernie_mqa_rope_adjacent_pairing=False, ernie_hybrid_mla_attention='mha', ernie_layer_types=['hca', 'mla'])
    with pytest.raises(ValueError, match='only as latent MQA'):
        Ernie5V2Config.__post_init__(config)
