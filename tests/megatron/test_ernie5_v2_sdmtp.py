# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
from mcore_bridge.model.gpts.ernie5_v2 import Ernie5V2Bridge, Ernie5V2GPTModel
from torch import nn
from types import SimpleNamespace
from unittest.mock import patch


class _Body(nn.Module):

    def __init__(self, layer_number, width=4):
        super().__init__()
        self.layer_number = layer_number
        self.attn = nn.Linear(width, width, bias=False)
        self.mlp = nn.Linear(width, width, bias=False)

    def forward(self, x):
        return self.mlp(self.attn(x))


class _MTPLayer(nn.Module):

    def __init__(self, body_width=4):
        super().__init__()
        self.transformer_layer = _Body(layer_number=3, width=body_width)
        self.e_proj = nn.Linear(4, 4, bias=False)


def _fake_model(mtp_body_width=4):
    decoder = SimpleNamespace(layers=nn.ModuleList([_Body(1), _Body(2)]))
    mtp = SimpleNamespace(layers=nn.ModuleList([_MTPLayer(mtp_body_width)]))
    return SimpleNamespace(
        config=SimpleNamespace(num_layers=2),
        decoder=decoder,
        mtp=mtp,
        _share_parameter=Ernie5V2GPTModel._share_parameter)


def test_sdmtp_aliases_last_layer_and_accumulates_both_gradients():
    model = _fake_model()
    Ernie5V2GPTModel._share_mtp_last_layer_parameters(model)
    last, mtp_layer = model.decoder.layers[-1], model.mtp.layers[0]
    assert mtp_layer.transformer_layer.attn.weight is last.attn.weight
    assert mtp_layer.transformer_layer.mlp.weight is last.mlp.weight
    assert mtp_layer.e_proj.weight is not last.attn.weight

    x = torch.randn(2, 4)
    last(x).sum().backward()
    backbone_grad = last.mlp.weight.grad.clone()
    mtp_layer.transformer_layer(mtp_layer.e_proj(x)).sum().backward()
    assert not torch.equal(last.mlp.weight.grad, backbone_grad)
    assert mtp_layer.e_proj.weight.grad is not None


def test_sdmtp_rejects_mismatched_mtp_body():
    with pytest.raises(RuntimeError, match='shape mismatch'):
        Ernie5V2GPTModel._share_mtp_last_layer_parameters(_fake_model(mtp_body_width=8))


def test_sdmtp_requires_final_layer_on_mtp_stage():
    model = _fake_model()
    model.config.num_layers = 3
    with pytest.raises(RuntimeError, match='same pipeline stage'):
        Ernie5V2GPTModel._share_mtp_last_layer_parameters(model)


def _bridge():
    bridge = Ernie5V2Bridge.__new__(Ernie5V2Bridge)
    bridge.config = SimpleNamespace(
        ernie_mtp_shared_last_layer=True, num_layers=2, moe_router_enable_expert_bias=False)
    bridge.hf_expert_bias_key = 'e_score_correction_bias'
    bridge._peft_format = False
    return bridge


def _write_head(mtp_layer, hf_state_dict, to_mcore, origin_hf_state_dict):
    if not to_mcore:
        hf_state_dict['enorm.weight'] = torch.ones(1)


def test_sdmtp_export_emits_only_mtp_head():
    bridge = _bridge()
    lm_model = SimpleNamespace(mtp=SimpleNamespace(layers=[object()]))
    with patch.object(Ernie5V2Bridge, '_convert_mtp_extra', side_effect=_write_head), \
            patch('mcore_bridge.bridge.GPTBridge._convert_mtp_layer') as generic:
        result = bridge._convert_mtp_layer(lm_model, {}, 'model.layers.', 0, to_mcore=False)
    generic.assert_not_called()
    assert list(result) == ['model.layers.2.enorm.weight']


def test_sdmtp_load_reads_only_mtp_head_keys():
    bridge = _bridge()
    lm_model = SimpleNamespace(mtp=SimpleNamespace(layers=[object()]))
    hf_state_dict = {'model.layers.1.mlp.gate.weight': torch.zeros(1), 'model.layers.2.enorm.weight': torch.ones(1)}
    with patch.object(Ernie5V2Bridge, '_convert_mtp_extra') as extra:
        assert bridge._convert_mtp_layer(lm_model, hf_state_dict, 'model.layers.', 0, to_mcore=True) == {}
    assert list(extra.call_args.args[1]) == ['enorm.weight']


def test_sdmtp_load_reads_mtp_router_bias():
    # The expert bias is a buffer, so SD-MTP does not alias it; the MTP router keeps its own copy.
    bridge = _bridge()
    bridge.config.moe_router_enable_expert_bias = True
    lm_model = SimpleNamespace(mtp=SimpleNamespace(layers=[object()]))
    hf_state_dict = {'model.layers.2.block_sparse_moe.e_score_correction_bias': torch.ones(1)}
    with patch.object(Ernie5V2Bridge, '_convert_mtp_extra'), \
            patch.object(Ernie5V2Bridge, '_set_state_dict') as set_state:
        bridge._convert_mtp_layer(lm_model, hf_state_dict, 'model.layers.', 0, to_mcore=True)
    args = set_state.call_args.args
    assert args[1] == 'transformer_layer.mlp.router.expert_bias'
    assert args[3] == 'block_sparse_moe.e_score_correction_bias'
