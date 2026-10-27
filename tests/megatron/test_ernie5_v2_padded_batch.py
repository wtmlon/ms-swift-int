# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
from mcore_bridge.model.gpt_model import GPTModel
from mcore_bridge.model.gpts.ernie5_v2 import Ernie5V2GPTModel
from megatron.core.packed_seq_params import PackedSeqParams
from types import SimpleNamespace
from unittest.mock import patch


def _model(cp=1, pp=1):
    model = Ernie5V2GPTModel.__new__(Ernie5V2GPTModel)
    object.__setattr__(model, 'config',
                       SimpleNamespace(context_parallel_size=cp, pipeline_model_parallel_size=pp))
    return model


def _mask(lengths, seq_len):
    """Swift's non-padding-free Megatron mask: True blocks a pair, padding keys are blocked for every query."""
    mask = torch.tril(torch.ones(len(lengths), 1, seq_len, seq_len, dtype=torch.bool))
    for i, length in enumerate(lengths):
        mask[i, :, :, length:] = False
    return ~mask


def _fake_forward(calls, logits=False):

    def forward(self, input_ids, position_ids, attention_mask=None, labels=None, packed_seq_params=None, **kwargs):
        calls.append(dict(input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask,
                          labels=labels, packed_seq_params=packed_seq_params))
        out = input_ids.float() * 10 + position_ids.float()
        return torch.stack([out, -out], -1) if logits else out

    return forward


def test_padded_batch_runs_as_packed_thd():
    lengths, seq_len = [3, 5], 6
    input_ids = torch.tensor([[1, 2, 3, 0, 0, 0], [4, 5, 6, 7, 8, 0]])
    position_ids = torch.arange(seq_len)[None].expand(2, -1)
    labels = torch.tensor([[2, 3, -100, -100, -100, -100], [5, 6, 7, 8, -100, -100]])
    calls = []
    with patch.object(GPTModel, 'forward', _fake_forward(calls)):
        loss = _model().forward(input_ids, position_ids, _mask(lengths, seq_len), labels=labels)
    call = calls[0]
    assert call['attention_mask'] is None
    assert call['input_ids'].tolist() == [[1, 2, 3, 4, 5, 6, 7, 8]]
    assert call['position_ids'].tolist() == [[0, 1, 2, 0, 1, 2, 3, 4]]
    assert call['labels'].tolist() == [[2, 3, -100, 5, 6, 7, 8, -100]]
    params = call['packed_seq_params']
    assert isinstance(params, PackedSeqParams) and params.qkv_format == 'thd'
    assert params.cu_seqlens_q.tolist() == [0, 3, 8] and params.cu_seqlens_q.dtype == torch.int32
    assert params.max_seqlen_q == params.max_seqlen_kv == 5
    expected = (input_ids * 10 + position_ids).float() * (position_ids < torch.tensor(lengths)[:, None])
    assert torch.equal(loss, expected)


def test_padded_batch_returns_padded_logits():
    input_ids = torch.tensor([[1, 2, 0], [3, 4, 5]])
    position_ids = torch.arange(3)[None].expand(2, -1)
    with patch.object(GPTModel, 'forward', _fake_forward([], logits=True)):
        logits = _model().forward(input_ids, position_ids, _mask([2, 3], 3))
    assert logits.shape == (2, 3, 2)
    assert logits[0, 2].tolist() == [0., 0.]
    assert logits[1, 2].tolist() == [52., -52.]


def test_unmasked_batch_is_one_document_per_row():
    calls = []
    with patch.object(GPTModel, 'forward', _fake_forward(calls)):
        _model().forward(torch.ones(2, 4, dtype=torch.long), None)
    assert calls[0]['packed_seq_params'].cu_seqlens_q.tolist() == [0, 4, 8]
    assert calls[0]['position_ids'].tolist() == [[0, 1, 2, 3, 0, 1, 2, 3]]


def test_packed_input_passes_through():
    calls = []
    params = PackedSeqParams(qkv_format='thd', cu_seqlens_q=torch.tensor([0, 2], dtype=torch.int32))
    with patch.object(GPTModel, 'forward', _fake_forward(calls)):
        _model(cp=4).forward(torch.ones(1, 2, dtype=torch.long), torch.arange(2)[None], packed_seq_params=params)
    assert calls[0]['packed_seq_params'] is params


@pytest.mark.parametrize('lengths', [[2, 3]])
def test_padded_batch_rejects_left_padding(lengths):
    mask = _mask(lengths, 3).flip(-1)
    with pytest.raises(ValueError, match='right-padded'):
        _model().forward(torch.ones(2, 3, dtype=torch.long), None, mask)


@pytest.mark.parametrize('cp,pp', [(2, 1), (1, 2)])
def test_padded_batch_rejects_sequence_split(cp, pp):
    with pytest.raises(ValueError, match='padding_free true'):
        _model(cp, pp).forward(torch.ones(1, 4, dtype=torch.long), None, _mask([4], 4))
