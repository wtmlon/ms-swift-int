# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import pytest
import torch
from copy import deepcopy
from pathlib import Path
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PretrainedConfig, PreTrainedTokenizerFast

from swift.model import MODEL_MAPPING, ModelInfo
from swift.template import get_template
from swift.template.template_inputs import TemplateInputs

CASES = json.loads(Path(__file__).with_name('ernie5_5_cases.json').read_text())['cases']


@pytest.fixture
def tokenizer():
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token='<|im_end|>', pad_token='<|im_end|>')
    tok.model_info = ModelInfo(
        'ernie5_5', 'test-ernie5_5', torch.bfloat16, 8192, None, None, config=PretrainedConfig(), task_type='causal_lm')
    tok.model_meta = MODEL_MAPPING['ernie5_5']
    return tok


@pytest.mark.parametrize('case', CASES, ids=[c['name'] for c in CASES])
def test_checkpoint_template_rendering(tokenizer, case):
    template = get_template(tokenizer, template_type='ernie5_5')
    template.set_mode('transformers' if case.get('inference') else 'train')
    inputs = {'messages': case['messages'], 'chat_template_kwargs': case.get('kwargs', {})}
    if case.get('tools'):
        inputs['tools'] = case['tools']
    encoded = template.encode(inputs)
    assert tokenizer.decode(encoded['input_ids']) == case['text']
    if not case.get('inference'):
        labels = encoded['labels']
        assert len(labels) == len(encoded['input_ids'])
        assert any(v != -100 for v in labels)
        assert tokenizer.decode([v for v in labels if v != -100]) == case['supervised_text']


def test_string_tool_arguments(tokenizer):
    case = deepcopy(next(c for c in CASES if c['name'] == 'tools_xml'))
    call = case['messages'][1]['tool_calls'][0]['function']
    call['arguments'] = json.dumps(call['arguments'])
    template = get_template(tokenizer, template_type='ernie5_5')
    template.set_mode('train')
    encoded = template.encode({'messages': case['messages'], 'tools': case['tools']})
    assert tokenizer.decode(encoded['input_ids']) == case['text']
    assert tokenizer.decode([v for v in encoded['labels'] if v != -100]) == case['supervised_text']
    assert isinstance(call['arguments'], str)


def test_dataset_normalization_keeps_tool_reasoning(tokenizer):
    case = next(c for c in CASES if c['name'] == 'tools_xml')
    inputs = TemplateInputs.from_dict({'messages': case['messages'], 'tools': case['tools']})
    template = get_template(tokenizer, template_type='ernie5_5')
    template.set_mode('train')
    encoded = template.encode(inputs)
    assert tokenizer.decode(encoded['input_ids']) == case['text']
