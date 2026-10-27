# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
from types import SimpleNamespace
from unittest.mock import patch

from swift.megatron.trainers.trainer import MegatronTrainer


def _loss_func(losses, labels, cp_size=1, row_num_tokens=None, per_row=True):
    trainer = MegatronTrainer.__new__(MegatronTrainer)
    trainer.args = SimpleNamespace(enable_dft_loss=False, enable_channel_loss=False, calculate_per_row_loss=per_row)

    def all_reduce(tensor, group=None):
        tensor.fill_(row_num_tokens)

    with patch('swift.megatron.trainers.trainer.mpu.get_context_parallel_world_size', return_value=cp_size), \
            patch('swift.megatron.trainers.trainer.mpu.get_context_parallel_group', return_value=None), \
            patch('swift.megatron.trainers.trainer.dist.all_reduce', side_effect=all_reduce):
        return trainer.loss_func(losses, labels=labels)


def test_per_token_loss_unchanged():
    loss, num_tokens, metrics = _loss_func(torch.tensor([1., 2., 3.]), torch.tensor([5, -100, 7]), per_row=False)
    assert loss.item() == 4. and num_tokens.item() == 2
    assert metrics['loss'].tolist() == [4., 2.]


def test_per_row_loss_without_cp():
    loss, num_tokens, metrics = _loss_func(torch.tensor([1., 2., 3.]), torch.tensor([5, -100, 7]))
    assert num_tokens.item() == 1 and num_tokens.dtype == torch.int
    assert loss.item() == 2.  # Megatron divides by num_tokens (1) and the micro batch count
    assert metrics['loss'].tolist() == [2., 1.]


def test_per_row_loss_with_cp():
    # This CP rank holds 2 of the row's 8 supervised tokens; the DP x CP gradient average divides by 4.
    loss, num_tokens, metrics = _loss_func(torch.tensor([1., 3.]), torch.tensor([1, 2]), cp_size=4, row_num_tokens=8)
    assert torch.isclose(loss, torch.tensor(4. * 4 / 8))
    assert num_tokens.item() == 1
    assert torch.allclose(metrics['loss'], torch.tensor([4. / 8, 1. / 4]))


def test_per_row_loss_empty_rank():
    loss, _, metrics = _loss_func(torch.tensor([1., 3.]), torch.tensor([-100, -100]), cp_size=2, row_num_tokens=0)
    assert loss.item() == 0. and metrics['loss'].tolist() == [0., .5]


def test_fp32_shards_become_leaves():
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    from swift.megatron.init import _patch_distrib_optimizer_fp32_shards

    model_param = torch.nn.Parameter(torch.arange(6.))
    model_param.tensor_model_parallel = True
    shard = model_param.view(-1)[2:5]
    shard.tensor_model_parallel = True
    leaf_shard = torch.zeros(2)
    opt_group_ranges = [{'orig_group': {'params': [shard, leaf_shard]}}]

    def build(cls, gbuf_ranges, param_gbuf_map, opt_group_ranges, config):
        return [], [[model_param]], [], [[shard, leaf_shard]], []

    with patch.object(DistributedOptimizer, '_build_model_and_main_param_groups', classmethod(build)):
        _patch_distrib_optimizer_fp32_shards()
        groups = DistributedOptimizer._build_model_and_main_param_groups(None, None, opt_group_ranges, None)
    new_shard = groups[3][0][0]
    assert not shard.is_leaf and new_shard.is_leaf and groups[3][0][1] is leaf_shard
    assert new_shard.tensor_model_parallel and new_shard.data_ptr() == shard.data_ptr()
    params = opt_group_ranges[0]['orig_group']['params']
    assert params[0] is new_shard and params[1] is leaf_shard
    new_shard.add_(1.)  # the optimizer step still updates the model param in place
    assert model_param.tolist() == [0., 1., 3., 4., 5., 5.]
