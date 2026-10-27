# ERNIE5-v2

`ernie5_v2` is supported for Megatron-SWIFT training (`megatron sft`) only. The model is implemented in
mcore-bridge; there is no HF modeling code.

## Template

The `ernie5_v2` model defaults to the template of the same name. Select it explicitly
with `--template ernie5_v2`. Its renderer comes from the original erniebot repository's
`ernie-dataflow/tokenizers/o200k_chatml/chat_template.jinja`. Assistant spans marked by
`{% generation %}` determine SFT labels. Thinking controls (`enable_thinking`, `preserve_thinking`)
and the original XML/JSON tool formats are preserved, without adding a default system,
thinking prefix, or another agent format.
When the tokenizer's own chat template starts with `<|ERNIE_MASK|>` (the ERNIE tokenizer of the
released checkpoints), `ernie5_v2_ernie.jinja` is used instead: that checkpoint's
chat_template.jinja with `{% generation %}` spans added.

Use the same tokenizer files as erniebot. The model directory needs tokenizer.json
and tokenizer_config.json. The Jinja templates are included in the ms-swift package.

## Training requirements

- The model runs packed THD internally, and `--padding_free true` is recommended. With
  `--padding_free false`, the model entry drops right padding, packs the batch into THD, and scatters
  the loss/logits back to the original `[b, s]` shape with zeros at padding. This path supports right
  padding only and requires `context_parallel_size=1` and `pipeline_model_parallel_size=1`.
- Only TP1 is supported. Context parallelism requires `--padding_free true` and `--cp_partition_mode contiguous`.
- HCA layers require `--csa_dense_mode true`.

Example:

```shell
megatron sft \
    --model <ernie5_v2_model_dir> \
    --model_type ernie5_v2 \
    --template ernie5_v2 \
    --dataset <dataset> \
    --tuner_type full \
    --tensor_model_parallel_size 1 \
    --context_parallel_size 64 \
    --cp_partition_mode contiguous \
    --expert_model_parallel_size 64 \
    --micro_batch_size 1 \
    --padding_free true \
    --bf16 true \
    --attention_backend local \
    --moe_grouped_gemm true \
    --csa_dense_mode true \
    --moe_token_dispatcher_type alltoall \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --output_dir output/ernie5_v2
```

## Implementation notes

- The multimax parameters (`output_layer.multimax_ranges/ts`) match erniebot's `need_clip="multimax"`:
  they are clipped with their own norm through the Megatron `grad_norm_group` and are excluded from
  the backbone gradient norm. The logged `grad_norm` excludes multimax.
- `fc1/fc2_latent_proj` stay in FP32 during training and are exported as F32.
- With `mqa_latent_rope_adjacent_pairing: true`, latent MQA layers split the rope dimensions as
  `(2k, 2k+1)` pairs before applying half rope, matching the released erniebot yaml. HCA layers
  are unaffected.

## SD-MTP (`mtp_shared_last_layer`)

With `mtp_shared_last_layer: true`, the backbone keeps all layers, and each MTP depth's
transformer body shares the same Parameters as the final backbone layer (attention, mHC,
router, experts). enorm/hnorm, e_proj/h_proj, hc_head, and the MTP final norm remain
owned by MTP. HF `model.layers.{num_layers}` stores only those MTP head parameters, and
loading and export never write the MTP body, matching erniebot AOA's fan-out from the final
layer. Shared gradients come from both the backbone and MTP loss. This requires the final
backbone layer and MTP to live on the same pipeline stage.
