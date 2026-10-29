# ERNIE5.5

`ernie5_5` is supported for Megatron-SWIFT training (`megatron sft`) only. The model is implemented in
mcore-bridge; there is no HF modeling code.

## Template

The `ernie5_5` model defaults to the template of the same name. Select it explicitly
with `--template ernie5_5`. Its renderer is the checkpoint's own chat_template.jinja (ERNIE
tokenizer) with `{% generation %}` spans added; the marked assistant spans determine SFT labels.
`<think>` belongs to the prompt and is excluded from loss. When thinking is explicitly disabled,
`</think>` also belongs to the prompt. When thinking is enabled but the reasoning is empty,
`</think>` is supervised. Set `"loss": false` on a historical assistant message to keep its context
without supervising that turn. Tool-call `arguments` accepts a JSON object or a string that decodes to a JSON object.
`enable_thinking` and the template's XML tool-call format are supported, without adding a default
system, thinking prefix, or another agent format.

Use the checkpoint's own tokenizer files. The model directory needs tokenizer.json
and tokenizer_config.json. The Jinja template is included in the ms-swift package.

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
    --model <ernie5_5_model_dir> \
    --model_type ernie5_5 \
    --template ernie5_5 \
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
    --output_dir output/ernie5_5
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
