# ERNIE5.5

`ernie5_5` 只支持 Megatron-SWIFT 训练（`megatron sft`），模型结构由 mcore-bridge 提供，没有 HF modeling 代码。

## 模板

`ernie5_5` 模型默认使用同名模板，显式指定方式为 `--template ernie5_5`。
模板为 checkpoint 自带的 chat_template.jinja（ERNIE tokenizer）加上 `{% generation %}` 标记，
训练 labels 使用该标记的 assistant 区域。`<think>` 属于 prompt，不参与 loss；
显式关闭思考时，`</think>` 也属于 prompt。开启思考但内容为空时，`</think>` 参与 loss。
历史 assistant 消息可设置 `"loss": false` 保留上下文而不计算该轮 loss；
工具调用的 `arguments` 支持 JSON 对象或解码后为 JSON 对象的字符串。
支持 `enable_thinking` 以及模板中的 XML 工具调用格式；
不额外插入默认 system、thinking 前缀或其他 agent 格式。

使用 checkpoint 自带的 tokenizer 文件。模型目录需要包含 tokenizer.json 和
tokenizer_config.json；模板本身随 ms-swift 包发布。

## 训练要求

- 模型内部只运行 packed THD。推荐 `--padding_free true`。
  `--padding_free false` 时，模型入口会去掉右 padding，把 batch 拼成 THD 再计算，loss/logits 再按原 `[b, s]` 形状还原，padding 位置为 0。
  这种方式只支持右 padding，且要求 `context_parallel_size=1`、`pipeline_model_parallel_size=1`。
- 只支持 TP1。context parallel 需要 `--padding_free true` 和 `--cp_partition_mode contiguous`。
- HCA 层需要 `--csa_dense_mode true`。

示例：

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

## 实现说明

- multimax 参数（`output_layer.multimax_ranges/ts`）与 erniebot 的 `need_clip="multimax"`
  一致：通过 Megatron `grad_norm_group` 单独求范数、单独裁剪，不计入主干梯度范数。
  日志中的 `grad_norm` 不包含 multimax。
- `fc1/fc2_latent_proj` 训练时保持 FP32，ms-swift 导出为 F32。
- `mqa_latent_rope_adjacent_pairing: true` 时，latent MQA 层先按 `(2k, 2k+1)` 拆分 rope
  维度再做 half rope，与 erniebot 发布 yaml 一致；HCA 层不受影响。

## SD-MTP（`mtp_shared_last_layer`）

配置 `mtp_shared_last_layer: true` 时，主干保留全部层，每个 MTP depth 的 transformer
body 与主干最后一层共用同一组 Parameter（attention、mHC、router、experts）；
enorm/hnorm、e_proj/h_proj、hc_head 和 MTP final norm 仍由 MTP 独立持有。
HF 权重中 `model.layers.{num_layers}` 只保存这些 MTP head 参数，加载与导出都不会
再写 MTP body，与 erniebot AOA 从最后一层扇出 body 的做法一致。共享参数的梯度
同时来自主干和 MTP loss。该语义要求最后一层与 MTP 位于同一 pipeline stage。
