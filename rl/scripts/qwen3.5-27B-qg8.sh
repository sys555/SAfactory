#!/usr/bin/env bash

# Qwen3.5/3.8-27B with an equivalent 8-group GQA initialization.
# The conversion tools duplicate each of the original four K/V heads and
# regroup the 24 query heads from 4x6 to 8x3. This makes TP=8 legal without
# changing the initial attention result.
MODEL_ARGS=(
   --spec "slime_plugins.models.qwen3_5" "get_qwen3_5_spec"

   --disable-bias-linear
   --qk-layernorm
   --group-query-attention
   --num-attention-heads 24
   --num-query-groups 8
   --kv-channels 256
   --num-layers 64
   --hidden-size 5120
   --ffn-hidden-size 17408
   --use-gated-attention

   --normalization RMSNorm
   --apply-layernorm-1p
   --position-embedding-type rope
   --norm-epsilon 1e-6
   --rotary-percent 0.25
   --swiglu
   --untie-embeddings-and-output-weights
   --vocab-size 248320

   --rotary-base 10000000
   --attention-output-gate
)
