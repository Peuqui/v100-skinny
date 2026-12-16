# GLM-5.3-Flash Checkpoint: Tensorliste je Schichttyp (17.12.2026)

Quelle `/home/mp/models/GLM-5.3-Flash-NVFP4-MTP`, Name `model.language_model.layers.<i>.…`; Form und dtype aus den Safetensors-Köpfen. Schicht 0 = KDA + Dense-MLP, Schicht 3 = Sparse-MLA + MoE (Experten 0 stellvertretend, 288 gleich geformte).

## Schicht 0 (KDA + Dense)

| Tensor | dtype | Form |
|---|---|---|
| `0.hc_attn_base` | F32 | [24] |
| `0.hc_attn_fn` | BF16 | [24, 16384] |
| `0.hc_attn_scale` | F32 | [3] |
| `0.hc_ffn_base` | F32 | [24] |
| `0.hc_ffn_fn` | BF16 | [24, 16384] |
| `0.hc_ffn_scale` | F32 | [3] |
| `0.input_layernorm.weight` | BF16 | [4096] |
| `0.mlp.down_proj.weight` | F8_E4M3 | [4096, 12288] |
| `0.mlp.down_proj.weight_scale` | U8 | [4096, 384] |
| `0.mlp.gate_proj.weight` | F8_E4M3 | [12288, 4096] |
| `0.mlp.gate_proj.weight_scale` | U8 | [12288, 128] |
| `0.mlp.up_proj.weight` | F8_E4M3 | [12288, 4096] |
| `0.mlp.up_proj.weight_scale` | U8 | [12288, 128] |
| `0.post_attention_layernorm.weight` | F32 | [4096] |
| `0.self_attn.A_log` | F32 | [64] |
| `0.self_attn.b_proj.weight` | BF16 | [64, 4096] |
| `0.self_attn.dt_bias` | F32 | [8192] |
| `0.self_attn.f_a_proj.weight` | BF16 | [128, 4096] |
| `0.self_attn.f_b_proj.weight` | BF16 | [8192, 128] |
| `0.self_attn.g_a_proj.weight` | BF16 | [128, 4096] |
| `0.self_attn.g_b_proj.weight` | BF16 | [8192, 128] |
| `0.self_attn.k_conv1d.weight` | BF16 | [8192, 1, 4] |
| `0.self_attn.k_proj.weight` | F8_E4M3 | [8192, 4096] |
| `0.self_attn.k_proj.weight_scale` | U8 | [8192, 128] |
| `0.self_attn.o_norm.weight` | BF16 | [128] |
| `0.self_attn.o_proj.weight` | F8_E4M3 | [4096, 8192] |
| `0.self_attn.o_proj.weight_scale` | U8 | [4096, 256] |
| `0.self_attn.q_conv1d.weight` | BF16 | [8192, 1, 4] |
| `0.self_attn.q_proj.weight` | F8_E4M3 | [8192, 4096] |
| `0.self_attn.q_proj.weight_scale` | U8 | [8192, 128] |
| `0.self_attn.v_conv1d.weight` | BF16 | [8192, 1, 4] |
| `0.self_attn.v_proj.weight` | F8_E4M3 | [8192, 4096] |
| `0.self_attn.v_proj.weight_scale` | U8 | [8192, 128] |

## Schicht 3 (Sparse-MLA + MoE, Experte 0)

| Tensor | dtype | Form |
|---|---|---|
| `3.hc_attn_base` | F32 | [24] |
| `3.hc_attn_fn` | BF16 | [24, 16384] |
| `3.hc_attn_scale` | F32 | [3] |
| `3.hc_ffn_base` | F32 | [24] |
| `3.hc_ffn_fn` | BF16 | [24, 16384] |
| `3.hc_ffn_scale` | F32 | [3] |
| `3.input_layernorm.weight` | BF16 | [4096] |
| `3.mlp.experts.0.down_proj.input_scale` | F32 | [] |
| `3.mlp.experts.0.down_proj.weight` | U8 | [4096, 1024] |
| `3.mlp.experts.0.down_proj.weight_scale.csf32_bases` | U8 | [4096] |
| `3.mlp.experts.0.down_proj.weight_scale.csf32_codes` | U8 | [262144] |
| `3.mlp.experts.0.down_proj.weight_scale.csf32_exceptions` | U16 | [1487] |
| `3.mlp.experts.0.down_proj.weight_scale.csf32_offsets` | U16 | [8224] |
| `3.mlp.experts.0.down_proj.weight_scale.csf32_page_bases` | U32 | [32] |
| `3.mlp.experts.0.down_proj.weight_scale_2` | F32 | [] |
| `3.mlp.experts.0.gate_proj.input_scale` | F32 | [] |
| `3.mlp.experts.0.gate_proj.weight` | U8 | [2048, 2048] |
| `3.mlp.experts.0.gate_proj.weight_scale.csf32_bases` | U8 | [2048] |
| `3.mlp.experts.0.gate_proj.weight_scale.csf32_codes` | U8 | [262144] |
| `3.mlp.experts.0.gate_proj.weight_scale.csf32_exceptions` | U16 | [1428] |
| `3.mlp.experts.0.gate_proj.weight_scale.csf32_offsets` | U16 | [8224] |
| `3.mlp.experts.0.gate_proj.weight_scale.csf32_page_bases` | U32 | [32] |
| `3.mlp.experts.0.gate_proj.weight_scale_2` | F32 | [] |
| `3.mlp.experts.0.up_proj.input_scale` | F32 | [] |
| `3.mlp.experts.0.up_proj.weight` | U8 | [2048, 2048] |
| `3.mlp.experts.0.up_proj.weight_scale.csf32_bases` | U8 | [2048] |
| `3.mlp.experts.0.up_proj.weight_scale.csf32_codes` | U8 | [262144] |
| `3.mlp.experts.0.up_proj.weight_scale.csf32_exceptions` | U16 | [1439] |
| `3.mlp.experts.0.up_proj.weight_scale.csf32_offsets` | U16 | [8224] |
| `3.mlp.experts.0.up_proj.weight_scale.csf32_page_bases` | U32 | [32] |
| `3.mlp.experts.0.up_proj.weight_scale_2` | F32 | [] |
| `3.mlp.gate.e_score_correction_bias` | F32 | [288] |
| `3.mlp.gate.weight` | BF16 | [288, 4096] |
| `3.mlp.shared_experts.down_proj.weight` | F8_E4M3 | [4096, 2048] |
| `3.mlp.shared_experts.down_proj.weight_scale` | F32 | [32, 1, 16, 1] |
| `3.mlp.shared_experts.gate_proj.weight` | F8_E4M3 | [2048, 4096] |
| `3.mlp.shared_experts.gate_proj.weight_scale` | F32 | [16, 1, 32, 1] |
| `3.mlp.shared_experts.up_proj.weight` | F8_E4M3 | [2048, 4096] |
| `3.mlp.shared_experts.up_proj.weight_scale` | F32 | [16, 1, 32, 1] |
| `3.post_attention_layernorm.weight` | F32 | [4096] |
| `3.self_attn.indexer.index_kpool_compress_ape` | BF16 | [4, 128] |
| `3.self_attn.indexer.index_kpool_compress_gate` | BF16 | [128, 4096] |
| `3.self_attn.indexer.k_norm.bias` | BF16 | [128] |
| `3.self_attn.indexer.k_norm.weight` | BF16 | [128] |
| `3.self_attn.indexer.weights_proj.weight` | BF16 | [32, 4096] |
| `3.self_attn.indexer.wk.weight` | BF16 | [128, 4096] |
| `3.self_attn.indexer.wq_b.weight` | BF16 | [4096, 1536] |
| `3.self_attn.kv_a_layernorm.weight` | BF16 | [512] |
| `3.self_attn.kv_a_proj_with_mqa.weight` | F8_E4M3 | [512, 4096] |
| `3.self_attn.kv_a_proj_with_mqa.weight_scale` | F32 | [4, 1, 32, 1] |
| `3.self_attn.kv_b_proj.weight` | BF16 | [32768, 512] |
| `3.self_attn.o_proj.weight` | F8_E4M3 | [4096, 16384] |
| `3.self_attn.o_proj.weight_scale` | F32 | [32, 1, 128, 1] |
| `3.self_attn.q_a_layernorm.weight` | BF16 | [1536] |
| `3.self_attn.q_a_proj.weight` | F8_E4M3 | [1536, 4096] |
| `3.self_attn.q_a_proj.weight_scale` | F32 | [12, 1, 32, 1] |
| `3.self_attn.q_b_proj.weight` | F8_E4M3 | [16384, 1536] |
| `3.self_attn.q_b_proj.weight_scale` | F32 | [128, 1, 12, 1] |

## Global

| Tensor | dtype | Form |
|---|---|---|
| `lm_head.weight` | F8_E4M3 | [154880, 4096] |
| `lm_head.weight_scale` | U8 | [154880, 128] |
| `model.language_model.embed_tokens.weight` | BF16 | [154880, 4096] |
| `model.language_model.norm.weight` | F32 | [4096] |

