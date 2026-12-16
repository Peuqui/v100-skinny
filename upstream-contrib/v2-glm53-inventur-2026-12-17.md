# GLM-5.3-Flash: Inventur V1 (v18) gegen V2 (fork-v2), Stand 17.12.2026

Reine Leseaufgabe, nichts geändert, nichts gebaut, nichts gestartet. Quellen:
V1 = `/home/mp/Projekte/vllm-research/1Cat-vLLM-v18` (Kürzel `v1/`), V2 =
`/home/mp/Projekte/vllm-research/1Cat-V2-main`, Zweig `fork-v2`, Kopf a6d8645 (Kürzel `v2/`),
Modell = `/home/mp/models/GLM-5.3-Flash-NVFP4-MTP/config.json` und `hf_quant_config.json`,
Drafter = `/home/mp/models/GLM-5.3-Flash-DFlash2-Drafter-1.2B-FP8-Block128/config.json`,
Produktionskommandozeile = `/home/mp/.config/llama-swap/config.yaml:208-241`.
Zeilenangaben sind Datei:Zeile. Wo etwas nicht belegt ist, steht „nicht gefunden (gesucht: …)“ oder „ungeprüft“.

## 0. Wichtigste Befunde (vorab)

1. **GLM-5.3-Flash ist kein reines MLA-Modell, sondern ein Hybrid**: 45 Schichten, davon 34 lineare KDA-Schichten
   (Kimi Delta Attention, Gate je Kanal) und 11 Sparse-MLA-Schichten (`deepseek_sparse_attention`, Schichten 3, 7, …, 43)
   (`config.json` text_config `layer_types`, `linear_attn_config`). MLA ist **NoPE** (`qk_rope_head_dim` 0,
   `mla_use_nope` true): es gibt im Textmodell **kein RoPE** und im Indexer auch nicht
   (`v1/vllm/models/glm5next/nvidia/attention.py:255` `rope_dim = config.qk_rope_head_dim`, in der Prod-Config 0;
   `attention.py:363` Zweig `rope_dim > 0` entfällt).
2. **V2 hat keine GLM-Spur**: `grep -rn -i glm` über alle `*.rs` in `v2/crates` ergibt keinen Treffer. Die
   Familienerkennung würde `Glm5NextForConditionalGeneration` in den Rückfallzweig `Qwen35Dense` laufen lassen
   (`v2/crates/onecat-plan/src/model_config.rs:469-490`, `ModelFamily` mit fünf Familien: 14-20).
3. **Die nächste V2-Vorlage ist Qwen4-MoE, nicht DeepSeek-V4.1**: Qwen4 ist ebenfalls ein Hybrid aus linearer Attention
   (30 GDN) und Sparse-Attention (10 QSA) mit 4-Strom-mHC, MoE, geteiltem Experten und DFlash2
   (`v2/crates/onecat-models/src/qwen4_moe/mod.rs:1-8`). Von DeepSeek-V4.1 kommen die MLA-Kerne (Latent 512, K==V,
   INT8-Latent-KV, Indexer mit Radix-Top-k) und die PP-Stufen-Übergabe samt mHC-Zustand
   (`v2/.../deepseek_v41/pp_io.rs:15-34`).
4. **Pipeline-Parallel gibt es in V2 nur für DeepSeek-V4.1** (`capabilities.rs:79-83` `supports_pipeline_parallel: true`;
   Qwen4: `capabilities.rs:68-72` false), ausgelegt auf mehrere Knoten mit TCP-Steuerkanal und IB-NCCL-Übergabe von Rang 0
   (`v2/crates/onecat-engine/src/pp_worker/mod.rs:1-6`). Die Stufenaufteilung selbst ist allgemein
   (`--layer-split`, beliebige `pp_size`: `v2/crates/onecat-weights/src/pack_dsv41.rs:82-119`); ein Fünf-Stufen-Betrieb mit
   je einer Karte auf einem Rechner ohne Peer-Zugriff ist **nicht belegt** (siehe Paket P8).
5. **Heterogene Karten (sm70 + sm75 im selben Lauf)**: Kerne werden zur Laufzeit je Gerät gewählt
   (`v2/csrc/sm70/kernels/common/device_caps.hpp:55-63`, genutzt nur in `skinny_moe_fp8.cu:988`), die Bibliothek ist für
   `70;75` gebaut (`v2/csrc/sm70/CMakeLists.txt:7`). Der Planer rechnet aber die ganze Plan-Hardware mit dem **ersten**
   gewählten Gerät (`v2/crates/onecat-plan/src/plan.rs:402` `let first = selected_hw[0]`), und
   `ArchBackend::from_compute_capability` kennt (7,5) nicht (`backend.rs:29-37`; nur von `doctor.rs:74` benutzt).
6. **NVFP4-Skalenformat `csf_32x2_v1`** (komprimierte Block-Skalen mit Ausnahmelisten) ist ein GLM-Sonderformat des
   Checkpoints; V2 kennt es nicht (`grep -rli "csf_32\|csf32"` über `crates csrc docs`: nichts). V1 expandiert es beim Laden
   in Bit-Ebenen (S5/S6) oder ein Skalenraster. Ohne Entkodierer im Rust-Packer lässt sich der Checkpoint nicht lesen.
7. **KDA ist nicht GDN**: V2 hat nur Gated DeltaNet mit Skalar-Gate je Kopf (`v2/csrc/sm70/include/onecat/ops_ssm.h:24-25`
   `a_log [num_v_heads]`). KDA braucht ein Gate je Kanal der Schlüsselachse; die GDN-Kerne sind Vorlage, aber nicht
   wiederverwendbar (neue Kerne).

## 1. Modellsteckbrief (aus der Checkpoint-Config)

| Größe | Wert | Beleg |
|---|---|---|
| Hidden / Vokabular | 4096 / 154 880, nicht gekoppelt | `config.json` text_config |
| Schichten | 45: KDA 34 (`kda_layers`), Sparse-MLA 11 (`full_attn_layers` 3,7,…,43); MLP: 3 dicht, 42 MoE | `layer_types`, `mlp_layer_types`, `first_k_dense_replace` 3 |
| MLA | 64 Köpfe, q_lora 1536, kv_lora 512, qk_nope 256, rope 0, v 256 | `config.json`; absorbierte Form: `v1/.../sm70/sparse.py:86-108` (Kopfgröße 512, NoPE-Pflicht) |
| Indexer (DSA) | 32 Köpfe, Kopfdim 128, topk 2048, `index_kpool` 4 (Pool aus 4 Einträgen), Tail immer gewählt | `config.json` `index_*` |
| KDA | 64 Köpfe, Kopfdim 128, Faltung 4, Gate-Untergrenze −5,0 | `linear_attn_config` |
| MoE | 288 Experten, 8 je Token, 1 geteilter, Sigmoid, noaux_tc-Bias, Skalierung 2,5, Router fp32, swiglu_limit 10 | `config.json` |
| mHC | 4 Ströme, 20 Sinkhorn-Schritte, eps 1e-6 | `hc_mult`, `hc_sinkhorn_iters`, `hc_eps` |
| Quantisierung (`hf_quant_config`/`quantization_config`) | Experten NVFP4 (`csf_32x2_v1`, 42 Schichten), KDA q/k/v/o und Dense-MLP und lm_head MXFP8 (Block [1,32]), MLA-Projektionen und geteilte Experten FP8 Block 128 (`FP8_PB_WO`), Indexer-Projektionen MXFP8, Vision-MLP W4A16_NVFP4 | `quantization_config.quantized_layers` (ausgezählt) |
| Produktion | TP1, PP5 (Partition 14,7,7,7,10), KV fp8_e4m3, Kontext 524 288, 1 Sequenz, Chunk 1024 (512 bei kurzen Prompts), DFlash2 k=6 greedy, adaptive Prüflänge, `mla_kv_b_skinny`, `pp_pack_handover`, Einbettung per UVA im Host, Tool-Parser `glm47`, Reasoning `deepseek_r1` | `llama-swap/config.yaml:208-241` |
| Drafter | 5 Qwen3-artige Schichten, Hidden 4096, 32/8 Köpfe, Gleitfenster 2048, `block_size` 8, Faltung (`conv_group_size` 16, Kernel 2), Selektor (Rang 256, top-k 16), Ziel-Schichten 5,14,24,33,42, FP8 Block 128 | Drafter-`config.json` |

## 2. V1-Inventur (Dateien, Zeilenbereiche, Aufgabe, Sprache, Größe)

GLM-eigener Python-Baum: `v1/vllm/models/glm5next/` = 7 093 Zeilen in 11 Dateien. Darüber hinaus benutzt der GLM-Pfad
geteilte Teile (DeepSeek-V4-SM70-Indexer, GDN/KDA-Triton-Kerne, TurboMind-NVFP4-Kerne, mHC-Kerne, Scheduler). Die
Zuordnung „GLM benutzt X“ stammt aus Importen und Aufrufketten (Quelltext), **nicht aus einem Laufzeit-Trace**.

### 2.1 Modell, Konfig, Lader

| # | Komponente | Datei:Zeilen | Sprache | Zeilen |
|---|---|---|---|---|
| 1 | Config-Klasse (Felder, Alias `hc_mult`, `mla_use_nope`, `linear_attn_config`, `layer_types`) | `v1/vllm/transformers_utils/configs/glm5_next.py:1-404` | Python | 404 |
| 1 | Registrierung | `v1/vllm/model_executor/models/registry.py:140, 441-443, 681` | Python | – |
| 2 | Embedding (VocabParallel, UVA-Auslagerung, PP-Replik für DFlash) | `v1/vllm/models/glm5next/nvidia/model.py:859-905` | Python | ~50 |
| 3 | LM-Kopf (MXFP8 gehalten), Logits, Top-k | `model.py:1394-1430, 1497-1514, 1688-1713` | Python | ~80 |
| 4 | Decoder-Schicht (Aufteilung KDA/MLA, Norm, MLP/MoE-Wahl, mHC-Ablauf) | `model.py:370-803` | Python | 434 |
| 5 | Gesamtmodell: Top-k-Puffer, PP-Schleife, Aux-Zustände für DFlash | `model.py:809-1163` | Python | 355 |
| 6 | Gewichtslader (KDA-Zuordnung, MXFP8-Dequant, FP8-Block-Dequant, Indexer-wk) | `model.py:1164-1393, 1661-1869` | Python | ~420 |
| 7 | Bild-Variante, Mamba-Zustandsform | `model.py:1531-1660` | Python | 130 |

### 2.2 MLA, Indexer (DSA), Kpool, KV

| # | Komponente | Datei:Zeilen | Sprache | Zeilen |
|---|---|---|---|---|
| 8 | MLA-Projektionen (fused qkv_a bleibt BF16, q_a-Norm, q_b, kv_a-Norm, kv_b, o_proj) | `glm5next/nvidia/attention.py:434-639` | Python | 206 |
| 9 | kv_b-Absorption (W_UK_T, W_UV, Batch-GEMM je Kopf) | `v1/vllm/model_executor/layers/attention/mla_attention.py:852-1041`; `mla_kv_b_skinny.py:1-165` | Python, Triton | ~190 + 165 |
| 10 | Sparse-MLA-Attention (latente Anfrage 512, Gather der Top-k, Scores/Softmax per GEMM, blockweiser Prefill 16 Token) | `glm5next/sm70/sparse.py:47-374`; Kerne `glm5next/sm70/fp8_kv.py:20-455` | Python, Triton | 374 + 455 |
| 11 | Paketierter FP8-KV: 512 Byte e4m3 + 8 Zweierpotenz-Skalen je 64 | `fp8_kv.py:13-18, 20-57` | Triton | – |
| 12 | Indexer-Vorlauf (Q-Projektion, fp32-Kopfgewichte, K-LayerNorm, FWHT-128 mit FP8/FP16-Quantisierung, Pad auf 32 Köpfe) | `attention.py:60-90, 228-432` | Python, Triton | ~240 |
| 13 | FWHT-128, Quantisierung, Kpool-Kompression (Softmax-Gate + APE), Tail-Seed, Decode-Update, Pool→Token-Expansion mit Tail | `glm5next/nvidia/ops/kpool_compress.py:30-1086` | Triton | 1 086 |
| 14 | Indexer-Operator (Prefill/Decode-Logits, Top-k, Tail, Einfügen) | `v1/vllm/model_executor/layers/sparse_attn_indexer_kpool.py:63-1087` | Python, Triton | 1 087 |
| 15 | Indexer-Logits auf sm70/sm75 (ReLU-gewichtete Kopfsumme, fp16-Anfrage, Triton und cuBLAS; Turing-Kern) | `v1/vllm/models/deepseek_v4/sm70/indexer.py:1-1346`; `v1/csrc/sm70_turbomind/ops/indexer_prefill_scores_sm75.cu` (368) | Triton, CUDA | 1 346 + 368 |
| 16 | Top-k-Auswahl (Radix, kompakt) | `v1/csrc/persistent_topk.cuh`; `compact_half_topk_sm70.cu` (632); `sm70_topk_gather.py` (224) | CUDA, Python | ~900 |
| 17 | KV-Spezifikation Index-Cache und Tail-Cache | `attention.py:92-226`; `v1/vllm/v1/kv_cache_interface.py:433, 722-745`; `v1/vllm/v1/attention/backends/mla/indexer.py:158-400` | Python | ~500 |
| 18 | KV-Gruppen/Tensorplan für Hybrid (MLA + Indexer + Mamba + Tail) | `v1/vllm/v1/core/kv_cache_utils.py:1687-1960, 2406, 3296`; `single_type_kv_cache_manager.py:1078-1190, 1848`; `v1/vllm/platforms/cuda.py:158, 415-423` | Python | ~450 |

### 2.3 KDA (lineare Attention)

| # | Komponente | Datei:Zeilen | Sprache | Zeilen |
|---|---|---|---|---|
| 19 | KDA-Schicht (Eingabeprojektionen q,k,v,b,f_a,f_b,g_a,g_b als MXFP8 oder BF16, Zustandsformen, Weiche Spec/Nicht-Spec) | `glm5next/nvidia/kda.py:266-1290` | Python | 1 025 |
| 20 | KDA-Rechenkerne (fused recurrent für Decode/Verify, Chunk-Prefill WY, Gate, Gate-Cumsum, gated RMSNorm mit Sigmoid) | `v1/vllm/model_executor/layers/fla/ops/kda.py:53-1782`; `kda_glue.py` (209); `fused_recurrent.py` (750); `fused_sigmoid_gating.py` (910) | Triton | ~3 650 (davon KDA-spezifisch ~1 800, ungeprüft) |
| 21 | Kurzfaltung q/k/v (Kernel 4) und Zustand | `kda.py:140-190, 777-1000` (Aufruf von `causal_conv1d`) | Python, Triton | ungeprüft |
| 22 | Mamba/Hybrid-Zustandsverwaltung, Spec-Verify-Zurückrollen | `v1/vllm/model_executor/layers/mamba/gdn/*`, `v1/vllm/v1/attention/backends/gdn_attn.py` (2 330) | Python | ungeprüft (geteilt) |

### 2.4 mHC, Dense, MoE

| # | Komponente | Datei:Zeilen | Sprache | Zeilen |
|---|---|---|---|---|
| 23 | mHC pre/post/fused post-pre/Broadcast/`hc_contract` | `v1/vllm/model_executor/layers/mhc.py` (477); `kernels/mhc/triton.py:1-888` (SM70-Staging, Pre-Norm, Post); `kernels/mhc/tilelang.py:18, 173, 438, 662` (Weiche `_is_exact_sm70_glm_mhc`) | Python, Triton | ~1 600 |
| 24 | Dense-MLP der Schichten 0–2 (MXFP8, SwiGLU mit Grenze 10) | `model.py:189-240` | Python | 52 |
| 25 | Router (GateLinear fp32, Sigmoid, noaux_tc-Bias, Skalierung 2,5, 8 aus 288) | `model.py:242-367`; `v1/vllm/model_executor/layers/fused_moe/sm70/routing.py` (253) | Python, Triton | ~600 |
| 26 | NVFP4-Experten Decode (TurboMind „skinny“, Slots, kompakte Gruppen, GLM-Weichen `_use_glm53_*`) | `v1/vllm/model_executor/layers/quantization/nvfp4_sm70_moe.py:201, 595, 611, 730-2111`; `fused_moe/experts/skinny_sm70_moe.py` (1 674); `fused_moe/sm70/fp4_decode_gemv.py` (906); CUDA `skinny_moe_qpn_sm70.cu` (6 490), `nvfp4_grouped_decode_sm70.cu` (1 054), `nvfp4_qpn2_sm70.cu` (3 048), `nvfp4_qpn4_sm70.cu` (1 348) | Python, CUDA | ~16 000 (geteilt) |
| 27 | NVFP4-Experten Prefill (Gruppen-GEMM) | `fused_moe/sm70/fp4_prefill_grouped.py` (845); `fused_moe/experts/skinny_moe_triton.py` (257, Triton-Gruppen-GEMM) | Triton | ~1 100 |
| 28 | Skalenformat `csf_32x2_v1` → S5/S6-Bit-Ebenen oder Raster | `quantization/utils/csf32_scales.py` (229), `csf32_expand.py` (246), `s5_scales.py` (150); CUDA `csf32_expand_sm70.cu` (207); Entwurf `fused_moe/sm70/weight_codec.py` (75), `fp4_codec.py` (260) | Python, CUDA | ~1 170 |
| 29 | Geteilter Experte (FP8 Block 128, ohne Gate) und dichte MXFP8-Linears (QPN8) | `model.py:242-340`; `v1/vllm/_sm70/linear.py` (2 349); `quantization/sm70_turbomind.py` (1 066); CUDA `fp8_qpn8_sm70.cu` (5 859), `fp8_qpn8_mma_sm75.cu` (429) | Python, CUDA | ~9 700 (geteilt) |

### 2.5 PP, Spekulation, Sampler, Server

| # | Komponente | Datei:Zeilen | Sprache | Zeilen |
|---|---|---|---|---|
| 30 | PP-Übergabe (Zustand `hidden`,`residual`,`post`,`comb`, Aux-Zustände; `glm_pp_mhc_materialize`) und Ein-Nachricht-Übergabe | `model.py:1066-1163`; `v1/vllm/v1/worker/gpu/pp_pack.py` (245); `v1/vllm/config/kernel.py` (Schalter `pp_pack_handover`, `glm_pp_mhc_materialize`) | Python | ~450 |
| 31 | DFlash2-Drafter-Modell (Qwen3-Bauart, FP8, Gleitfenster, Faltung, Selektor) | `v1/vllm/model_executor/models/qwen3_dflash2.py` (2 065); CUDA `dflash2_fp16_m8_sm70.cu` (7 618) | Python, CUDA | ~9 700 |
| 32 | DFlash2-Runner (Aux-Zapfen der Zielschichten, Kontext-KV, Runden, Graphen, Nachschlagen, Ngram) | `v1/vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py` (2 161), `sampler_graph.py` (1 443), `sparse_rejection.py` (747), `lookup.py` (336), `ngram_assist.py` (162); `config/sm70_dflash2.py` (570) | Python, Triton | ~5 400 |
| 33 | Adaptive Prüflänge | `v1/vllm/config/kernel.py:762-835, 1973`; `v1/vllm/v1/core/sched/adaptive_verify.py` | Python | ungeprüft (Größe) |
| 34 | Sampler (kompaktes Top-k-Ziel für Greedy-Entwürfe) | `v1/vllm/v1/worker/gpu/spec_decode/sm70_sparse_target.py` (1 116) | Python, Triton | 1 116 |
| 35 | MTP-Schicht (nicht in Produktion, DFlash2 ersetzt sie) | `glm5next/nvidia/mtp.py` (426); `nvidia/ops/fused_eh_norm.py` (77) | Python, Triton | 503 |
| 36 | Vision-Turm (24 Blöcke, Hidden 1024, Merger, W4A16-NVFP4-MLP) und Prozessor | `glm5next/nvidia/multimodal.py` (839); `v1/vllm/transformers_utils/processors/glm5next.py` (1 017) | Python | 1 856 |
| 37 | Tool-Parser `glm47` / Reasoning `deepseek_r1` | `v1/vllm/tool_parsers/glm47_moe_tool_parser.py` (40) auf `glm4_moe_tool_parser.py` (497); `v1/vllm/reasoning/deepseek_r1_reasoning_parser.py` (67) | Python | ~600 |
| 38 | Teil-Präfix-Cache (`--partial-prefix-cache`), Präfix-Cache | `v1/vllm/v1/core/kv_cache_manager.py`, `scheduler.py` (Treffer für `partial_prefix_cache`; Zeilen nicht einzeln erfasst) | Python | ungeprüft |

Nicht gesichtet: `v1/vllm/models/sampling_defaults.py`, AIfred-seitige Parameter.

## 3. V2-Bestand (was wiederverwendbar ist)

### 3.1 Regeln (CI-bindend)
`v2/docs/contributing/1cat-v2-architecture.md:289-304` und `v2/docs/design/v2-codebase-guide-and-roadmap.md:138-156, 221-245`:
Rust-Dateien ≤ 800 Zeilen (außer `onecat-sys`), CUDA ≤ 1 500, C-ABI-Header ≤ 800; kein Python, kein libtorch; `unsafe` nur
in `onecat-sys`/`onecat-ops`; keine `getenv()` in Kernen; C-ABI-Namen ohne Modell- oder Formpräfix, deskriptorbasiert; ABI-Gleichschritt
an **drei** Stellen (`csrc/sm70/runtime/abi_layout.cpp`, `csrc/sm70/tests/test_abi_layout.cu`,
`crates/onecat-sys/src/abi_layout_tests.rs`); `max_lmem == 0 B`; `EngineConfig` ≤ 25 Felder; Kerne nur in den acht Familienordnern
`kernels/{common,gemm,attention,moe,norm_quant,ssm,spec_decode,vision}`; Turing-Kerne als `<op>_sm75.cu`
(`CMakeLists.txt:56-66`), Auswahl über `device_caps.hpp`.

### 3.2 Modellfamilien und Blöcke
- Familien: `llama_qwen`, `qwen35_dense`, `qwen4_moe`, `deepseek_v41`, `gemma4`, `inkling2` (`v2/crates/onecat-models/src/`).
- Gemeinsame Blöcke (`blocks/`): `kv_arena.rs` (509), `step_io(_ring).rs`, `lm_head*.rs`, `dense_ops.rs` (763), `moe_dispatch/`
  (745+241), `gdn_pool.rs` (544) mit Prefix-Schnappschuss und Verify-Rückrollen, `spec_driver.rs`, `spec_selector.rs` (445),
  `graph_runner.rs` (418), `dflash2/*` (3 540 Zeilen: weights, ctx_kv, forward, round, capture), `vision_bridge.rs`.
- Familien-Klebecode für DFlash2 bei Qwen4: `qwen4_moe/dflash2_{capture,ctx_kv,forward,round,weights}.rs` = 2 773 Zeilen
  (Größenordnung für den GLM-Klebecode).

### 3.3 Kerne (`v2/csrc/sm70/kernels`, 1 504 Kerne laut Handbuch; hier die für GLM relevanten Familien)
- `attention/`: `mla_attn_hmma.cu` (1 381, MLA K==V, Kopfgruppen zu 8 Köpfen, Fenster+Sink+Top-k), `mla_dcp_int8.cu` (1 113),
  `mla_indexer*.cu` (777/1 272/1 092/995; ReLU-gewichtete Kopfsumme, Idx-Dim 128, 8 oder 32 Köpfe, Top-k 512 oder 2048:
  `ops_attention_mla.h:87-152`), `qsa_*.cu`, `paged_attention*.cu`, `dflash2_ctx_attn.cu` (1 417).
- `ssm/`: `gdn_decode.cu`, `gdn_verify.cu`, `gdn_chunk_prefill.cu` (Skalar-Gate).
- `moe/`: `moe_router*.cu` (Softmax/Sigmoid/Sqrtsoftplus, `e_score_bias`, Skalierung: `ops_moe.h:17-29`, `moe_router.cu:1098-1135`),
  `skinny_moe_nvfp4*.cu` (Decode, Prefill BM96×BN128 HMMA884, `swiglu_limit`: `ops_moe.h:318-346`), `skinny_moe_fp8*.cu`,
  `skinny_moe_fp8_prefill_sm75.cu` (einziger Turing-Kern bisher).
- `gemm/`: `fp8_qpn8_*`, `dense_fp8_qpn8_sota.cu`, `nvfp4_qpn2_sota.cu`, `fp16_cublas.cu`, `fp16_m8_packed.cu`, LM-Köpfe
  (`ops_gemm.h:367-398` Argmax/Top-k als INT8/INT4-QPN).
- `norm_quant/`: `rmsnorm.cu` (inkl. gated mit **SiLU**: `ops_norm_quant.h:44-46`; SwiGLU mit Grenze: `:48-52`), `hc_*` (mHC:
  `ops_norm_quant.h:300-410`, Sinkhorn-Iterationen als Parameter).
- `spec_decode/`: `sampler.cu`, `rejection_sampler.cu`.

### 3.4 PP und Multi-Karten
- PP-Stufen laufen als Prozess je Stufe mit TCP-Steuerkanal und NCCL (`pp_worker/mod.rs:1-6`, `stage_worker.rs:197`,
  `coordinator.rs:47-72`), Übergabepayload pro Token = `hc × hidden` FP16 + Skalen (+ optionale Felder) (`deepseek_v41/pp_io.rs:15-34`).
- Probe `1047050` (Host-Speicher-Mesh für PCIe ohne Peer-Zugriff, Umgebungsvariablen, „nicht für Upstream in dieser Form“):
  betrifft die Allreduce-Puffer (TP), nicht die PP-Übergabe.
- Aufteilung von Packs je Stufe: `compute_stage_layer_range` (`pack_dsv41.rs:121`), `rebalance_pp.rs` (nur DeepSeek).

### 3.5 Turing
Bibliothek `70;75` (`CMakeLists.txt:7`). Allgemeine Kerne laufen auf Turing als HMMA.884 (`CMakeLists.txt:6`), eigener sm75-Kern bisher
nur FP8-Block-128-MoE-Prefill mit `mma.m16n8k8` (`mma_sm75.cuh:1-50`, `skinny_moe_fp8_prefill_sm75.h`). V1 hatte eigene Turing-Kerne
für den GLM-Pfad: `indexer_prefill_scores_sm75.cu` (368), `paged_prefill_attention_sm75.cu` (531), `fp8_qpn8_mma_sm75.cu` (429)
(Portiervorlagen).

## 4. Lückenliste (V1-Komponente → Status in V2)

Legende: vorhanden = wiederverwendbar ohne Kernänderung; teilweise = Vorlage/Kern vorhanden, Anpassung nötig; fehlt = neu zu bauen;
entfällt = im GLM-Pfad nicht nötig. Spalte sm75: ob für Turing ein eigener Kern nötig ist (Standard: der HMMA.884-Weg des
V2-Generikums läuft; „eigener Kern“ = Messung erwartet Bedarf, nicht belegt).

| # | V1-Komponente | Status | V2-Datei oder Zielort | Begründung / Beleg | sm75 |
|---|---|---|---|---|---|
| 1 | Config, Familie, Planer-Felder | fehlt | `onecat-plan/src/model_config.rs` (+`capabilities.rs`, `LayerKind`: 36-41) | keine GLM-Familie; Erkennung fällt auf Qwen35Dense (`:469-490`); `LayerKind` kennt `LinearAttention`, `MlaAttention` (`:36-41`), aber nicht `KDA` vs `GDN` | – |
| 2 | Embedding (Host-Auslagerung) | teilweise | `ops_norm_quant.h:17` `embedding_lookup`; Host-Zeilen-Leser vorhanden bei PLE/Engram (`qwen4_moe/ple_prefetch.rs`, `deepseek_v41/engram_io.rs`) | Zeilenzugriff aus Host-Speicher existiert als Muster, nicht für die Hauptembedding | nein |
| 3 | LM-Kopf (MXFP8, 154 880 × 4096) | teilweise | `blocks/lm_head*.rs`, `ops_gemm.h:367-398` | Kopf und Argmax/Top-k als INT8/INT4-QPN vorhanden; MXFP8 → FP16 bzw. INT8-QPN8 beim Packen (Vorbild `pack_inkling2_layers.rs:173`) | nein |
| 4 | Norm (RMSNorm, fused add) | vorhanden | `ops_norm_quant.h:24-48` | – | nein |
| 5 | RoPE | entfällt | – | NoPE-MLA, kein RoPE im Indexer (`attention.py:255, 363`) | – |
| 6 | MLA-Projektionen (q_a, q_b, kv_a, o) | teilweise | `blocks/dense_ops.rs`, `deepseek_v41/mla_proj.rs` (504), `qpn8` | Kerne da (FP8 Block 128, FP16); Form 64×256 und fused qkv_a mit 2 624 Zeilen (bleibt BF16, `model.py:421` Kommentar) ist neu | nein |
| 7 | kv_b-Absorption (W_UK_T, W_UV je Kopf, 64 × 256 × 512) | fehlt | neuer Kern in `kernels/gemm/` (Batch-GEMM je Kopf, Zeilen 1–8) | V2-MLA kennt keine absorbierte Aufwärtsprojektion (DeepSeek-V4.1: `wq_b` liefert direkt 512): kein Treffer für `strided`/`batched` in `fp16_cublas.cu`/`ops_gemm.h` | evtl. (V1 hatte Tile je Karte: `mla_kv_b_skinny.py:~50`) |
| 8 | Sparse-MLA-Attention (latent 512, Top-k ≤ 2051, 64 Köpfe) | teilweise | `mla_attn_hmma.cu` (K==V, Kopfgruppen zu 8, Top-k, Fenster, Sink) | `mla_dcp_int8` verlangt `local_q_heads == 16` (`mla_dcp_int8.cu:1016`); fp16-Pfad `onecat_attn_mla_fp16` hat variable Kopfzahl (`ops_attention.h:497`); Fenster/Sink/InvRoPE entfallen bei GLM | ja, Prefill (V1: `paged_prefill_attention_sm75.cu`) |
| 9 | KV-Latent-Layout und -Zuteilung | teilweise | `ops_attention_mla.h:54-72` (INT8 je 64 + FP32-Skalen), `blocks/kv_arena.rs` | GLM: e4m3 + Zweierpotenz-Skalen (`fp8_kv.py:13-18`), V2: INT8 + FP32-Skalen. Gleiche Gruppenstruktur 8 × 64, anderer Code; Qualitätsvergleich nötig | nein |
| 10 | Indexer-Vorlauf (Q-FWHT-128, K-LayerNorm, fp32-Kopfgewichte, Kpool-Gate) | fehlt | neu in `kernels/attention/` (Anschluss an `mla_indexer*.cu`) | nicht gefunden (gesucht: `fwht`, `hadamard`, ohne Groß-/Kleinschreibung, in `v2/csrc` und `v2/crates`) | nein |
| 11 | Indexer-Logits (ReLU-Kopfsumme, 32 Köpfe, Dim 128) | teilweise | `mla_indexer.cu:1-30`, `ops_attention_mla.h:87-117` | gleiche Formel (`max(0, q·k)·w` über Köpfe), 32 Köpfe erlaubt (`:93`); Schlüssel INT8 + 2 FP32-Skalen statt FP8-Zeile + Skala; fp32-Gewichte vorhanden (`q_weights_fp32`) | ja (V1 hatte `indexer_prefill_scores_sm75.cu`) |
| 12 | Kpool-Kompression (Softmax-Gate + APE, 4er-Pool, Tail-Cache) | fehlt | neu `kernels/attention/` + Zustandsblock | nächstes Gegenstück: `onecat_attn_c2_pool_norm_fp16` (`ops_attention.h:405-419`, Verhältnis 2, DeepSeek-Bauart) – Semantik verschieden; ungeprüft | nein |
| 13 | Top-k auf Pool-Ebene + Pool→Token-Expansion + Tail | teilweise | `mla_indexer_topk.cu` (Top-k 512 oder 2048: `ops_attention_mla.h:139`) | Radix-Top-k vorhanden; Expansion und Tail-Anhang (`kpool_compress.py:887-1086`) fehlen | nein |
| 14 | KDA-Projektionen (6 Teile, MXFP8/BF16) | teilweise | `ops_gemm.h:236` `gemm_fp16_multi5`, `blocks/dense_ops.rs` | Mehrfach-GEMM vorhanden (fünf Ausgaben); sechs Ausgaben und Aufteilung neu | nein |
| 15 | KDA-Kurzfaltung q/k/v | teilweise | `ops_ssm.h:77-` (`sconv`), in GDN-Kerne eingebaut (`gdn_decode.cu:1-11`) | Faltung steckt in `gdn_forward`; getrennt je q, k, v nicht | nein |
| 16 | KDA-Kerne (Decode, Verify, Chunk-Prefill, Gate je Kanal) | fehlt | neu `kernels/ssm/kda_*.cu` (Vorlage `gdn_decode/verify/chunk_prefill`, je 1 136 / 1 498 / 1 484 Zeilen) | Skalar-Gate in V2 (`ops_ssm.h:24-25`); KDA-Kern braucht Kanal-Gate (`fla/ops/kda.py:53-110`, `kda_gate_fwd_kernel` 1652-) | ja (Chunk-Prefill; V2-GDN-Prefill hat Turing-Zweig `gdn_chunk_prefill.cu`, ungeprüft wie weit) |
| 17 | KDA-Ausgabe (gated RMSNorm **Sigmoid**, o_proj) | teilweise | `ops_norm_quant.h:44-46` | V2 `rms_norm_gated` multipliziert mit SiLU(z); KDA nutzt Sigmoid (`kda.py:513` `FusedRMSNormGated(..., activation="sigmoid")`) → Aktivierung wählbar machen | nein |
| 18 | KDA-Zustandspool (conv + rekurrent, Spec-Rückrollen, Präfix-Schnappschuss) | teilweise | `blocks/gdn_pool.rs` (544), `gdn_pool_replay.rs`, `GdnPoolConfig` (`:52`) | Pool ist je Schicht form-parametriert (`GdnLayerStorage` `:31-35`); KDA-Zustand 64 × 128 × 128 fp32 je Schicht (Rechnung, ungeprüft gegen Pool-Konfig) | nein |
| 19 | mHC (pre, post, fused, Broadcast, Contract) | teilweise | `ops_norm_quant.h:300-410`, `crates/onecat-ops/src/mhc.rs`, `hc_mix.cu` | Sinkhorn 20, FP32-4-Strom vorhanden; die DeepSeek/Qwen4-Pfade sind auf TP4 (`hc_1hop_tp4*`) ausgelegt, der TP1-Weg `hc_mixes_fp32`/`hc_transition_fp32` ist allgemein, aber Gewichtsform GLM (`hc_*_fn` 24 × 16 384, Skalen) und `post_mult 2,0` fest einkompiliert (`hc_mix.cu:275`) prüfen. `mhc_tau`/`hres_vwnstyle` sind in V1 ungenutzt (`model.py:477` Zuweisung, sonst kein Treffer) | nein |
| 20 | mHC-Zustand über PP-Grenzen | teilweise | `deepseek_v41/pp_io.rs:15-34`, `onecat_tensor_pack_fp32_to_fp16_scaled` (`ops_norm_quant.h:420`) | Muster vorhanden (Ströme als FP16 + Skalen); GLM: Option „materialisiert“ (`model.py:918-923, 1118-1124`) oder gepackt | nein |
| 21 | Dense-MLP Schichten 0–2 (SwiGLU-Grenze 10) | vorhanden | `ops_norm_quant.h:48-52` (Grenze), `dense_ops.rs` | Quant MXFP8 → beim Packen | nein |
| 22 | MoE-Router (Sigmoid, Bias, Skalierung, 288/8, Router fp32) | teilweise | `moe_router.cu:1098-1135` (allgemeiner Pfad), `ops_moe.h:17-29` | Allgemeiner Pfad deckt Sigmoid + Bias + Skalierung; der schnelle Pfad ist nur 256/8 (`:1128-1129`); 288 Experten über den allgemeinen Pfad (Schleife `e += 256`: `moe_router_generic.cuh:38`) – Tempo ungeprüft | nein |
| 23 | NVFP4-Experten Decode (H 4096, I 2048, 288, k 8) | teilweise | `skinny_moe_nvfp4*.cu` (623/1 053) | getunte Fälle nur H 2048 und 2560 (`skinny_moe_nvfp4_w2.cu:74-77, 735-753`); W13 allgemein (`skinny_moe_nvfp4.cu:512-520`, H%16, I%32); der Ein-Kern-Pfad für M ≤ 8 ist auf H ≤ 2560 festgelegt (Static-Assert `:74-75`), der Arbeitsbereichspfad gilt für jedes H%32 (`:800-900`, `total_tiles = H >> 5`); für H 4096/I 2048 fehlen getunte Fälle, Tempo ungeprüft | nein (HMMA.884) |
| 24 | NVFP4-Experten Prefill | teilweise | `skinny_moe_nvfp4_prefill.cu` (1 495) | allgemein „H%32, I%32, k≤32“ (`:4`), BM96/BN128 Volta; Turing-m16n8k8-Zweig für NVFP4 fehlt (nur FP8: `skinny_moe_fp8_prefill_sm75.cu`) | ja (Hauptkandidat) |
| 25 | NVFP4-Skalenformat `csf_32x2_v1` / S5 / S6 | fehlt | `onecat-weights` (neuer Entkodierer) | nicht gefunden (gesucht: `csf`, `csf32` in `crates csrc docs`); V1-Referenz `csf32_scales.py:1-60`, `s5_scales.py:1-30`; V2-Kern erwartet RAW-E2M1 + FP8-Skala je 16 (`ops_moe.h:303-316`) | nein |
| 26 | Geteilter Experte (FP8 Block 128) und Kombination | teilweise | `skinny_moe_nvfp4_w2.cu` (Eingänge `shared_act`/`shared_down_w` als FP16: `ops_moe.h:346-352`), `qpn8` | V2 fügt den geteilten Experten FP16 ein; GLM liefert FP8 Block 128 → beim Packen nach FP16 oder getrennter FP8-GEMM | nein |
| 27 | PP5 über fünf Einzelkarten | teilweise | `pp_worker/*` (10 009 Zeilen), `capabilities.rs:79-83` | nur DeepSeek-Familie freigegeben; Mehrknoten-Aufbau (TCP + IB-NCCL); unbelegt: Fünf Stufen auf einem Rechner, TP1 je Stufe, kein Peer-Zugriff, ungleiche Karten | ja (je Stufe Kernwahl) |
| 28 | DFlash2-Drafter (Modell, Gewichte) | vorhanden/teilweise | `blocks/dflash2/weights.rs:75-114` (Block 8, Faltung, Gleitfenster, Zielschichten ≤ 8), `pack_dflash2.rs` | Meta enthält alle GLM-Felder inkl. Selektor? (`spec_selector.rs` 445); FP8-Block-128-Drafter und Hidden 4096: ungeprüft | nein |
| 29 | DFlash2-Runner und Aux-Zapfen | teilweise | `blocks/dflash2/*`, Klebecode je Familie (Vorbild `qwen4_moe/dflash2_*.rs`, 2 773 Zeilen) | Zapfen auf PP-Stufen verteilt (Zielschichten 5,14,24,33,42 liegen auf Stufen 0–3, Drafter bei Stufe 4): `stage_step_spec.rs` (435) für DSpark; GLM-Fall neu | nein |
| 30 | Adaptive Prüflänge | vorhanden | `scheduler/adaptive_spec.rs`, `pp_worker/adaptive_verify.rs` (270) | Parameter ρ, Prior: anpassen | nein |
| 31 | Sampler / Zurückweisung | vorhanden | `kernels/spec_decode/sampler.cu`, `rejection_sampler.cu` | kompaktes Top-k-Ziel (V1 `sm70_sparse_target.py`) ist Optimierung, nicht Pflicht | nein |
| 32 | MTP-Schicht | entfällt | – | Produktion nutzt DFlash2; V2-Regel „`--dflash2-dir` überspringt eingebettete MTP“ (`architecture.md:335`) | – |
| 33 | Vision (Turm, Merger, Prozessor) | teilweise | `onecat-vision/src/tower.rs` (695), `arch.rs:8-14` (QwenVl, DeepSeekVl, SiglipLlava) | GLM-Turm ist GLM4V-Bauart (Merger mit Faltung, Teilrotation 0,5: `multimodal.py:462-466`); W4A16-NVFP4-MLP | ja (nur falls ViT-Kerne HMMA.884-fremd, ungeprüft) |
| 34 | Server-Parser / Template | teilweise | `parsers/reasoning.rs:27-29` (ThinkTag), `parsers/tools.rs:15-22` (`ToolParserKind`), `chat_template.rs` | Reasoning `<think>` vorhanden; Tool-Format `glm47` (`<tool_call>name<arg_key>…<arg_value>…`: `glm4_moe_tool_parser.py:68-82`) fehlt; `ParserFamily` (`parsers/mod.rs:~30`) kennt kein GLM | – |
| 35 | Lader/Packer (gemischte Quantisierung, Stufenpacks) | fehlt | `onecat-weights/src/pack_glm5*.rs` (neu), `auto_pack/detect.rs:257-` | Bausteine vorhanden: `hf_fp8.rs`, MXFP8-Dequant (`pack_inkling2_layers.rs:173`), NVFP4-Rohkopie (`pack_qwen4*`), Stufenbereich (`pack_dsv41.rs:121`); GLM-Namen (`model.language_model.layers.N…`, `kda`-Tensoren, Indexer, `index_kpool_compress_*`) neu | nein |
| 36 | Präfix-Cache / Teil-Präfix, Hybrid-Zustand | teilweise | `onecat-kv` RadixCache, `scheduler/hybrid_checkpoint.rs`, `qwen4_moe/hicache.rs` | KDA-Zustand und Kpool-Tail im Schnappschuss neu (Tail ist Pro-Anfrage-Ring: `single_type_kv_cache_manager.py:1078-1190`) | nein |
| 37 | CUDA-Graphen (Capture-Größe 7) und Warmup | vorhanden | `blocks/graph_runner.rs` | Verify-Formen aus `discrete_spec_capture_widths(k)` (`dflash2/mod.rs:29-41`) – k = 6 ergibt [6,3,1], Produktion fährt nur [7] (Anzahl Prüftoken 7) | nein |

## 5. Reihenfolge-Empfehlung (kleine, einzeln prüfbare Pakete)

Prinzip: zuerst das, was am meisten wiederverwendet wird; jede Stufe vergleicht gegen V1-Ausgaben (Dump je Schicht), nicht gegen den Gesamttext.
Keine Zeitschätzungen.

- **P0 Familiengerüst** (Rust, wenige Dateien): `ModelFamily::Glm5Next`, `detect_family`, `ModelConfig`-Felder (`layer_types`,
  `mlp_layer_types`, `linear_attn_config`, `index_*`, `hc_*`), `ModelCapabilities` (PP true, Lookahead false), `LayerKind::Kda`.
  Abnahme: `onecat plan` auf der echten `config.json` liefert einen Plan (Einheitentests wie `plan_tests.rs`).
- **P1 Packer A, nur Dense-Teil** (`onecat-weights`): Embedding, LM-Kopf, Norm, Dense-MLP 0–2, MLA-Projektionen, KDA-Projektionen,
  geteilte Experten aus MXFP8/FP8-PB/BF16 (Wiederverwendung `hf_fp8.rs`, MXFP8-Dequant). Abnahme: synthetische Safetensors wie
  `pack_inkling2_tests.rs`, dazu Bytevergleich einer echten Schicht gegen V1-Dequant.
- **P2 NVFP4-Experten-Packer mit CSF-Entkodierer**: `csf_32x2_v1` → FP8-E4M3-Skalen je 16 (zunächst Raster, Speicherbedarf
  messen; S5/S6 erst bei Speicherdruck). Abnahme: bitgleiche Skalen gegen `csf32_scales.py` (Referenz) für eine echte Schicht und
  Prüfsumme je Experte.
- **P3 MoE-Schicht auf einer Karte**: Router (288/8, Sigmoid, Bias, 2,5) + NVFP4-Decode/Prefill mit H 4096/I 2048 (neue
  Schablone `w2` ohne Fusionsgrenze 2560) + geteilter Experte. Abnahme: CTest gegen V1-Ausgabe der Schicht 3, `max_lmem == 0`.
  Kandidat zum Messen: Turing-NVFP4-Prefill (P9).
- **P4 KDA-Kerne**: neue Kerne `kda_decode`, `kda_verify`, `kda_chunk_prefill` (Kanal-Gate, Kurzfaltung q/k/v), Gated-Norm mit
  Sigmoid, Zustandspool aus `GdnPoolConfig`. Abnahme: CTest gegen V1 (`fused_recurrent_kda_fwd`, `chunk_kda`) mit Schicht-0-Eingabe,
  danach Spec-Verify mit Rückrollen.
- **P5 mHC TP1 und Schichten 0–2** (KDA + Dense + mHC): Ablauf `hc_pre`/`hc_post` mit GLM-Gewichten. Abnahme: Hidden-Vergleich der
  Schichten 0–2 gegen V1.
- **P6 MLA-Block ohne Indexer** (Kontext ≤ 2 048, Top-k trivial): kv_b-Absorption (Batch-GEMM je Kopf), Latent-Attention mit
  64 Köpfen, KV-Latent-Layout (INT8 V2 gegen FP8 V1 vergleichen: Qualität zuerst). Abnahme: Schicht 3 gegen V1 bei kurzem Kontext.
- **P7 Indexer + Kpool**: Q-FWHT, K-Norm, fp32-Kopfgewichte, Logits, Kompression mit Tail, Top-k auf Pool-Ebene, Expansion.
  Abnahme: gleiche Top-k-Mengen wie V1 auf einem 32k-Kontext, dann Langkontext.
- **P8 Mehrschichtiges Teilmodell, Pipeline**: `supports_pipeline_parallel` für GLM, Stufenpack (`--layer-split 14,7,7,7,10`),
  Übergabe mit mHC-Zustand, Planer ohne `selected_hw[0]`-Annahme (`plan.rs:402`), Kernwahl je Stufe (sm70 oder sm75), Prüfung
  der Peer-Lage (Übergabe ohne P2P). Abnahme: erst zwei Stufen auf V100, dann fünf; Textvergleich Greedy gegen V1 (kurz).
- **P9 Turing-Kerne** nach Messung: NVFP4-MoE-Prefill m16n8k8, Indexer-Scores, MLA-Prefill, KDA-Chunk-Prefill (V1-Turing-Kerne
  als Vorlage).
- **P10 DFlash2 für GLM**: Pack des Drafters, Klebecode (Aux-Zapfen auf Stufen 0–3, Drafter auf Stufe 4), Selektor, adaptive Prüflänge.
  Abnahme: Annahme je Position gegen V1.
- **P11 Server**: `glm47`-Tool-Parser, Reasoning, Chat-Template, `ParserFamily`; Stream-Regressionstests wie
  `stream_regression_tests.rs`.
- **P12 Präfix-Cache** (KDA-Zustand + Kpool-Tail im Schnappschuss) und Teil-Präfix.
- **P13 Vision** (GLM4V-Turm, Merger, W4A16-NVFP4).
- **P14 L0–L4-Abnahme** nach V2-Regeln (`architecture.md:342-345`): Hygiene 20/20, `audit-ptx --strict`, CTest, Greedy-Gleichheit
  (MTP aus gegen Spec, TP/PP-Aufteilungen), Qualitätsfragen, 256k/512k-Kontext.

## 6. Offene Punkte / nicht belegt

- Fünf-Stufen-PP auf einem Rechner mit TP1 je Karte, ohne Peer-Zugriff: im V2-Code nicht belegt (gesucht: `pp_size`, `LocalPpStagePool`,
  `pp_worker/mod.rs`); Prüfung in P8.
- Ob die V2-Kerne mit `num_q_heads` ≠ 16 laufen: `mla_dcp_int8` sperrt (`:1016`); `onecat_attn_mla_fp16` ungeprüft für 64 Köpfe.
- Laufzeit-Trace der tatsächlich genutzten V1-Kerne wurde nicht erhoben; Zuordnungen in §2.4 und §2.5 stammen aus Quelltext.
- FWHT/Hadamard in V2: Volltextsuche ohne Treffer (siehe Eintrag 10).
- KDA-Zeilenanteile in `fla/ops/kda.py` und die Größen von `adaptive_verify.py`, `sampling_defaults.py`, `partial_prefix_cache`-Stellen nicht erfasst.
- Qualitätsfrage INT8-Latent-KV (V2) gegen FP8-e4m3-Latent-KV (V1) offen; GLM-Qualität ist laut Projektregel nicht verlustbehaftet zu ändern.

## 7. Zählliste

V1-Komponenten (Tabelle §4, Nummern 1–37): **37**.

| Status in V2 | Anzahl | Nummern |
|---|---|---|
| vorhanden | 5 | 4, 21, 30, 31, 37 |
| teilweise | 23 | 2, 3, 6, 8, 9, 11, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 26, 27, 28, 29, 33, 34, 36 |
| fehlt | 7 | 1, 7, 10, 12, 16, 25, 35 |
| entfällt (im GLM-Pfad nicht nötig) | 2 | 5, 32 |
| Summe | 37 | |

Nummer 28 (DFlash2-Drafter) ist als „teilweise“ gezählt (in der Tabelle „vorhanden/teilweise“ wegen ungeprüfter FP8-Block-128-Gewichte).
