# Mistral 5 Nano auf 1Cat V2: Lückenliste für unsere Hardware (19.12.2026)

Modell: NemoChonk-Nano-95B-A7B-Preview (95,2 Mrd. Parameter, 6,7 Mrd. aktiv, Kontext 1 048 576).
Grundlage ist der Nano-Weg, den 1Cat main heute für SM70 eingebaut hat (`7672d11` #1934, `c961b11` #1943,
`55ecbfb` #1942, `1287944` #1953). Die Liste fragt nicht, was neu zu bauen ist, sondern was diesem Weg auf unserer
Hardware fehlt: Turing sm_75, PP, unsere Topologien, Kontext 1M, unsere Konventionen.

Kürzel: U = Lesebaum `/home/mp/Projekte/vllm-research/1Cat-V2-upstream` (detached auf `1287944`),
F = `/home/mp/Projekte/vllm-research/1Cat-V2-main`, Zweig `fork-v2` (Kopf `dc9886c`).
Alle Dateipfade ohne Präfix liegen unter `crates/` oder `csrc/sm70/` des jeweiligen Baums.
Marken: **belegt** (Quelle gelesen, Datei:Zeile), **abgeleitet** (aus Belegtem gerechnet oder geschlossen, nicht
gemessen), **offen** (nicht geprüft oder nicht prüfbar). Es wurde nichts gebaut, nichts gemessen, keine Karte benutzt.

## Vorbemerkung: Stand des Downloads und der Quellen

- Vom Checkpoint ist nur Shard 4 vollständig (3 314 684 526 B, 2036 Tensoren); Shard 1 bis 3 (19 285 / 22 578 /
  16 962 Tensoren) lagen beim Lesen noch im Download. Formen und Datentypen der GDP-, DSA-, Dense-, Einbettungs- und
  Bildtensoren sind deshalb **offen**; belegt sind nur Namen (Index `v2-build/nano-inventur/consolidated.safetensors.index.json`,
  60 861 Tensoren, `total_size` 63 283 851 710 B) und die Shapes aus Shard 4 (MTP-Experten, `output.weight`, Router, Latent-Projektionen).
- Die Mistral-Referenzimplementierung (vLLM-Fork von Mistral) liegt nicht lokal: in `/home/mp/vllm/venv` gibt es
  `mistral_common` 1.11.7 (kennt Tokenizer-Version v15) und `transformers` mit `mistral`, `mistral3`, `mistral4`, `pixtral`,
  `qwen3_next`, aber keinen Nano-Modellcode (**belegt**, Verzeichnisliste und grep nach nemochonk/deltaproduct/num_householder/wide_residual/shortcut_moe leer).
  Es gibt also keine Referenz-Logits. Die Referenz für Kerne ist 1Cats sm_70-Kern auf einer unserer V100 (Karten 1, 3, 4; **belegt** per `nvidia-smi`: Karte 0 und 2 Quadro RTX 8000 mit 49 152 MiB, Karte 1, 3, 4 Tesla V100 mit 32 768 MiB). Für den Gesamtlauf fehlt eine V100-Referenz: 1Cats Nano-Weg hat kein PP und TP2 auf zwei V100 lässt keinen Platz für KV (Z0 unten).
- Korrekturen an `v2-build/nano-inventur/BESTANDSAUFNAHME.md`: (1) Der Indexer ist nicht über 8 Schichten geteilt. Er hat eigene
  Gewichte in genau den 8 Attention-Schichten (Indizes 5, 12, 21, 30, 39, 48, 57, 64; **belegt** per Index-Auswertung);
  `dsa.sharing` "full" meint nur "je Attention-Schicht". (2) KV-Bedarf nicht 3 KB/Token, sondern etwa 6,4 KB/Token (unten, Abschnitt 2), weil
  K und V getrennt gespeichert werden (U `mistral5/buffers.rs:113-`, **belegt**).

## 1. Architektur mit allen Formen

| Größe | Wert | Marke / Quelle |
|---|---|---|
| Hidden / Sublayer / Vokabular | 3072 / 72 / 262 144 (Einbettung und Ausgabe BF16, nicht geteilt; `output.weight` (262144, 3072) BF16) | belegt: `params.json`, Shard-4-Kopf |
| Muster | `M-M-M*EMEMEM*...`: 32 M (Gated DeltaProduct), 28 E (MoE), 8 `*` (DSA), 4 `-` (Dense) | belegt: `params.json`, Index-Auswertung |
| Blockbild im Checkpoint | 40 Mixer-Blöcke, 32 FFN-Blöcke (28 MoE, 4 Dense); die E-Gewichte liegen unter dem Layer-Index des davorliegenden Mixers; Dense `-` bei 1, 3, 69, 71 | belegt: Index |
| M-Schicht (GDP) | 24 qk-Köpfe à 128, 24 v-Köpfe à 64, R = 3 Householder-Schritte je Token, conv1d k = 4 auf q, k, v; conv_dim = 3072 + 9216 + 4608 = 16 896 Kanäle; Zerfall softplus, skalar je v-Kopf (`A_log`, `dt_bias`, `w_decay`); `w_beta` 72 Zeilen (24 x 3); Ausgabegate `wo_gate` + `o_norm` (Mamba2-Art) | belegt: U `ops_ssm.h:238-295`, `mistral5/mod.rs:277-278`, Namen im Index; Formen der Checkpoint-Tensoren offen (Shard 1 bis 3), die Formen (24,3,128)/(24,3,64)/(24,3,1) stammen aus U `pack_mistral5_layers.rs:521-523` |
| GDP-Zustand | je Slot FP32 `[24, 64, 128]` = 786 432 B + Faltungszustand 16 896 x 3 x 2 = 101 376 B = 887 808 B je Schicht, 32 Schichten = 28,4 MB (27,1 MiB) je Slot (TP1) | abgeleitet aus U `ops_ssm.h:238-295` |
| M-Gewichte | wq/wk/wv/wo/wo_gate/w_decay/w_beta ohne `qscale_weight` (nur 8 von 40 Mixer-Blöcken haben qscale) | belegt: Index; BF16 abgeleitet, Typ offen |
| `*`-Schicht (DSA) | MQA 16 q-Köpfe / 1 kv-Kopf, head_dim 256, NoPE, getrennte K und V, `wq/wk/wv/wo` mit qscale (MXFP8); Indexer 4 Köpfe x 128, top-k 2048, je Schicht eigene Gewichte (`wq_b` mit qscale, `wk`, `weights_proj`, `q_input_norm`, `k_norm`) | belegt: `params.json`, Index; Einzelformen offen |
| MoE (E) | 512 Experten top-10, Sigmoid + Router-Bias (Score-Raum, normalisiert, `routed_scale` 3,16), Latentdimension 768 mit RMSNorm, Experten 768 -> 4096 -> 768 mit quadriertem ReLU (nur w1, w2; Tanh-Klemme, Skala 16), 1 Shared-Experte (4096, FP8), Hoch-/Runterprojektion 3072 <-> 768 BF16, "Shortcut-MoE" (`shortcut_moe_pos1`, `_reader.read_logit`, `_pre_norm`) | belegt: `params.json`, Shard-4-Kopf (MTP-Schicht trägt dieselben Formen), U `mistral5/moe.rs:145-193`, `ops_norm_quant.h:583-650` |
| Experten MXFP4 | w1 U8 (4096, 384) + `weight_scale` U8 (4096, 24); w2 U8 (768, 2048) + Skala (768, 128); Gruppe 32, E8M0; 3 342 336 B je Experte, 1,711 GB (1,594 GiB) je MoE-Schicht, 28 Schichten 47,9 GB, mit MTP 49,6 GB | belegt: Shard-4-Kopf, nachgerechnet |
| Wide Residual | 3 Ströme; je Sublayer `read_logit`, `write_logit`, `retention_logit` (max_forget 0,1, write_init_scale 0,01); `wide_residual_readout.read_logit` BF16 [3]; attention_connection x 40, ffn_connection x 32 | belegt: `params.json`, Index, Shard-4-Kopf |
| MTP | 1 Schicht (MoE + DSA), Tiefe 3, `mtp_linear`, `mtp_norm`, `mtp_norm_e`, `mtp_norm_h`; MTP-KV FP16 | belegt: `params.json`, Index |
| Bildteil | Pixtral 30 Schichten, hidden 2048, 16 Köpfe (head_dim 128), Patch 14, Merge 2x2, intermediate 6144, Bild bis 1540 (bis 3025 Token je Bild nach dem Merge); Gewichte etwa 3,05 GiB | belegt: `tekken.json` (image) und U `mistral5_config.rs:595-600` für die Schätzung; Formen im Checkpoint offen |
| Tokenizer | tekken.json v15: 261 144 Vokabular-Einträge + 1000 Spezialtokens, `[THINK]`/`[/THINK]` (34/35), `[MODEL_SETTINGS]` (36/37), `model_settings_builder` mit `reasoning_effort` (low, high, max) und `json_schema` | belegt: `tekken.json`, per Python gelesen |
| Checkpoint | 63,28 GB in 4 Shards | belegt: Index |

## 2. Speicher, Topologie, Kontext 1M

KV je Token (abgeleitet aus U `mistral5/buffers.rs:78-113`, `plan.rs:372-380`): je `*`-Schicht K und V je 256 B + Skala
(Int8PerTokenHead, 260 B je Hälfte) + Indexer-Cache 136 B = 656 B; 8 Schichten 5 248 B; MTP-Schicht FP16 1 160 B; zusammen **6 408 B/Token**,
bei 1M Token **6,26 GiB** (nur Hauptmodell 5,12 GiB); mit FP16-KV (Codec Fp16) 10,2 GiB. Die Last wird bei TP/DCP über die Ränge geteilt (U `plan.rs:67-100`).

Gewichte (abgeleitet, grobe Rechnung aus den Formen oben mit 1Cats Packer-Regel "alles außer Experten nach FP16", U `pack_mistral5_layers.rs:106-188`):
Mixer- und FFN-Blöcke 50,9 GiB, MTP 1,7 GiB, Einbettung 1,5 GiB, Ausgabe 1,5 GiB, Bildteil 3,1 GiB, Summe 58,8 GiB (63,1 GB). Das passt zur
Prüfsumme des Checkpoints (63,28 GB); ein FP8-Erhalt statt FP16-Entpacken spart nur etwa 1,2 GiB (nur DSA, Dense, Shared, `mtp_linear` sind FP8).
Damit sind die M-Projektionen (etwa 3,95 GB) und nicht die Experten (etwa 0,94 GB je Token) der größte Posten des Decode-Verkehrs: abgeleitet etwa 8,9 GB je Token,
bandbreitengebunden etwa 9,9 ms (V100, 900 GB/s) bzw. 13,2 ms (RTX 8000, 672 GB/s) ohne MTP; das ist eine Rechnung, keine Messung.

| Topologie | Gewichte je Karte (GiB, weniger ist besser) | KV 1M je Karte (GiB) | Urteil |
|---|---|---|---|
| PP3 auf 3 V100 (Blöcke 0-14 / 14-28 / 28-40; Einbettung + Bildteil auf Stufe 0, Ausgabe + MTP auf Stufe 2) | 21,2 / 19,6 / 19,5 | 0,6 je `*`-Schicht, höchstens etwa 2 je Stufe, MTP 1,1 auf der letzten | abgeleitet: passt mit etwa 9 GiB Rest je Karte (nutzbar je V100 laut GLM-Log 30,78 GiB, STAND) |
| PP2 auf 2 RTX 8000 (Blöcke 0-20 / 20-40) | 30,1 / 30,2 | je Stufe 2 bis 3 | abgeleitet: passt, bleibt etwa 15 GiB je Karte (nutzbare Menge der RTX offen) |
| TP2 auf 2 RTX 8000 | etwa 29,7 je Rang | 3,1 je Rang (DCP = TP) | abgeleitet; offen, ob der Host-Allreduce (PCIe x4) die 72 Sublayer bezahlbar macht |
| TP3 auf 3 V100 | unmöglich: 16 q-Köpfe und 4096 sind nicht durch 3 teilbar | | abgeleitet aus `params.json` |
| PP5 gemischt (3 V100 + 2 RTX) | nach Packer-Aufteilung; Stufe 0 auf V100 wie bei GLM (`ONECAT_PP_DEVICES=1,3,4,0,2`) | | offen: Aufteilung berechnen, GLM-Vorlage in STAND |

Empfehlung (nach Peuquis Regel "beste Geschwindigkeit UND größter Kontext, messen statt raten"): Das Gewicht passt in jede der Topologien,
der Kontext 1M ist also eine Frage der Kerne (Abschnitt 5, R3/R4), nicht des Speichers. Gemessen werden sollen PP2 und TP2 auf den RTX sowie PP3 auf den V100.
Der Allreduce-Kosten von TP2 stehen bekannte Zahlen entgegen: RTX-Prefill hing bei V2-GLM zur Hälfte am Host-Allreduce (Gedächtnis `project_v2_rtx_prefill_comm_bound_2026-12-16`).
Erwartung (abgeleitet): PP ist im Einzel-Decode so schnell wie die Summe der Stufen (keine Parallelität), spart aber 72 Allreduces je Schritt; ein Entscheid ohne Messung wird nicht getroffen.

## 3. Verfahren x (U vorhanden / F vorhanden / verallgemeinern / neu)

| # | Verfahren | 1Cat main (U) | fork-v2 (F) | Lücke auf unserer Hardware | Marke |
|---|---|---|---|---|---|
| 1 | GDP-Chunk-Prefill (C = 16, R = 3, Dk 128, Dv 64) | `kernels/ssm/gdp_chunk_prefill.cuh` (HMMA.884, 28,4 KiB Smem je Kern), `gdp_step.cu` | KDA-Chunk (C = 64, Gate je Kanal, head_dim fest 128, `kda_chunk_prefill.cu`, nativ Turing `kda_chunk_recurrent_sm75.cu`), GDN-Chunk | Turing: kein sm_75-Kern; KDA-Kern nicht direkt nutzbar (Gate, Dv, R) | abgeleitet |
| 2 | GDP-Decode/Verify mit Snapshot-Slots | `gdp_step.cu`, `out_state_slots` (`ops_ssm.h:238-295`) | KDA-Replay (`replay_inputs`) | andere Rücksetz-Mechanik; Turing-Kern fehlt | abgeleitet |
| 3 | Sparse-MQA-Prefill/Decode (D = 256, top-k 2048) | `dcp_sparse_hmma.cu`, `dcp_token_sparse_mqa.cu` | `mla_latent_int8*.cu` (+ `_sm75`), `glm_indexer_kpool.cu` (anderes Format) | Prefill-Kern braucht 96 456 B Smem, Turing erlaubt 64 KiB: Start scheitert | belegt |
| 4 | DSA-Indexer (4 x 128, Top-k, INT8-Codes + FP32-Skala je 64) | `dsa_indexer_prep.cu`, `mla_indexer_topk.cu` (neu geschrieben, `_mcta.cuh`) | `mla_indexer_v4.cu`, `glm_indexer_kpool.cu`, `indexer_topk` | Turing-Tauglichkeit des Top-k und O(N²)-Scoring bei 1M offen | offen |
| 5 | MXFP4-MoE mit Latent 768, quadriertes ReLU | `moe_mxfp4_latent.cu`, `moe_mxfp4_decode/mid_prefill` (HMMA.884) | NVFP4-Skinny-MoE mit nativen sm_75-Kernen (`moe_prefill_sm75_core.cuh` mit `Src`/`Act`/`Epi`-Policies), `moe_mxfp4_*` (älterer Stand) | Turing-MXFP4-Quelle (E8M0, Gruppe 32) als weitere `Src`-Policy plus `Act` für quadriertes ReLU | abgeleitet |
| 6 | MXFP8-Projektionen (DSA, Shared, Dense) | Packer entpackt nach FP16 | `ONECAT_LAYOUT_FP8_MX32` + `fp8_gemm_*` inkl. sm_75 | entfällt, wenn FP16-Entpacken gewollt bleibt (+1,2 GiB) | abgeleitet |
| 7 | FP16-GEMM für GDP-Projektionen (3,95 GB) | `gemm_fp16` (U `mistral5/layers.rs:87`), `fp16_hmma_decode`, `fp16_m8_packed` (HMMA.884) | `fp16_head_batched_skinny_sm75` (nur Kopf), FP8-GEMMs | Turing-FP16-Skinny-GEMM für Decode fehlt, größter Decode-Posten | offen (ob F-Kern genügt) |
| 8 | Wide Residual (3 Ströme) + Sublayer-Norm | `norm_quant/wide_res.cu`, `comm/nvlink_fused_wide_res.cu` | mHC (`hc_*`, Sinkhorn) für GLM | andere Mathematik; Turing-Lauffähigkeit der Nicht-MMA-Kerne abgeleitet (CMake baut "70;75") | abgeleitet |
| 9 | Allreduce / DCP-Allgather | NVLink-fusionierte 1-Stage-Kerne, Rückfall `pcie_host_mapped_ll_sm70` (`plan.rs:460`) | Host-Allreduce der RTX (V2-GLM) | Mini ohne verlässliches P2P | belegt/abgeleitet |
| 10 | Pipeline-Parallelität | `supports_pipeline_parallel: false` (`capabilities.rs:121-131`) | `PipelineStage`/`StageSpeculator` (`pipeline_stage.rs`), Stufen für DeepSeek (`deepseek_v41/stage_impl.rs:61`) und GLM (`glm5/runner_stage.rs:15`) | Mistral5 hat keine Stufe: neu | belegt |
| 11 | MTP3 mit GDP-Verify | sequentielle Entwürfe, `replay_ok = false` (`mistral5_config.rs:419-420`) | KDA-Replay, DFlash2-Block, Spec-Zustand (`spec_state.rs`) | Verify ohne Replay kostet Snapshot-Kopien; PP-Variante offen | belegt |
| 12 | Präfix-Cache mit Zustandskopie | GDP-Präfix-Slots im Planer (`mistral5_config.rs:381-496`) | Präfix-Cache mit KDA-Zustand (C1) | zwei Fassungen desselben Gedankens: beim Rebase vereinheitlichen | abgeleitet |
| 13 | Pixtral-Bildteil | `pixtral_vit.rs`, `varlen_sdpa_fp16` (skalar FP32) | Bildbrücke für GLM (Plan C2: Tensorkern-Varlen-Attention D = 64, V100 + nativ Turing) | Kern D-generisch (64 und 128) machen und teilen | abgeleitet |
| 14 | Tokenizer Tekken v15 | `onecat-engine/src/tokenizer.rs` (631 Zeilen, reines Rust, v15/v13/v11/v7/v3), `mistral_chat.rs`, `mistral_tools.rs` | Paket N1 (läuft) | N1 baut dasselbe nach: siehe R8 | belegt |
| 15 | Planer / VRAM-Budget | `mistral5_config.rs` (795 Zeilen: `evaluate_mistral5_single`, KV-Block, Gewichtsschätzung) | `plan`-Erweiterungen für PP, Turing, `accel_spec` | PP-Stufen, Turing, 1M-Rechnung ergänzen | belegt |
| 16 | Mini-PD / Lane-Scheduler | `prefill_lane.rs`, `pd_*.rs`, `sm_partition.cpp` | Scheduler mit gedeckelter Prefill-Stückgröße kurzer Prompts (`8ea9bf1`) | Green-Context-Teilung auf Turing/Volta-Treiber offen; Zusammenstoß mit unserem Scheduler | offen |

## 4. Befunde, die den Plan bestimmen (alle belegt, sofern nicht anders vermerkt)

- **Nur sm_70 gebaut.** U `CMakeLists.txt:6` setzt `CMAKE_CUDA_ARCHITECTURES 70`; im Nano-Weg gibt es keine m16n8k8-Kerne (grep leer). Alle schweren Nano-Kerne
  nutzen `mma.sync.m8n8k4` (`gdp_chunk_prefill.cuh` 12 Stellen, `moe_mxfp4_*` über `ONECAT_QPN_MMA_8N8K4`, `dcp_sparse_hmma.cu`, `dcp_token_sparse_mqa.cu`, `fp16_hmma_decode.cu`).
- **F baut "70;75"** (`CMakeLists.txt:6-7`); `*_sm75.cu` bilden eine eigene Objektbibliothek `1cat_kernels_sm75` (`:57-86`), `device_caps.hpp` kennt `kernel_arch()` (kSm70/kSm75).
  Der Kommentar dort: "mma.m8n8k4 übersetzt ptxas auch für sm_75 (HMMA.884)". Ob die Nano-Kerne dann auf der RTX *laufen*, ist **abgeleitet** (Übersetzung ja), ob sie *richtig und schnell* laufen, **offen**.
  Nach Peuquis Regel (nativer Turing-Kern lohnt immer) ist die HMMA.884-Laufprobe nur der Prüfstein, nicht die Entscheidung.
- **Smem-Sperre.** `DcpSparsePrefillD256Bm64Bn64Smem` braucht 96 456 B (`dcp_hmma_common.cuh:280-297`, `static_assert` <= 98 304; Start `dcp_sparse_hmma.cu:1159-1175` mit `cudaFuncSetAttribute(MaxDynamicSharedMemorySize)`).
  Die RTX 8000 erlaubt dynamisch 64 KiB: der Start schlägt dort fehl. Die alte Bm64-Fassung bleibt unter 64 KiB (`:162`), der Decode-Kern Bn16 unter 48 KiB (`:275-276`).
- **Union-Builder-Grenze.** `dcp_sparse_hmma.cu` (Kopf): höchstens 32 768 Seiten (512K Kontext, u8) bzw. 16 384 Seiten (256K, u16) bei Page16. 1M = 65 536 Seiten: **offen**, ob das trägt.
- **Indexer dicht.** Der Indexer bewertet je Anfrage alle Schlüssel (Score-Puffer `IDX_SCORE_BUF_BASE_ROWS = 64` x idx_stride x 2 B, bei 1M und DCP1 128 MiB; U `buffers.rs:33,89-98,432`). Das ist bei 1M Prefill O(N²) je DSA-Schicht (abgeleitet, grob 4 PFLOP insgesamt): **Risiko, zu messen**.
- **Kein PP.** U `capabilities.rs:121-131`; `Mistral5Rank` hat keine `PipelineStage`-Implementierung (grep "pipeline|pp_size|stage" in `mistral5/` trifft nur "1-stage AllReduce"). F hat die Merkmale für DeepSeek (`capabilities.rs:111`) und GLM (`:128`).
  Die Trait-Methoden `restore_gdn_states`/`save_gdn_states` heißen in beiden Bäumen gleich (U `mistral5/runner.rs:283,289`; F `lib.rs:337,343`, GLM `glm5/runner_model.rs:162,166`).
  Übergabe zwischen Stufen bei Wide Residual: 3 Ströme x 3072 x 2 B = 18 KiB je Token (abgeleitet), sechsmal so groß wie ein einzelner Hidden-Zustand.
- **Kommunikation.** `resolve_default_dcp_size` setzt DCP = TP (Zweierpotenz bis 8; U `plan.rs:67-100`); die 1-Stage-Kerne (`push_1stage_*`, `nvlink_fused_wide_res.cu`) setzen NVLink voraus. Der Mini hat keine verlässlichen Peer-Zugriffe (Gedächtnis `reference_p2p_driver_lies_top1_hang`).
- **ABI-Zähler gleich, Inhalt verschieden.** Beide Bäume tragen `ONECAT_ABI_VERSION 20303u` (U und F `include/onecat/types.h:15`), aus 20302 hervorgegangen; F hat zwischen Basis und Kopf `NVFP4_FRAG75 = 10`, `FP8_MX32 = 11` ergänzt und `free_vram_bytes` aus `OnecatDeviceInfo` entfernt (F `types.h:86-92`).
  Beim Rebase muss die Zahl und die Dreifach-Abstimmung (`runtime/abi_layout.cpp`, `tests/test_abi_layout.cu`, `onecat-sys/src/abi_layout_tests.rs`) neu gesetzt werden.
- **KDA-Kern passt nicht direkt.** F `ops_ssm.h:254-361`: head_dim fest 128, Gate je Kanal, Untergrenze des Gates >= -5,4, C = 64. GDP hat Dv = 64, skalaren Zerfall je Kopf, 3 Householder-Schritte je Token, C = 16 (U `gdp_chunk_prefill.cuh:154-172`).
  Wiederverwendbar ist der Unterbau: `chunk_wy_common.cuh` (Dreieckinvertierung 64x64, A_bar-Schreiber, Zustandsskala; "kennt weder Skalar- noch Kanal-Gate und keine MMA-Form", `:1-12`), `chunk_wy_volta.cuh` (nur Volta), und die Politik-Schnittstelle von `kda_chunk_recurrent_sm75.cu` (m16n8k8 + `ldmatrix`, `:1-22`). Das spricht für einen GDP-Turing-Kern auf diesem Unterbau (abgeleitet).
- **MoE-Unterbau verallgemeinert.** Der sm_75-MoE-Kern von F ist formatunabhängig über Policies `Src`/`Act`/`Epi` (F `moe_prefill_sm75_core.cuh:1-31`, `moe_nvfp4_src_sm75.cuh:1-20`, `moe_skinny_sm75_core.cuh:1-20`):
  MXFP4 (Gruppe 32, E8M0) und quadriertes ReLU sind je eine weitere Policy, kein neuer Kern (abgeleitet). Latent-Dimension 768 und 4096: Kachelteilbarkeit offen.
- **Tokenizer doppelt.** Upstream hat Tekken schon in Rust (U `onecat-engine/src/tokenizer.rs`, Test 288 Zeilen). Unser N1 (`v2-build/review/nano-tok-auftrag.md`, Baum `1Cat-V2-nano-tok`, Zweig `nano-tekken-tokenizer`, nichts committet) übersetzt `tekken.json` in einen `tokenizers::Tokenizer`.
- **Nano und die Betriebsregeln von 1Cat.** Kein Python im Repo, Kerne nur in Fähigkeitsverzeichnissen (keine Modellnamen), Dateien <= 800 Zeilen Rust / <= 1500 CUDA, `onecat audit-ptx --strict` (lmem == 0, Register <= 128), Hygiene-Gate `tools/v2/check_v2_hygiene.sh` (F `AGENTS.md`, `docs/contributing/1cat-v2-architecture.md`).
  Neue Turing-Kerne heißen darum `gdp_*_sm75.cu` usw. unter `kernels/ssm`, `kernels/attention`, `kernels/moe`.

## 5. Pakete mit Abhängigkeiten, Tests und GPU-Bedarf

Rebase-Lage: gemeinsame Basis `9c1e46a2f`; 1Cat main hat 24 Commits (etwa 62 000 Zeilen), `fork-v2` 189; **110 Dateien überschneiden sich** (belegt, `git diff --name-only` beider Seiten; Liste in der Sitzung, Gruppen unten).
Fast jedes Paket berührt eine dieser Gruppen oder muss gegen Typen übersetzen, die es auf `fork-v2` nicht gibt (das ganze Modul `mistral5/`, `pack_mistral5*.rs`, `mistral5_config.rs`, `gdp_*`).
Ohne Rebase sinnvoll ist deshalb nur, was keine Nano-Typen braucht (Spalte "vor Rebase").

Überschneidungsgruppen: `onecat-plan` (accel, accel_spec, capabilities, capacity, lane, lib, model_config, plan, vram_budget), `onecat-engine` (pp_worker/*, scheduler/*, engine/*), `onecat-kv` (block_pool, radix_cache, prefix_state),
`onecat-models/src/lib.rs`, `deepseek_v41/*`, `blocks/dflash2/mod.rs`, `onecat-ops` (lib, mla, ssm), `onecat-sys` (ffi, lib, abi_layout_tests), `onecat-weights` (auto_pack/detect, lib, loader, pack_ops), `onecat-vision` (arch, lib, load, inkling2_vit), `onecat-serve`,
C-ABI-Header (`ops_ssm.h`, `ops_moe.h`, `ops_gemm.h`, `ops_attention_mla.h`, `ops_norm_quant.h`, `types.h`), `runtime/abi_layout.cpp`, `tests/test_abi_layout.cu`, `device_session.cpp`, Kerne `mla_dcp_int8.cu`, `mla_indexer_v4.cu`, `CMakeLists.txt`.
Upstream hat außerdem `mla_indexer_topk.cu` neu geschrieben (F hat diese Datei seit der Basis nicht geändert, kein Textkonflikt, aber Verhalten prüfen).

Jedes Paket nennt einen Test, der auf dem heutigen Code fehlschlägt. "GPU" = braucht eine Karte; "CPU" = läuft ohne (Kompilieren für sm_70/sm_75 braucht keine Karte).

| Paket | Inhalt | hängt ab von | Test, der heute fehlschlägt | GPU | vor Rebase? |
|---|---|---|---|---|---|
| **R0** | Rebase von `fork-v2` auf 1Cat main (Merge-Zweig, kein Force); 110 Dateien; ABI-Zähler und Dreifach-Abstimmung neu; GLM-Pfad (PP, KDA, Präfix-Cache) bleibt grün | nichts | `cargo test -p onecat-models mistral5` und die Nano-Kerntests schlagen auf `fork-v2` fehl (Modul fehlt); nach R0 grün, dazu unsere GLM-Tests unverändert grün und `check_v2_hygiene.sh` | CPU (GPU-Tests danach) | ist der Rebase selbst |
| **N1** | Tokenizer-Tests (läuft bereits, nicht doppelt planen). Empfehlung: nach R0 nur Gold-Tests gegen `mistral_common` 1.11.7 (v15, Spezialtokens, `[THINK]`, `[MODEL_SETTINGS]`, Tools) gegen 1Cats `TekkenTokenizer`; die eigene Übersetzung in `tokenizers::Tokenizer` entfällt. Entscheidung beim Koordinator | R0 für Gold-Tests | Gold-Test: Token-IDs einer festen Promptmenge aus `mistral_common` gegen Rust; schlägt heute fehl, weil auf `fork-v2` kein Tekken-Pfad existiert | CPU | N1 selbst läuft jetzt |
| **Z0** | Basislauf des unveränderten 1Cat-Nano-Wegs als Referenz-Tokens (greedy). Auf V100 nicht möglich: TP3 teilt nicht, TP2 auf zwei V100 braucht je Rang etwa 29,7 GiB bei etwa 30,8 GiB nutzbar (abgeleitet), also kein Platz für KV; 1Cat hat kein PP. Machbar ist nur TP2 auf den zwei RTX über HMMA.884 (zugleich der Prüfstein aus R1). Kerne werden zusätzlich einzeln gegen den sm_70-Kern auf einer V100 geprüft (Kerntests passen auf eine Karte) | R0, Download vollständig | Referenzdatei existiert nicht; Folgetests vergleichen gegen sie | GPU (RTX, Karten bei GPU-Orc anfordern) | nein |
| **P1** | Planer: `evaluate_mistral5_single` für PP-Stufen, Turing-Karten (Smem 64 KiB), 1M Kontext, unsere Kartenpaare; Gewichtsaufteilung der Blöcke je Stufe (Abschnitt 2); `estimate_mistral5_weights_bytes` mit Stufenanteil | R0 | Test: Plan für PP3 (3 V100) und PP2 (2 RTX) bei 1M liefert Aufteilung mit je Karte <= Nutzbar und KV >= 6,26 GiB; heute liefert der Planer nur Einzel-Karte | CPU | nein (berührt `plan`, `vram_budget`) |
| **P2** | Packer: stufenweises Packen nach Blockbereichen (`pack_mistral5_to_onecw` mit Stufenfenster), Prüfung BF16 -> FP16 an echten M-Gewichten (Überlaufprüfung: größter Betrag je Tensor <= 65 504), MXFP4-Experten unverändert | R0, Shards 1 bis 3 | Test: Stufen-Packs decken alle 40 Blöcke genau einmal ab, Summe der Bytes = Einzelpack; Überlauftest schlägt an einem absichtlich übergroßen Tensor an (heute gibt es weder Fenster noch Prüfung) | CPU (liest Shards von der HDD, schwer: nach dem Download) | nein |
| **P3** | `PipelineStage` für `Mistral5Rank`: Einbettung + Bildteil Stufe 0, Ausgabe + MTP letzte Stufe, Übergabe 3 Ströme (18 KiB/Token), GDP-/KV-Zustand je Stufe, Merkmal `supports_pipeline_parallel` | R0, P1, P2 | Test (CPU): Trockenlauf der Stufenaufteilung ohne Karte (Formen der Übergabe, Slot-Zahlen); Merkmalstest schlägt fehl, solange `false` | CPU für Aufteilung, GPU für Lauf | nein |
| **K1** | GDP-Chunk-Prefill und -Step nativ Turing (m16n8k8 + `ldmatrix`, `1cat_kernels_sm75`), auf `chunk_wy_common.cuh`; C = 16 / R = 3 / Dk 128 / Dv 64; conv1d k = 4 | R0 | Kerntest `test_gdp_*_sm75.cu` bitweise oder in Toleranz gegen den sm_70-Kern (Karte 1/3/4) und gegen eine Host-Referenz; heute: Symbol fehlt | GPU (RTX + V100) | Kern als neue Datei ja, ABI-Header nein |
| **K2** | Sparse-MQA-Prefill D = 256 mit <= 64 KiB Smem (m16n8k8), Decode-Kern; Zahl der Seiten (1M) im Union-Builder | R0 | Test: Start auf der RTX gelingt (heute `cudaFuncSetAttribute`-Fehler bei 96 456 B), Ergebnis gleich sm_70-Kern; Test mit 65 536 Seiten | GPU (RTX + V100) | nein |
| **K3** | MXFP4-MoE nativ Turing: `Src`-Policy MXFP4 (Gruppe 32, E8M0), `Act` quadriertes ReLU mit Tanh-Klemme, Latent 768 / 4096, Prefill- und Skinny-Kern; Vorpack für Turing (wie `FRAG75`) | R0 | Kerntest gegen `moe_mxfp4_latent` auf V100; heute fehlt jede MXFP4-Quelle in `moe_prefill_sm75_core` | GPU | Policy-Datei ja, Kern nur mit R0 |
| **K4** | FP16-Skinny-GEMM sm_75 für GDP-Projektionen (Decode-Hauptposten); zuerst prüfen, ob der F-Kern der Kopfprojektion verallgemeinert werden kann | R0 | Kerntest gegen `fp16_hmma_decode` | GPU | nein |
| **K5** | Sonstige Kerne auf Turing prüfen: Indexer-Top-k (`mla_indexer_topk` + `_mcta`), `dsa_indexer_prep`, `wide_res`, `sampler.cu` (Shortlist/Leviathan), `moe_sigmoid_bias_topk`, `clamped_relu2`; für jeden Kern: nutzt er MMA oder Smem über 64 KiB? | R0 | `scan_arch_gates.sh` über alle Nano-Kerne (Pflicht vor dem ersten Boot, Projektregel), je Treffer Urteil in der Sitzung; danach Smoke je Kern auf der RTX | CPU für Suche, GPU für Smoke | Suche ja |
| **C1** | Kontext 1M: Union-Builder, Indexer-Kosten (O(N²)), Prefill-Stückgröße, Score-Puffer; Messung 128K, 256K, 512K, 1M | K2, K5 | Test: Prefill 1M läuft durch (heute offen), Speicherspitzen je Karte protokolliert | GPU | nein |
| **T1** | Kommunikation ohne NVLink: Wide-Residual-Allreduce und DCP-Allgather über den Host-Pfad (RTX/PCIe), Auswahl des Kommunikationskerns für unsere Karten; PP-Übergabe mit gepackter Nachricht (`pp_pack_handover`) | R0, P3 | Test: TP2 auf den RTX läuft ohne P2P und stimmt mit PP2-Ergebnis überein | GPU | nein |
| **S1** | Spec-Maschine: MTP3 mit GDP-Verify auf F-Mechanik (Snapshot-Slots gegen Replay), Anbindung an `StageSpeculator` bei PP (MTP-Schicht auf letzter Stufe braucht Hidden dort und Einbettung der Entwürfe von Stufe 0) | R0, P3, K1 | Test: greedy mit MTP3 gleich greedy ohne MTP (Texte), Annahmerate protokolliert | GPU | nein |
| **V1** | Bildteil: Tensorkern-Varlen-Attention D-generisch (64 und 128, geteilt mit C2), Pixtral-Gewichte auf Stufe 0 (V100) einplanen | R0 (C2 vorher oder zugleich) | Kerntest D = 128 gegen skalaren `varlen_sdpa_fp16`; Bildtest gegen 1Cats Lauf auf V100 | GPU | Kern ja (gemeinsam mit C2) |
| **S2** | Scheduler: Lane-/Mini-PD-Scheduler von 1Cat gegen unser gedecktes Prefill-Fenster (`8ea9bf1`) und PP; Green-Context-Teilung auf unseren Karten klären | R0, P3 | Test: Scheduler-Einheitentests beider Seiten nebeneinander grün; Lauf mit einer Anfrage und mit zwei gemischten | CPU für Tests, GPU für Lauf | nein |
| **E1** | Ende-zu-Ende: Nano auf 2 RTX (PP2 und TP2), 3 V100 (PP3), PP5; Qualitätsfragen von Hand lesen; Tempo (Decode, erstes Token, Prefill, 1M) | alle | Abnahme per Greedy-Vergleich gegen Z0 (RTX-TP2-Referenz) und Kuanda-/Qualitätsfragen | GPU | nein |

Reihenfolge: **R0 -> (N1-Gold, P1, K5-Suche, P2 parallel, ohne Karte) -> Z0 -> HMMA.884-Lauf auf der RTX als Prüfstein -> K1, K3, K4, K2 (nach gemessenem Anteil, nicht nach Gefühl) -> P3 -> T1, S1, V1 -> C1 -> S2 -> E1.**
Ohne Karte ab sofort möglich (vor dem Rebase): N1 (läuft); K3-Policy-Entwurf und K1-Host-Referenz als eigenständige Dateien; Vorbereitung der Download-Prüfung (Abgleich der Shapes aus Shard 1 bis 3 gegen die erwarteten, sobald sie vorliegen).
Nach R0 ohne Karte: P1, P2, P3-Aufteilung, K5-Suche, N1-Gold, Kompilieren aller Kerne für sm_75 (nvcc braucht keine Karte), Hygiene und ABI-Abstimmung.

## 6. Risiken und offene Fragen (jeweils mit Empfehlung)

| # | Risiko / Frage | Marke | Empfehlung |
|---|---|---|---|
| R1 | Nano-Kerne laufen auf Turing falsch oder sehr langsam (HMMA.884 ist dort nicht voll schnell) | offen | zuerst Lauf als Prüfstein (nach Z0), dann native Kerne wie beschlossen, nicht erst nach Messung entscheiden |
| R2 | Smem-Sperre D = 256 (96 456 B > 64 KiB) | belegt | K2 als Pflicht für Turing, nicht umgehen |
| R3 | 1M: Seitenzahl im Union-Builder, O(N²)-Indexer | offen | C1 mit gestuften Längen messen; wenn der dichte Indexer zu teuer ist, Kachel- oder Blockweise Bewertung als PR an 1Cat erwägen (Peuqui entscheidet) |
| R4 | Kein PP bei 1Cat | belegt | P3 als eigenes Paket in F; danach als PR anbieten (SSOT: dieselben Traits wie GLM/DeepSeek) |
| R5 | TP2 auf den RTX hängt am Host-Allreduce | abgeleitet | PP2 und TP2 messen, nicht raten |
| R6 | Rebase-Umfang (110 Dateien, ABI 20303 doppelt vergeben) | belegt | R0 als erstes Paket, eigener Zweig, Dreifach-Abstimmung als Abnahme |
| R7 | GDP-Gewichte als FP16 (3,95 GB) bestimmen den Decode-Verkehr; BF16 -> FP16 kann überlaufen | abgeleitet | Überlaufprüfung an echten Tensoren (P2); später prüfen, ob FP8 für M-Schichten genügt (Qualität zuerst) |
| R8 | N1 doppelt zu Upstream | belegt | N1 auf Gold-Tests beschränken (Entscheidung Koordinator) |
| R9 | Verify ohne Replay (`replay_ok = false`) kostet Snapshot-Kopien; MTP3 unter PP | belegt/offen | S1 messen; Replay-Fassung nach KDA-Vorbild nur wenn Snapshots messbar teurer |
| R10 | Keine Referenz-Logits (Mistral-Fork nicht lokal) | belegt | Kernreferenz = 1Cat-sm_70-Kern auf einer V100, Gesamtlauf-Referenz = 1Cat TP2 auf den RTX (Z0); Tekken-Gold durch `mistral_common` |
| R11 | Bildteil-Gewichte (3,1 GiB) auf Stufe 0 kosten Kontext der V100-Stufe | abgeleitet | auf Stufe 0 einplanen (P1); Bildteil nur bei Bedarf laden, falls der Planer es erlaubt |
| R12 | Scheduler-Zusammenstoß (Lane/Mini-PD gegen unser Prefill-Fenster) | offen | S2 nach R0 |
| R13 | Shards 1 bis 3 fehlen: Formen/Typen von GDP, DSA, Dense, Bildteil unbelegt | belegt | Download abwarten; bis dahin nur Planer und Kerne gegen 1Cats Formen (`pack_mistral5_layers.rs:521-523`) |
| R14 | Mini-PD braucht Green Contexts (`sm_partition.cpp`); auf unseren Karten/Treibern ungeprüft | offen | prüfen, bevor Mini-PD eingeschaltet wird |

## 7. Status

| Paket | Stand |
|---|---|
| R0 Rebase | nicht begonnen |
| N1 Tokenizer | läuft (Baum `1Cat-V2-nano-tok`, nichts committet); Doppelung mit Upstream gemeldet |
| Z0 Basislauf (TP2 RTX) | nicht begonnen; wartet auf Download und Karten |
| P1 Planer, P2 Packer, P3 PP-Stufe | nicht begonnen |
| K1 GDP, K2 Sparse-MQA, K3 MXFP4-MoE, K4 FP16-Skinny, K5 Sonstige | nicht begonnen |
| C1 Kontext 1M, T1 Kommunikation, S1 Spec, V1 Bildteil, S2 Scheduler, E1 Abnahme | nicht begonnen |
| Download | Shard 4 vollständig, Shard 1 bis 3 offen (Formen und Typen der meisten Tensoren hängen daran) |
