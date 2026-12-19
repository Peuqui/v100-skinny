# C2: Bildteil (Vision) von GLM-5.3-Flash in 1Cat V2 (Bauplan)

Stand 19.12.2026. Reine Leseaufgabe: nichts geändert, nichts gebaut, nichts gemessen, nichts gebootet, keine GPU.
Pfade relativ zu `/home/mp/Projekte/vllm-research`. V1 = `1Cat-vLLM-v18` (Kürzel `v1/`, Python, Produktion),
V2 = `1Cat-V2-main`, Zweig `fork-v2`, Kopf 8ea9bf1 (Kürzel `v2/`). Checkpoint = `/mnt/speicher/models/GLM-5.3-Flash-NVFP4-MTP`
(nur `config.json`, `processor_config.json`, `hf_quant_config.json`, Safetensors-Index und Shard-Kopf gelesen, keine Gewichte).
Kennzeichnung je Aussage: **belegt** (Zeile gelesen), **abgeleitet** (aus Struktur oder Rechnung, nicht gemessen),
**offen** (nicht geprüft). Zeitangaben für Arbeitsaufwand gibt es hier bewusst nicht.
Hinweis zur Auftragsvorgabe: Der Checkpoint hat keine `preprocessor_config.json`; die Bildverarbeitung steht in
`processor_config.json` (belegt, Verzeichnisliste).

## Kurzfazit

1. **V2 hat fast die ganze Bild-Infrastruktur, nur nicht für GLM und nicht in der nötigen Bauart.** Vorhanden und
   wiederverwendbar: ein generischer ViT-Turm (`v2/crates/onecat-vision/src/tower.rs`), Bildbrücke mit
   Einbettungs-Cache (`v2/crates/onecat-models/src/blocks/vision_bridge.rs`), PP-Weitergabe mit Neuberechnung der Zeilen je
   Prefill-Stück (`pp_worker/prefill_pipe.rs:371-390`), Server-seitige Medienerweiterung (`onecat-serve/src/vision_*.rs`),
   Präfix-Schlüssel mit Bild-Hashes (`scheduler/vision_prefix.rs`) und das Vorbild für „Einbettung, Bild einstreuen, mHC-Start“
   auf Stufe 0 (DeepSeek V4.1, `deepseek_v41/forward.rs:215-260`). Der GLM-Runner hat davon nichts angeschlossen
   (`glm5/stage.rs:184-201` macht nur Einbettung und `init_streams`; `glm5/runner_tests.rs` setzt `vision_inputs: Vec::new()`).
2. **Das GLM-Spezifische ist klein:** q/k-Norm je Kopf, Merger aus Downsample + fünf Operationen, Prozessor mit Auffüllen
   statt Strecken, Konfigurationsschlüssel, keine M-RoPE. Geklemmtes SwiGLU gibt es schon
   (`onecat_silu_and_mul_fp16` mit `limit`, `rmsnorm.cu:727`), nur der Turm ruft es nicht mit Klemme auf.
3. **Der größte Kernbedarf ist die Attention des Turms:** V2s `vision_varlen_sdpa` rechnet auf CUDA-Kernen in FP32 ohne
   Tensorkerne und ohne Turing-Pfad (`vit_ops.cu:362,501`). Bei 32 000 Patches (8000-Token-Bild) sind das grob 10^14 FLOP;
   V1 braucht 3,6 s für das ganze Bild auf einer RTX 8000 mit FA2. **Neu zu bauen: ein Tensorkern-Kern für
   bidirektionale, varlen Attention mit D = 64, einmal Volta (HMMA.884) und einmal nativ Turing (m16n8k8 + ldmatrix).**
4. **Quantisierung ist die zweite Weiche:** Der Turm liegt im Checkpoint in MXFP8 (Attention) und W4A16-NVFP4 (MLP, Merger),
   372,5 MiB. In FP16 sind es etwa 1,05 GiB, und in V2 liegt Stufe 0 auf einer V100 (`ONECAT_PP_DEVICES=1,3,4,0,2`), wo jedes
   GiB direkt Kontext kostet. V2 kann beide Quantisierungen schon rechnen (`onecat_gemm_fp8` MX32, `onecat_gemm_nvfp4` RAW),
   der Turm-Code (`VisionLinear`) aber nur FP16. Empfehlung: gepackt lassen, `LinearWeight` nach unten ziehen (SSOT).
5. **Schichtung beachten (abgeleitet):** `LinearWeight` liegt in `onecat-models` (`linear_weight.rs:18`), `onecat-vision`
   hängt nur von `onecat-ops`, `-plan`, `-weights` ab (`Cargo.toml`). Ohne Verschiebung kann der Turm die quantisierten
   Gewichte nicht über dieselbe Weiche rechnen wie der Rest.
6. **Größte Risiken:** Kontextverlust auf Stufe 0 (V100, V1-Messung 0,68 GiB entsprachen etwa 139 000 Token), Attention-Zeit
   ohne Tensorkern-Kern, Bias im Prefill-Dequantpfad des NVFP4-GEMM (offen), erste Pack-Umstellung (Stufe-0-only-Tensoren),
   Wechselwirkung mit Präfix-Cache (C1) und Chat-Template (offen).

## 1. Wie V1 es macht (Belege)

### 1.1 Klassen und Einbindung

- **belegt:** `Glm5NextForConditionalGeneration(Glm4vForConditionalGeneration, HasInnerState, IsHybrid, SupportsEagle3)`
  in `v1/vllm/models/glm5next/nvidia/model.py:1531-1658`; Turm-Bau `:1598-1620` mit `declared_quant_config(...)`
  (nur die Schichten, die der Checkpoint benennt, sind quantisiert: `quant.py:11-20`); `get_encoder_cudagraph_config`
  `:1633-1640` (Schlüssel `pos_embeds` entfällt); `load_weights` mit `dequantize_mxfp8_weight_pairs` `:1649-1658`.
- **belegt:** Turm, Merger, Prozessor-Info und Prompt-Ersetzung in `v1/vllm/models/glm5next/nvidia/multimodal.py` (839 Zeilen):
  `_ROWS_PER_CHUNK = 4096` `:58-68`, Patch-Einbettung `:71-97`, MLP `:100-135`, Attention `:138-284`, Block `:287-338`,
  Merger `:341-397`, Turm `:400-679`, `max_grid_side` `:698-706`, `Glm5NextProcessingInfo` `:709-821`.
- **belegt:** Basisklasse `Glm4vForConditionalGeneration` (`model_executor/models/glm4_1v.py:1578-1918`):
  `embed_multimodal` `:1766-1785`, Prompt-Ersetzung `:1506-1570`.
- **belegt:** Eigener Prozessor `v1/vllm/transformers_utils/processors/glm5next.py` (1017 Zeilen): `smart_resize` `:172-230`,
  `_resize_or_pad` `:253-297`, `_pixel_budget` `:300-316`, `_preprocess` `:357-486`.

### 1.2 Architektur des Turms (Formen)

Aus `config.json` `vision_config` und `multimodal.py` (belegt):

| Teil | Form / Wert |
|---|---|
| Tiefe, Hidden, Köpfe, Kopfbreite | 24, 1024, 16, 64 |
| MLP-Zwischenbreite | 4096 (gate/up fusioniert zu `gate_up_proj`, `swiglu_limit` 10,0) |
| Patch, Zeitpatch, Kanäle, Merge | 14, 2, 3, 2 |
| Patch-Einbettung | Conv3d Kern (2,14,14), Bias, Gewicht [1024,3,2,14,14] = GEMM über 1176 Eingänge; keine absolute Positionseinbettung, keine Norm danach |
| Block | RMSNorm (eps 1e-5, Vision-Wert) -> fusioniertes `attn.qkv` (Bias) -> q_norm/k_norm je Kopf (RMSNorm 64, eps 1e-5) -> 2D-RoPE -> bidirektionale varlen Attention je Bild -> `attn.proj` -> RMSNorm -> MLP |
| MLP | gate/up -> `SiluAndMulWithClamp(10)` -> down, alle mit Bias |
| Klemme | `gate = min(gate, 10)`, `up = clamp(up, -10, 10)`, `silu(gate)*up` (`activation.py:163-198`) |
| RoPE | `get_rope(head_size=64, partial_rotary_factor=0.5, neox)`; cos [N,2,16] flach 32; erste 16 Frequenzen für h, nächste 16 für w; Basis 10000 |
| Patch-Reihenfolge | merge-gruppiert (permute 0,2,1,3) |
| Adapter | `post_layernorm` RMSNorm(1024) -> Sicht [-1,2,2,1024], permutiert nach (c,kh,kw) -> `downsample` Conv2d 1024->4096, Kern 2, Schritt 2 |
| Merger | `proj` 4096->4096 (ohne Bias) -> LayerNorm (`post_projection_norm`, Bias) -> GELU (exakt, `nn.GELU`) -> `gate_up` 4096->2x10240 -> geklemmtes SwiGLU -> `down` 10240->4096 |
| Ausgabe | 4096 = Text-Hidden; ein Einbettungsvektor je 2x2-Gruppe |

- **belegt:** Rotary-Tabelle wird aus `max_grid_side` (Pixelbudget des Prozessors) gebaut (`multimodal.py:698-706`); die
  Tabelle mit 8192 stürzte bei einem 20x200000-Bild ab (Commit-Text 35b8bdcbd bzw. STAND).
- **belegt:** Bidirektional, ohne Maske, je Bild eigener Bereich (`cu_seqlens`); Textseite ohne bidirektionale Maske.

### 1.3 Quantisierung (`hf_quant_config.json`, Shard-Kopf)

- **belegt:** 124 quantisierte Schichten im Turm. `attn.qkv`, `attn.proj`: MXFP8 (Gruppe 32), Gewicht F8_E4M3,
  `weight_scale` U8 [N,32] (E8M0). MLP gate/up/down und Merger proj/gate/up/down: W4A16_NVFP4 (Gruppe 16), Gewicht U8
  gepackt [N,K/2], `weight_scale` F8_E4M3 [N,K/16], `weight_scale_2` F32 skalar. BF16: Normen, Bias, Patch-Einbettung,
  Downsample [4096,1024,2,2], `post_layernorm`, `post_projection_norm`.
- **belegt:** 547 Turm-Tensoren, alle in Shard 1 (`model-00001-of-00040.safetensors`), 372,5 MiB (aus dem Header summiert).
- **abgeleitet:** Voll in FP16 etwa 563 Mio. Parameter = 1,05 GiB (eigene Rechnung: 24 x 16,8 Mio. + Merger + Downsample +
  Patch-Einbettung). Passt zu STAND:357 („BF16-Turm +0,68 GiB auf PP0, dann nur ~385k statt 524k Kontext“).
- **belegt (STAND:354):** V1 rechnet auf Turing mit `Qpn8Mxfp8LinearKernel`, `TuringQpn2NvFp4LinearKernel` und FA2-sm75
  (ViT-Backend FLASH_ATTN); V100 nutzt SM70-TurboMind.
- **belegt (STAND:325-365, Prüfskript `glm_vision_tower_check_2026-11-05.py`):** Turm gegen fp32 mit exakt entquantisierten
  Gewichten: je Schicht relativer L2 2-5e-4, Ende zu Ende 2,0-6,4 % (bf16-Rechnung 6,6-23,4 %, fp16 ist also 3-4 mal näher).
  Gewichte bit-gleich zum Original (223 BF16-Tensoren; MXFP8-Codes 100 %, NVFP4-Codes 96,3-96,6 %).
- **belegt:** Ein quantisierter Turm wurde für den zai-org-FP8-Checkpoint nie gebaut (dort BF16; globale fp8-Konfig ergab NaN).

### 1.4 Vorverarbeitung

- **belegt:** `processor_config.json`: Bild: Mittel/Std CLIP (0,48145466 / 0,4578275 / 0,40821073 und 0,26862954 / 0,26130258 /
  0,27577711), Patch 14, Zeitpatch 2, Merge 2, `min_image_tokens` 16, `max_image_tokens` 8000, `patch_expand_factor` 1.
  Video: `max_image_tokens` 240000, fps 2 (Produktion: `video: 0`).
- **belegt:** `smart_resize` richtet nach oben auf Faktor 28 aus, Binärsuche `t*h*w <= max_pixels`; Budget = Token x 2 x 28^2.
  Standardmodus `pad`: Seitenverhältnis erhalten, bikubisch, rechts/unten mit Null auffüllen (vor der Normierung),
  Hochskalieren nur unter `min_pixels`.
- **belegt:** Ein Standbild wird auf Zeit 2 wiederholt (grid_t = 1); Patch-Reihenfolge (C, tp, ph, pw) = 1176 Werte je Patch,
  merge-gruppiert.
- **belegt:** Chat-Template erzeugt `<|begin_of_image|><|image|><|end_of_image|>` (`chat_template.jinja:51,63`); die
  PromptReplacement ersetzt `<|image|>` durch `grid_t*h*w/4` Kopien von `image_token_id` 154854; Anfang/Ende 154830/154831.
  Schlüssel in `config.json`: `image_start_token_id`, `image_end_token_id`, `image_token_id` (oberste Ebene).
- **belegt:** Größtes Bild 80x100 Einbettungen = 8000 Token = 32 000 Patches (`max_image_tokens`). Der Commit-Text von
  d81d54535 nennt 31 684 Patches / 7 921 Einbettungen (älteres quadratisches Probebild): kleine Abweichung, für V2
  gilt 8000.

### 1.5 Positionskodierung

- **belegt:** Das Textmodell ist NoPE (`mla_use_nope` wahr, `qk_rope_head_dim` 0, Indexer `rope_dim` 0). Die Konfiguration
  hat weder `rope_parameters` noch `mrope_section`; `_uses_mrope` liefert damit falsch (`v1/vllm/transformers_utils/config.py:519-533`,
  `configs/glm5_next.py:31,127`). V1 benutzt also eindimensionale Positionen, `get_mrope_input_positions` (`glm4_1v.py:1817-1850`)
  wird nie aufgerufen. Jedes Bildtoken verbraucht eine Position.
- **abgeleitet:** Damit ist der Bildteil für den Text rein „Einbettungen an Token-Stellen“. Es gibt keine Positionsgeschichte
  im Textmodell, die vom Bild abhängt.

### 1.6 Einspeisung in Stufe 0 und Speicher

- **belegt:** Der Turm läuft nur auf PP-Stufe 0; spätere Stufen bauen `StageMissingLayer` (Port von vllm#60238), der Lader
  überspringt Turm-Tensoren dort (Commit c47e6e5d2; Bootlog: „multimodal model ['visual']“ übersprungen auf PP1-PP4).
- **belegt:** Encoder-Profil im V2-Runner von vLLM (vllm#47985, 60129d23d) und begrenzte Dummy-Video-Suche (vllm#48729,
  35b8bdcbd); Boot +3,6 s.
- **belegt (Commit d81d54535, STAND:345-358):** Der Turm rechnet MLP, Projektionen und Merger in Zeilenstücken von 4096
  (`_ROWS_PER_CHUNK`); größtes Bild: Aktivierungsspitze 1338 -> 720 MiB, 3,6 s auf einer RTX 8000. Ohne Stückelung war der
  PP0-KV-Pool zu klein (1,37 < 1,59 GiB) und 524k Kontext bootete nicht. Test `tests/models/glm5next/test_vision_row_chunks.py`.
- **belegt (STAND:345-358):** A/B mit und ohne Bildteil: Prefill 4,27 s, Decode 41,8 tok/s, GSM8K 29/29 gleich, Spitze Karte 0
  +174 MiB, KV-Pool 578 061 gegen 676 645 Token. Bilder (auf 2048 px, ~3 662 Token): erstes Token 2,8-4,6 s, zwei Bilder 6,3 s;
  Prüfclient-Lauf `glm_vision_run_2026-11-05-d.log` (blume 3,80 s, segelboote 3,68 s, heli 3,55 s, mini 3,00 s,
  medikationsplan 2,83 s, handschrift 4,59 s, zwei_bilder 6,31 s bis zum ersten Token; Decode 29-48 tok/s).
- **belegt:** Produktionseintrag `GLM-5.3-Flash-320B-A18B-NVFP4-DFlash2-vllm` (`llama-swap/config.yaml:208-241`):
  `--limit-mm-per-prompt '{"image":12,"video":0}'`, `--mm-processor-cache-gb 1` (Vorgabe 4 GiB hätte bis zu 8 GiB Host-RAM
  gekostet), PP5, Partition 14,7,7,7,10, `--max-model-len 524288`. In V1 war Stufe 0 = Karte 0 = RTX 8000 (Turing).
- **belegt:** Fünf Ursachen, die beim Port gefunden wurden (STAND:325-365): Lader, Profil, Zeilenstücke, Budget der
  Rotary-Tabelle, Quantisierungsnamen. Händisch geprüfte Bilder: Hubschrauber, Blume/Ameise, Segelboote, Medikationsplan
  (zehn Zeilen fehlerfrei), Handschrift.
- **belegt:** Der GLM-Chat-Template kennt kein `enable_thinking`, nur `reasoning_effort` (Prüfclient setzt es über Umgebung).

## 2. Was V2 hat und wiederverwendbar ist

Grundregel: so viel gemeinsam wie möglich, nur das Nötigste GLM-spezifisch. Jede Zeile nennt, was gebraucht wird.

### 2.1 Turm (`v2/crates/onecat-vision`, 8027 Zeilen)

- **belegt:** `tower.rs` ist ein generischer ViT, dessen Konfiguration aus Tensorformen abgeleitet wird
  (`load.rs:642-678`, `infer_patch_embed_dims` kennt 5D-Conv3d, 4D und 2D; Köpfe aus `hidden`, 64 passt in die Suche
  `load.rs:671-678`). Normen: LayerNorm oder RMSNorm. MLP: GELU fc1/fc2 oder SwiGLU gate/up/down über `concat_2way` +
  `silu_and_mul_fp16`. 2D-RoPE aus Host-Tabellen (`build_rope_2d_tables`, `inv_freq = 1/theta^(2j/half_dim)`): bei Kopfbreite
  64 je 16 Frequenzen für h und w, gleich dem GLM-Aufbau (abgeleitet). Merge-gruppierte Patch-Reihenfolge, `spatial_merge_fp16`.
- **belegt:** Gewichte sind **nur FP16** (`VisionLinear` über `onecat_gemm_fp16`).
- **belegt (Lücken für GLM):** (a) q/k-Norm je Kopf fehlt; (b) das SwiGLU des Turms ruft die Klemme nicht (der Kern kann sie:
  `rmsnorm.cu:360-400,727-759`, `limit <= 0` schaltet ab); (c) der GLM-Merger hat keine Entsprechung (V2 kennt zweischichtige
  Projektoren `merger.linear_fc1/fc2` oder `merger.mlp.0/2`); (d) `rope_theta` fest 10000 (gleich GLM); (e) `VisionArch::from_model_hint`
  kennt kein GLM und fällt auf `QwenVl` mit `use_mrope_3d = true` (`arch.rs`); (f) GELU ist die tanh-Näherung
  (`vit_ops.cu:5,268-275`), GLM-Merger ist exakt (erf).
- **belegt:** `vit_ops.cu` (1132 Zeilen, `ops_vision.h`): Normierung+Patchify, LayerNorm, GELU, `rope_2d`, `spatial_merge`,
  `scatter_embed`, `layerscale_add`, `varlen_sdpa` (CUDA-Kerne, FP32, Warp je Anfragezeile, online Softmax, D = 64/72/80/128,
  keine mma, kein sm75-Pfad).
- **belegt:** `VisionWorkspace::ensure_capacity` legt Puffer für das ganze Bild an; keine Zeilenstückelung.
  **abgeleitet (grobe Rechnung, Annahme: etwa 17 Puffer von N x Hidden bis N x Zwischenbreite):** bei 32 000 Patches rund
  2,0 GiB ganzes Bild gegen rund 1,05 GiB mit 4096-Zeilen-Stücken für MLP und Merger. V1 maß 1338 -> 720 MiB. Die genaue V2-Zahl
  gibt `estimated_vram_bytes` (offen: nicht ausgeführt).

### 2.2 Quantisierte GEMMs

- **belegt:** `onecat_gemm_nvfp4` RAW (`[N,K/2]` Codes + `[N,K/16]` FP8-Skalen, `global_scale_host`, `bias`, `workspace`);
  für M über der Direktgrenze (16 bei RAW) und mit Arbeitsbereich Entquantisieren nach FP16, dann cuBLAS (`nvfp4_repack_dequant.cu`
  um 780-990). Verlangt `k % 16 == 0`.
- **belegt:** `onecat_gemm_fp8` mit Layout `FP8_MX32` (Block 1 x 32, E8M0-Bytes [N,K/32]) und Arbeitsbereich für den
  Prefill-Pfad (`tests/test_fp8_mx32.cu`); das ist das Format der GLM-Attention-Gewichte.
- **belegt:** `LinearWeight` löst beide Formate und ruft sie mit `forward_bias` (`linear_weight.rs:78-229,279`).
  Der Packer kennt MXFP8 schon (`prepare_fp8_linear`, `pack_glm5_layers.rs:19-84`: MXFP8-Skalen als E8M0-Bytes, Layout `fp8_mx32`).
- **offen:** Ob der NVFP4-Prefill-Entquantpfad das Bias im Beschreiber auch bei M über 16 anwendet (Beschreiber hat das Feld; Pfad
  nicht gelesen). Ohne Bias in der Entquantroute wäre der Turm falsch (alle Turm-Schichten haben Bias).
- **abgeleitet:** Für den Turm ist immer M groß (Hunderte bis Tausende Zeilen); die Wege sind also die Entquant-cuBLAS-Wege
  (Tensorkerne über cuBLAS auf Volta wie Turing). Der Entquantkern selbst läuft auf V100; ob ein sm75-Pfad des Entquantkerns
  nötig/vorhanden ist, ist **offen** (relevant nur, wenn der Turm auf einer RTX-Stufe läuft).

### 2.3 Bildbrücke und PP

- **belegt:** `blocks/vision_bridge.rs` (770 Zeilen): `VisionBridge::try_from_arena` (nur wenn `visual.*` im Arena),
  `VisionEmbedCache` (Host-LRU, 64 Einträge / 128 MiB, Schlüssel (content_hash, grid_thw)), `prepare_prefill`,
  `encode_and_scatter`, `MAX_VIT_SUBBATCH_MERGED_TOKENS = 4096` (ein Bild über dem Wert lässt sich nicht teilen, weil die
  Attention über das ganze Bild geht), `VisionEmbedCacheHook`.
- **abgeleitet:** Ein 8000-Token-Einbettungsblock = 62,5 MiB (8000 x 4096 x 2 B); der Cache fasst damit zwei Maximalbilder.
- **belegt:** `StepDeviceStaging` (`blocks/step_io.rs`) hält `vision_bridge: Option<Box<VisionBridge>>`, `stage_vision_inputs`,
  `take_staged_vision_inputs`, `encode_and_scatter_vision`.
- **belegt:** Vorbild DeepSeek V4.1 Stufe 0: `embedding_lookup_fp16` -> `step_io.encode_and_scatter_vision` -> `hc_init`
  (`deepseek_v41/forward.rs:215-260`), `has_vision_tower()` `:648`. GLM hat dieselbe mHC (`glm5/stage.rs:194-200` `init_streams`).
- **belegt:** Die GLM-Stufe: `forward_with` (`glm5/stage.rs:172-215`) macht auf der ersten Stufe `embedding_lookup_fp16` in
  `scratch.embedded` (`:184-193`) und dann `init_streams` (`:194-200`). Das ist die Einfügestelle: Einstreuen zwischen den
  beiden Aufrufen. `Glm5Runner::forward_prepared` (`runner_model.rs`) ruft `stage.forward` mit `d_token_ids` und hat kein
  `step_io.encode_and_scatter_vision`.
- **belegt:** PP-Engine: `prefill_pipe.rs:371-390` legt die Zielzeilen je Prefill-Stück neu fest (außerhalb = -1), ein Bild über
  mehrere Stücke ist also vorgesehen; `coordinator.rs:337` nimmt `has_vision_tower` aus dem Pool von Stufe 0;
  `stage_worker.rs:444` prüft je Stufenpool; nicht erste Stufen haben `vision_inputs: Vec::new()`. Bild-Rechnung ist damit nur
  auf Stufe 0 nötig (abgeleitet).
- **belegt (Gegenpunkt):** Weil die Attention über das ganze Bild geht, muss der Turm das Bild in einem Zug
  rechnen (Untergrenze: MLP-Zeilen in 4096er Stücken, Attention ganz); die Bildtoken selbst können dann auf mehrere Prefill-Stücke
  verteilt werden (Zeilen werden gestreut, Rest kommt aus dem Cache).

### 2.4 Server und Scheduler

- **belegt:** `onecat-serve/src/media_parse.rs:12,169,179` fügt den allgemeinen Platzhalter
  `<|vision_start|><|image_pad|><|vision_end|>` in den Nachrichtentext ein; `vision_expand.rs` zerlegt den gerenderten Text und
  setzt `vision_start_token_id`, N x `image_token_id`, `vision_end_token_id` aus `VisionModelMetadata::from_model_dirs`
  (`vision_input.rs`; liest `config.json` `vision_start_token_id`/`vision_end_token_id`/`image_token_id`, `preprocessor_config.json`
  und `max_image_tokens` aus `vision_config`). Je Architektur gibt es Zweige in `expand_single_media_item`
  (`plan_deepseek_v41_grid`, `prepare_inkling2_image`).
- **belegt (Lücken für GLM):** GLM nennt die Schlüssel `image_start_token_id`/`image_end_token_id` (nicht gelesen, es gelten
  Qwen-Standardwerte); `max_image_tokens` steht in `processor_config.json`, nicht in `vision_config`; `preprocessor_config.json`
  fehlt. `build_mrope_3d_positions` läuft bei `use_mrope_3d` (für GLM verkehrt: V1 benutzt 1D).
- **belegt:** `validate_media_support` prüft `has_vision_tower` (`vision_input.rs:663-690`).
- **belegt:** `scheduler/vision_prefix.rs` (620 Zeilen): Präfix-Schlüssel mit Bild-Hash statt Platzhalter-Token
  (`PrefixKey::from_tokens_with_images_for_lora`), `common_multimodal_prefix_len`.
- **offen:** Wie V2 das GLM-Chat-Template mit Bildinhalten rendert. V1-Template (`chat_template.jinja:51,63`) erzeugt
  `<|begin_of_image|><|image|><|end_of_image|>` selbst aus Inhaltsteilen; V2 fügt den Qwen-Platzhalter in den Text. Welche der
  beiden Seiten gewinnt (Template mit Inhaltsteilen oder Platzhalter-Zerlegung), muss vor C2.1 geklärt werden.

### 2.5 Packer

- **belegt:** `onecat-weights/src/pack_vision.rs`: sammelt `model.visual.*` -> `visual.*`, wandelt BF16/F32/FP8-Block-128
  (`weight_scale_inv`) nach FP16, flacht das 5D-Patch-Gewicht zu 2D, `dedup_replicated`. **Kein** Entquantierer für MXFP8
  (E8M0) oder NVFP4 (`weight_scale`, `weight_scale_2`). Einhängestellen: `pack_qwen4.rs:218`, `pack_dsv41.rs:415`, `pack_inkling2.rs`.
- **belegt:** Der GLM-Packer (`pack_glm5.rs`, 292 Zeilen) schreibt `embed_tokens` (Stufe 0), Norm und LM-Kopf (letzte Stufe), die
  Schichten und die Experten; **er hat keinen Vision-Zweig** (Suche nach `vision|visual` in `pack_glm5*.rs`: keine Treffer).
- **belegt:** `prepare_fp8_linear` (`pack_glm5_layers.rs:19-84`) und `prepare_moe_or_dense_mlp` (`pack_glm5.rs:208-226` für
  dichte MLPs) decken MXFP8 und NVFP4 des Textteils ab; die Turm-Namen (`attn.qkv`, `mlp.gate_proj`) unterscheiden sich
  (abgeleitet), der Kern der Umwandlung ist wiederverwendbar.

### 2.6 Planer

- **belegt:** `onecat-plan` kennt Vision nur für Qwen4: feste 856 MiB (`qwen4_budget.rs:387-393`). Für GLM
  (`glm_budget.rs`, `glm_scratch.rs`) gibt es nichts; das Muster „fester Wert“ wäre nicht tragfähig, weil der Arbeitsbereich
  von Bildgröße und Stückelung abhängt.

## 3. Kernbedarf für Volta und Turing

Native Turing-Kerne sind Pflicht (Regel `<op>_sm75.cu` und CMake `1cat_kernels_sm75`, `AGENTS.md`/Architektur-Dokument:
`lmem == 0B`, ABI-Gleichlauf in drei Dateien, <= 1500 Zeilen je `.cu`).

| Nr. | Kern | Zustand | Volta | Turing |
|---|---|---|---|---|
| K1 | Bidirektionale varlen Attention, D = 64, FP16, Tensorkerne | **neu** (Ersatz für `vision_varlen_sdpa`) | HMMA.884, Muster `flash_v100_paged_prefill_kernel` (`paged_attn_prefill.cu`, kausal-Schalter, paged) ohne Paging, ohne Maske | **nativ m16n8k8 + ldmatrix** mit Helfern aus `kernels/common/mma_sm75.cuh`; vorhandene sm75-Attention (`dflash2_ctx_attn_sm75.cu`, `paged_attn_decode_gqa_sm75.cu`, `mla_latent_int8_tc_sm75.cu`) als Vorlage, ein sm75-Prefill gibt es nicht (belegt, Verzeichnisliste) |
| K2 | q/k-RMSNorm je Kopf + 2D-RoPE | vorhandene `rmsnorm`-Kerne über eine Sicht [N x Köpfe, 64]; **offen**, ob die Zeilenbreite 64 im Kern erlaubt ist; sonst ein kleiner fusionierter Kern (RMSNorm 64 + RoPE) | gleich | gleich, generisch (kein Turing-Sonderweg nötig, elementweise) |
| K3 | Geklemmtes SwiGLU | **vorhanden** (`onecat_silu_and_mul_fp16`, `limit`) | ja | ja (selber Quellcode, beide Architekturen gebaut; **offen:** CTest für `limit` auf sm75) |
| K4 | Exakte GELU (erf) für den Merger | **neu, klein**: Schalter am vorhandenen Kern (`vit_ops.cu:268-275` hat tanh) | ja | ja |
| K5 | GEMMs MXFP8 und NVFP4 (Prefill, M groß) | **vorhanden** (Entquant + cuBLAS); Bias-Verhalten **offen**, sm75-Entquant **offen** | ja | cuBLAS-Tensorkerne |
| K6 | Patch-Einbettung (GEMM über 1176) | **vorhanden** (FP16-GEMM, Patchify mit `dst_channel_first`) | ja | ja |
| K7 | Downsample (Conv2d 2x2 Schritt 2) | **kein Kern:** GEMM über die vom `spatial_merge` gelieferte Gruppe [Sub(mh,mw)][1024] mit **beim Packen umgeordnetem Gewicht** (Conv-Ordnung [o,c,kh,kw] gegen Gruppenordnung sub*1024+c; abgeleitet) | ja | ja |
| K8 | Normierung + Patchify mit CLIP-Mittel/Std | **vorhanden**; ob Mittel/Std konfigurierbar sind, **offen** | ja | ja |

Abschätzung für K1 (abgeleitet, eigene Rechnung): bei N = 32 000 Patches, 24 Schichten, Q·K^T und P·V mit je 2·N^2·1024 FLOP
etwa 4,2·10^12 FLOP je Schicht, 10^14 FLOP insgesamt. Auf CUDA-Kernen in FP32 sind das mehrere zehn Sekunden (V100 etwa
15 TFLOP/s FP32 bei bester Auslastung, ein Warp-je-Zeile-Kern liegt deutlich darunter), gegen 3,6 s Gesamtzeit in V1 mit FA2-sm75.
Das ist der einzige Kern, der die erste-Token-Zeit bei großen Bildern bestimmt. Kleine Bilder (3 662 Token, 14 600 Patches)
liegen bei etwa einem Fünftel davon (N^2).

## 4. Arbeitspakete

Reihenfolge laut Portliste: nach C1, vor der Abnahme. Peuqui-Regel (STAND:83): V1-Verfahren gesammelt portieren, je Port ein
Commit mit Kernprüfung auf der Zielkarte, Kontrolllauf und A/B erst am Schluss; Pack-Formate bündeln, einmal neu packen.
Jedes Paket hat genau einen Test, der am alten Code scheitert.

| Paket | Inhalt | Hängt ab von | Test (scheitert am alten Code) |
|---|---|---|---|
| **C2.0** Klärung Chat-Template/Platzhalter | Entscheiden, wie GLM-Bildinhalte gerendert werden (offen 2.4); Entscheidung festhalten | - | Test der Prompt-Erweiterung: ein GLM-Gespräch mit einem Bild ergibt `<|begin_of_image|>`, N x 154854, `<|end_of_image|>` mit N = Gitter/4. Alt: Qwen-Ids |
| **C2.1** Metadaten und Architektur | `VisionArch` um eine generische Variante (oder Erkennung `glm5_next`) erweitern; Schlüssel-Aliase `image_start_token_id`/`image_end_token_id`; `max_image_tokens` aus `processor_config.json`; `use_mrope_3d = false` | C2.0 | `vision_metadata_from_glm_checkpoint_dir`: Fixtur mit `config.json`/`processor_config.json` des Checkpoints liefert 154854/154830/154831, 8000, keine M-RoPE. Alt: Qwen-Standardwerte, M-RoPE an |
| **C2.2** Vorverarbeitung | Rust-Fassung von `smart_resize` (Binärsuche, Faktor 28), bikubisch, seitenerhaltendes Auffüllen mit Null, Budget 8000; Gitter und Tokenzahl; Modus als Daten (nicht Qwen-Strecken) | C2.1 | Goldwerte aus dem V1-Prozessor (Gitter und Hash der Patch-Bytes für mindestens die sieben Prüfbilder, einmalig außerhalb des Repos erzeugt, als Daten abgelegt): Gitter gleich, Pixelabweichung unter Grenze; Randfall 20x200000 (Rotary-Tabelle). Alt: Strecken, andere Gitter |
| **C2.3** Packer Vision | Zweig in `pack_glm5.rs` nur für Stufe 0: Turm-Tensoren gepackt lassen (MXFP8 `fp8_mx32` über `prepare_fp8_linear`, NVFP4 mit Skalen und `weight_scale_2`), Downsample-Gewicht umordnen, Patch-Gewicht flach, BF16 -> FP16 der Reste; nichts auf Stufen 1-4 | A3 (Packformat bündeln) | `pack_glm5_vision_stage0_only`: Stufe 0 enthält 547 `visual.*`-Tensoren in 372,5 MiB, Stufen 1-4 keinen; Downsample-Permutation gegen Referenz (Conv2d-Ergebnis gleich GEMM-Ergebnis). Alt: kein Vision-Zweig |
| **C2.4** LinearWeight nach unten | `LinearWeight` aus `onecat-models` in eine untere gemeinsame Schicht verschieben, die der Turm benutzen darf (SSOT, kein Doppelbau); `VisionLinear` wird darauf aufgebaut | - | bestehende `linear_weight_tests.rs` laufen am neuen Ort; neuer Test: Turmschicht mit NVFP4-Gewicht gegen FP16-Entquantreferenz (Bias an). Alt: Turm kennt nur FP16 |
| **C2.5** Turm-Erweiterungen (generisch) | q/k-Norm je Kopf (optional per Gewicht vorhanden), `swiglu_limit` aus Konfiguration, Merger-Aufbau (Downsample-GEMM, proj, LayerNorm, GELU exakt, geklemmtes SwiGLU, down), Zeilenstückelung 4096 für MLP/Merger/Projektionen, Arbeitsbereich nach Stückelung dimensionieren | C2.4, K2-K4 | `glm_tower_matches_fp32_reference`: Turm gegen fp32-Referenz mit exakt entquantisierten Gewichten, relativer L2 am Ende <= 6,4 % (V1-Messung), je Schicht <= 5e-4; zweiter Test: gestückelte und ungestückelte Rechnung bitgleich. Alt: Turm lehnt das Gewichtsset ab |
| **C2.6** Kern K1 (Volta) | Tensorkern-Attention D = 64 | - | CTest gegen die CUDA-Kern-Referenz `vision_varlen_sdpa` (Formen: 1, 14 600, 32 000 Patches, mehrere Bilder, `cu_seqlens`), Fehler im FP16-Rahmen; `lmem == 0B` (audit-ptx); ABI-Gleichlauf. Alt: Kern fehlt |
| **C2.7** Kern K1 (Turing) | dasselbe nativ sm75 | C2.6 (Referenz, Aufbau) | derselbe CTest auf der RTX; `<op>_sm75.cu`, CMake `1cat_kernels_sm75`; audit-ptx. Alt: Kern fehlt |
| **C2.8** K2/K4 | Falls nötig kleiner fusionierter q/k-Norm+RoPE-Kern und erf-Schalter am GELU-Kern | C2.5 | CTest je Kern gegen Host-Referenz; sm75 gleich |
| **C2.9** GLM-Runner verdrahten | `Glm5Runner` hält die `VisionBridge` (nur Stufe 0, aus dem Arena, wenn `visual.*` da), `forward_with` streut nach `embedding_lookup_fp16` und vor `init_streams`; `has_vision_tower` im PP-Fluss; Anfragen mit Bild an eine Stufe ohne Turm weisen ab | C2.1, C2.3, C2.5 | `glm_stage0_scatters_vision_rows`: Stufe mit Mini-Turm, Einbettungen an markierten Zeilen gleich den Turm-Ausgaben, andere Zeilen gleich der Texteinbettung; Prefill-Stückgrenze mitten im Bild. Alt: `vision_inputs` wird ignoriert |
| **C2.10** Planer und Speicher | Formel für Turm-Gewichte und Arbeitsbereich in `onecat-plan` (eine Formel, auch von `VisionWorkspace::estimated_vram_bytes` benutzt, SSOT), Abzug auf Stufe 0; Obergrenze Bildgröße aus `max_image_tokens`; Cache-Größe als Konfiguration | A4, C2.5 | `plan_glm_stage0_with_vision_reserves_tower_bytes`: Planer-Ergebnis mit Bildteil hat weniger KV-Blöcke auf Stufe 0 als ohne; Summe passt zur Speichermessung des Turms (Messung auf Karte). Alt: Planer kennt Vision für GLM nicht |
| **C2.11** Präfix-Cache mit Bild | Bild-Spannen im Präfix-Schlüssel und in den KDA-Schnappschüssen (GLM hat zustandsbehaftete KDA-Schichten, C1) | C1, C2.9 | `glm_prefix_cache_hits_same_image_misses_other_image`: gleiche Frage mit gleichem Bild trifft, mit anderem Bild nicht, Ausgabe bit-gleich zum Lauf ohne Cache. Alt: Bild-Hash wird bei GLM nicht in den Schlüssel einbezogen (**offen**: Anschluss geprüft?) |
| **C2.12** Abnahme | Prüfclient `glm_vision_client_2026-11-05.py` (sieben Fälle) gegen V2; Turm gegen fp32; V1/V2-Vergleich der Einbettungen für die Prüfbilder; Speicher und Kontext; L0-L4-Gate | alle | Abnahme: Fälle händisch lesen (Medikationsplan zehn Zeilen, Handschrift, zwei Bilder), Einbettungen V2 gegen V1 mit Kosinus >= V1-Toleranz, erstes Token je Bild gegen V1-Tabelle (1.6) |

Hinweise zur Reihenfolge: C2.6/C2.7 sind unabhängig und können parallel zu C2.1-C2.5 laufen; bis sie da sind, rechnet C2.5 mit dem
vorhandenen CUDA-Kern-`vision_varlen_sdpa` (richtig, langsam), er dient danach als Referenz. Pack-Änderung (C2.3) zusammen mit den
übrigen A3-Änderungen, damit nur einmal neu gepackt wird (STAND:83: fünf Stufen etwa 47 min, am 17.12. gemessen).

## 5. Risiken und offene Entwurfsfragen (mit Empfehlung)

1. **Stufe 0 ist in V2 eine V100, in V1 war es eine RTX.** Der Turm kostet dort Kontext (V1: 0,68 GiB BF16 entsprachen
   rund 139 000 Token von 524k; V2 hat auf Stufe 0 15 953 Blöcke = 255 232 Token, STAND:83). Empfehlung: Turm gepackt (372,5 MiB)
   plus gestückelter Arbeitsbereich, Stufe 0 behalten (Infrastruktur bestehend), Planer rechnet den Abzug (C2.10). Alternative
   „Turm auf RTX-Stufe, Einbettungen über PP schicken“ erst nach Messung: es würde die Stufenlogik verändern (Bildzeilen müssten
   an Stufe 0 zurück). **Entscheidung mit A3/A4 abstimmen.**
2. **Gepackt oder FP16?** Gepackt spart etwa 0,7 GiB, kostet aber Entquantierung je Aufruf und hängt am Bias-Verhalten des
   Prefill-Pfads (offen). Empfehlung: gepackt, Messung der Turmzeit (kleines und großes Bild) im Rahmen C2.5/C2.12; erst wenn
   die Entquantierung die erste-Token-Zeit sichtbar verlängert, den Ausweg „Entquantieren beim Laden nach FP16“ prüfen. Beste
   Geschwindigkeit UND größter Kontext (Regel 18.12.) heißt: beide Varianten messen, nicht raten.
3. **Attention-Kern fehlt (K1).** Ohne ihn ist ein 8000-Token-Bild unbrauchbar langsam. Empfehlung: C2.6/C2.7 zuerst starten, mit
   Referenz im selben Test; nativ sm75 ist Pflicht (Regel 17.12.).
4. **Schichtinversion `LinearWeight`.** Empfehlung: C2.4 (verschieben, nicht kopieren). Ein zweiter Bau in `onecat-vision`
   wäre doppelte Wahrheit.
5. **GELU erf gegen tanh.** Differenz sicher klein, aber nur gegen V1-Referenz belegbar. Empfehlung: erf als Schalter am
   bestehenden Kern (K4); nicht auf tanh abkürzen.
6. **Vorverarbeitung gleich zu V1?** Bikubisch und Auffüllen sind für Tokenzahl (Gitter) zwingend gleich; die Pixelwerte dürfen
   um Rundung abweichen (Rust `image`-Crate gegen PIL, **offen**: Filter-Definition gleich?). Empfehlung: Gitter bitgleich,
   Pixel mit Toleranz, und Qualitätsvergleich der Einbettungen (C2.12).
7. **Chat-Template und Platzhalter (offen, 2.4).** Entscheidung vor C2.1.
8. **Präfix-Cache und KDA (C1).** Ein Bild liegt mitten im Prompt; ein Treffer verlangt den KDA-Zustand an der Blockgrenze
   davor. Empfehlung: erst nach C1 anschließen (C2.11), vorher Bild-Anfragen ohne Präfix-Treffer laufen lassen.
9. **Einbettungs-Cache und Host-RAM.** 128 MiB fassen nur zwei Maximalbilder; V1 begrenzt den Verarbeiter-Cache auf 1 GiB
   (`--mm-processor-cache-gb`). Empfehlung: Größe als Konfiguration, nicht fest (C2.10), Wert mit AIfred-Last abstimmen.
10. **`--limit-mm-per-prompt` (12 Bilder).** In V2 nicht gelesen (**offen**: Grenze je Anfrage vorhanden?). Empfehlung: Grenze
    in der Medien-Validierung, Wert aus der Eintragskonfiguration.
11. **Profilierung beim Boot.** V1 rechnet beim Start ein Dummy-Bild (+3,6 s) und plant danach den KV-Pool. V2 plant statisch.
    Empfehlung: statische Formel (C2.10) plus Prüfung beim ersten Boot, dass das größte Bild nicht zum Speicherfehler führt.
12. **Die Lastenverteilung mit DFlash2/MTP (B2) und Taps.** Bild-Anfragen sind Prefill-Anfragen; Spekulation läuft danach
    unverändert (abgeleitet). Empfehlung: ein Bild-Lauf mit aktivem DFlash2 in der Abnahme.

## 6. Statusliste

| Punkt | Status |
|---|---|
| V1-Turm, Quantisierung, Prozessor, Positionen, Speicher belegt | erledigt (Abschnitt 1) |
| V2-Bestand (Turm, Brücke, PP, Server, Präfix, Packer, Planer) gesichtet | erledigt (Abschnitt 2) |
| Kernbedarf K1-K8 | erledigt (Abschnitt 3); K1 neu, K4 neu klein, K2/K5 mit offenen Fragen |
| C2.0 Template/Platzhalter | offen |
| C2.1 Metadaten, Architektur | offen |
| C2.2 Vorverarbeitung | offen |
| C2.3 Packer Vision | offen (mit A3 bündeln) |
| C2.4 LinearWeight verschieben | offen |
| C2.5 Turm-Erweiterungen | offen |
| C2.6 Kern K1 Volta | offen |
| C2.7 Kern K1 Turing (nativ) | offen |
| C2.8 K2/K4 | offen |
| C2.9 Runner-Verdrahtung | offen |
| C2.10 Planer, Speicher | offen (A4) |
| C2.11 Präfix-Cache mit Bild | offen (C1) |
| C2.12 Abnahme | offen |
| Offene Prüfungen (nicht gelesen): Bias im NVFP4-Prefill-Pfad; sm75-Entquantkern; RMSNorm-Kern bei Zeilenbreite 64; CTest `limit` auf sm75; Mittel/Std im Patchify konfigurierbar; PIL-gegen-`image`-Filter; `--limit-mm-per-prompt`-Gegenstück; Bild-Anschluss im Präfix-Schlüssel für GLM; genaue Zahl `estimated_vram_bytes` | offen |
