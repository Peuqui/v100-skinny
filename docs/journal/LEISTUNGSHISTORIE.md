# Leistungshistorie der Produktionsmodelle auf dem Mini (Stand 04.11.2026, Abschluss-Sweep)

**Neuester Stand: Abschnitt „04.11.2026: Abschluss-Sweep“ am Ende** (alle sechs Produktionseinträge gemessen, dazu der Verlauf seit August je Modell). Die Abschnitte 1 bis 9 sind die Historie bis 18.10.; Qwen3.8-Flash-Next (Abschnitt 2) ist seit 21.10. eingefroren und seit 04.11. gelöscht.

Zusammengestellt am 02.10. abends aus STAND, Journal, Memory und Messlogs (nur gelesen, nichts neu gemessen); Abschnitt 8 ergänzt am 03.10. die Abschlussmessung und die Produktionsumstellung; Abschnitt 9 ergänzt am 17.10. den Zeitraum vom 03.10. bis 17.10.2026 (Nachtrag 18.10.: Umstellungen 17.10. abends, 18.10. vormittags, mittags und abends) (Produktionsumstellungen, Meilensteine, Verworfenes, Vergleich 03.10. → 17.10. in 9d). Jede Zahl hat Datum, Bedingungen und Datei:Zeile; in Abschnitt 9 stattdessen den STAND-Block nach seiner Überschrift und die Logdatei, weil sich die STAND-Zeilen mit jedem neuen Block verschieben. Richtung: Zeiten (s, ms, min:s) – weniger ist besser; tok/s und Annahme – mehr ist besser. Zeiten über 60 s stehen als min:s.

**Quellen (Kürzel → absoluter Pfad)**
- STAND = /home/mp/Projekte/vllm-research/v100-skinny/STAND.md
- FNOP = /home/mp/Projekte/vllm-research/v100-skinny/FLASH-NEXT-OPERATING-POINT.md
- PLEK = /home/mp/Projekte/vllm-research/v100-skinny/docs/PLE-KASKADE-ENTWURF.md
- J/ = /home/mp/Projekte/vllm-research/v100-skinny/docs/journal/
  - TUR = TURING-COEXISTENCE-HANDOVER.md
  - DSH = DEEPSEEK-VLLM-HANDOVER.md
  - QWH = QWEN4EXP-PORT-HANDOVER.md
  - SLH = SPEC-LONGCTX-HUNT.md
- HO/ = /home/mp/Projekte/vllm-research/v100-skinny/handover/
- UC/ = /home/mp/Projekte/vllm-research/v100-skinny/upstream-contrib/03-1cat-issues/
- RES = /home/mp/Projekte/vllm-research/vllm-bench/RESULTS.md
- BS/ = /home/mp/.cache/bench-scripts/
- Q/ = /home/mp/.cache/bench-scripts/quality_2026-09-27/
- clean = /home/mp/.cache/bench-scripts/ab_next_clean_2026-10-02.log
- CFG = /home/mp/.config/llama-swap/config.yaml
- MEM/ = /home/mp/.claude/projects/-home-mp-Projekte-AIfred-Intelligence/memory/
  - dspark = project_dsv4_dspark_tuning_2026-09.md
  - dio = project_safetensors_direct_io.md
  - m26 = project_1cat_merge_2026-09-26.md
  - m30 = project_1cat_merge_2026-09-30.md
  - ho14 = project_session_handover_2026-09-14.md
  - turfix = project_three_turing_fixes_measured.md
  - drafter = project_drafter_skip_checkpoint_weight.md
  - memhigh = reference_llamaswap_memoryhigh.md
  - pcache = project_dsv4_prefix_cache_evicted.md
  - pledisk = project_ple_disk_fast_path.md

**Messverfahren (Kürzel in den Tabellen)**
- **M-lang:** BS/dsv4_bench.py --lang.
  - Prompt: Fülltext aus 22 Wörtern; temp 1,0, top_k 40, Thinking aus, max. 500 Tok.
  - TTFT = Zeit bis zum ersten Content-Token.
  - Schritt = (Ende − erstes Token) / Drafts.
  - Annahme/Runde = 1 + angenommene Token / Drafts.
  - Jeder Prompt läuft zweimal; der zweite Lauf trifft den Präfix-Cache.
  - Länge: 905 Sätze ≈ 18k DSv4-Tok; 900 Sätze ≈ 14,6k Qwen-Tok; 1800 Sätze ≈ 35,6–35,9k DSv4-Tok bzw. 29,2k Qwen-Tok.
- **M-kurz:** dasselbe Skript ohne --lang (Prosa „Regenbogen“, Code „LRUCache“).
- **M-greedy:** BS/lookup_bench_greedy.py; temp 0; Prosa, Code und Bearbeitung (eine Datei mit 1.460 Tok umbenennen).
- **M-probe:** BS/prefill_probe.py; gleicher Fülltext wie M-lang.
- **M-speed:** tools/mtp-diagnostics/speed_27b.sh bzw. speed_dflash.sh.
  - Greedy, 400 Tok, Median aus 5 Läufen, 32k Kontext, Präfix-Cache aus.
  - tok/s schließt die TTFT ein.
- **M-bench:** vllm-bench/bench.py (August); ninfer-Sampling temp 0,6, Thinking an. In QWH: fester Prompt, 200 Tok, ignore_eos.
- **M-deep:** HO/2026-09-14/flashnext_deep_driver.py; greedy, Thinking an, 13k-Vorkontext.
- **b+g (Boot):** Zeit von der ersten Anfrage bis „bereit + drei Greedy-Antworten fertig“. Enthält etwa 5–15 s reine Antwortzeit.

## Überblick: neuester Stand (Produktion fork-union 368e74fd, 02.10.)

| Modell / Topologie | Prefill kalt (s @ Tok) | Schritt lang / kurz (ms) | Decode kurz (tok/s) | Annahme (Tok/Runde) | Boot b+g (min:s) | Kontext / KV-Pool (Tok) | Quelle |
|---|---|---|---|---|---|---|---|
| DSv4 PP5 (sauber) | 15,3 @ 35.891 und 35.694 | 85–86 @ 35,9k / Prosa 85–86, Code 88–90 | M-kurz temp 1,0: Prosa 31,4–35,3, Code 50,2–51,3 | lang 2,88–3,47; Prosa 2,70–3,00; Code 4,42–4,61 | 4:02 | 307.200 / 399.133 | clean:33-58 |
| Flash-Next PP4 (sauber) | 16,9–19,6 @ 29,2k (hängt vom Boot ab) | 70–82 @ 29k / 66–69 greedy | Prosa 36,5–36,8, Code 63,6–64,7, Bearbeitung 73,3–76,3 | 2,52 / 4,39 / 5,00 | 3:59–4:04 | 262.144 / 476.878 | clean:62-154 |
| Flash-Next TP2×PP2 (Nachmittag, laut STAND:28 sauber) | 18,5–19,8 @ 29,2k | 59–61 / 49–53 greedy | Prosa 45,2–48,8, Code 79,6–84,1, Bearbeitung 94,0–94,6 | 2,41 / 4,21 / 5,00 | 4:18 | 262.144 / 750.178 | BS/ab_next_fn2_2026-10-02.log:59-73 |
| 27B TP2 RTX-Paar (Nachmittag, Nebenlast nicht ausgeschlossen) | 22,1–22,4 @ 14,6k | 48 @ 14,6k / 37–39 greedy | Prosa 66,2–66,3, Code 102,0–102,5, Bearbeitung 103,1–103,5 | 2,47 / 3,82 / 3,99 | 2:43 | 262.144 / 979.027 | BS/ab_next_fn_2026-10-02.log:72-86 |

Produktionszeilen in CFG:
- DSv4: CFG:35-60 – Partition 10,8,8,8,9, Häppchen 512, 3.000 Blöcke.
- 27B: CFG:88-103.
- Flash-Next PP4: CFG:116-137 – PLE: Host 0 GiB + Platte, `RELEASE_PAGES=1`.
- Flash-Next TP2×PP2: CFG:139-160.

## 1. DeepSeek-V4-Flash 284B (PP5, DSpark k=5)

Seit 22.09. läuft der DeepSeek-Original-Checkpoint MXFP4. Er ist bitgleich zur vorherigen NVIDIA-NVFP4-Fassung.

### 1a Prefill, kalt

| Datum | Prompt (Tok) | TTFT kalt (s bzw. min:s) | Durchsatz (tok/s) | Stand / Bedingungen | Quelle |
|---|---|---|---|---|---|
| 10.09. | 13k Vorkontext | – | ~120 | erster PP5-Eintrag, Partition 11,8,8,8,8 | STAND:1873-1876 |
| 11.09. (Basis) | 64.349 | 9:01 min | ~119 | Fenster 65.536, 600 Blöcke | STAND:1877-1881 |
| 19.09. Betrieb | AIfred-Anfragen | 1:25–1:32 min je Antwort | ~200 | Präfix-Trefferquote 0 % | MEM/dspark:17-19 |
| 19.09. früh (Basis M-lang) | 21.857 | 1:41 min | ~217 | Häppchen 64 | MEM/dspark:59 |
| 19.09. | 21.857 | 1:20,5 min, nach NaN-Fix 1:22,5–1:25 min | 263 (bei 1:23 min) | bmm-Prefill; in STAND als „18.09.“ geführt | MEM/dspark:59, 94, 236; STAND:347 |
| 19.09. | 21.857 | 46–47 s | ~470 | Häppchen 128 | MEM/dspark:347 |
| 19.09. | 21.857 / 61.719 | 19,2–19,4 s / 55 s (vorher 1:48 min) | ~1.130 / 1.122 | gebündelter MoE-Kernel auch im Prefill | MEM/dspark:402, 575 |
| 20.09. früh | 21.857 / 61.719 | 16,7–18,3 s / 49 s | 1.190–1.310 / 1.260 | Häppchen 256, Fenster 65k | STAND:347-348; MEM/dspark:506 |
| 20./21.09. | „18k“ (Original-Skript) | 14,4–14,6 s | – | Häppchen 512, Fenster 262k bzw. 307k | STAND:2032-2035, 2047, 2193-2194 |
| 22.09. | „18k“ (Original-Skript) | 14,5 s | – | MXFP4 statt NVFP4 | STAND:2324-2328 |
| 22.09. | „18k“ (Original-Skript) | 12,9–13,1 → 12,1–12,3 → 11,3–11,5 → 11,1–11,3 s | – | moe_qpn-Zeilenblock → Union → Partition 10,8,8,8,9 → Vorladen | STAND:2417-2425, 2470-2471, 2490-2491 |
| 23.09. | 17.785–18.064 | 8,3–8,7 s | ~2.100 | Skript korrigiert (905 Sätze) | STAND:2680-2682 |
| 26.09. | 17.982 / 18.103 | 8,7 s | ~2.070 | Produktion | BS/bench_dsv4_2026-09-26b.log:29-30 |
| 27.09. | 61.590 / 61.811 | 30,6–30,7 s | ~2.010 | | BS/ab_cublas62k.log:10-11, 21-22 |
| 28.09. | 17.959 / 18.068 | 8,6 s | ~2.090 | Abnahme | Q/prod_accept7.log:10-11 |
| 30.09. | 35.626 | 16,7 s (Produktion als erste Anfrage nach Start: 18,7 s) | ~2.130 | Merge a45523ef | Q/merge30_ab.log:8, 20 |
| 30.09. | 35.745 / 35.676 | 16,7–16,8 → 15,8 s | ~2.260 | 1Cats nativer QPN8 statt Skinny-QPN8-blk | Q/dsv4_prefill_ab.log:8-10, 19-21; STAND:107-110 |
| 01.10. | 35.819 / 35.701 | 15,8/16,0 → 15,2/15,3 s | ~2.350 | 1Cat-SM70-Weg (S3) + #716 | Q/ab_sm70route.log:14-16, 44-46; STAND:98-99 |
| 02.10. sauber | 35.891 / 35.694 | 15,3 s (fork-next 15,3–15,4 s) | ~2.340 | Produktion ohne Nebenlast | clean:13-16, 43-46 |

Vom ersten Wert (119 tok/s) bis heute (2.340 tok/s) ist der Prefill etwa 20-mal schneller geworden.

### 1b Decode

| Datum | Kontext (Tok) | Schritt (ms) | Decode (tok/s) | Stand / Bedingungen | Quelle |
|---|---|---|---|---|---|
| 25.08. | kurz | – | 0,07–0,36 | eager, Emulation | J/DSH:571 |
| 26.08. | kurz | – | 1,3–4,1 | Skinny-MoE, ein Aufruf je Experte | J/DSH:721, 785 |
| 01.09. | kurz | – | K=0: 4,13; DSpark: 3,6–4,5 | | J/TUR:285, 486-487 |
| 02.09. | kurz | ~330 → 286–293 | 7,97 → 8,76 → 9,36 | Embedding-Fix, CUDA-Graphen, fp32-aux | J/TUR:523-524, 548-551, 616, 628-631, 655 |
| 02.09. | kurz | – | Essay 13,1 / Code 20,4 | moe_simt | J/TUR:687 |
| 03.09. | kurz | 144/146,5 → 112,8/114,5 | 21,3/26,7 → 25,2/28,1 | mHC fp16, danach moe_qpn; temp 0 | J/TUR:813-815, 1052-1056, 1136-1142 |
| 04.09. | kurz | – | 27,4 / 28,0 | Rebase auf 1Cat 1.5.0; temp 0 | J/TUR:1639 |
| 10.09. | 13k | – | 15,1 / 19,1 / 15,4 | | STAND:1876 |
| 11.09. | 64k | – | 12,3 | | STAND:1880 |
| 19.09. Betrieb | AIfred | – | 12,7–13,4 | temp 1,0 (die September-Werte 21–28 tok/s waren temp 0) | MEM/dspark:17-18 |
| 19.09. früh (Basis M-lang) | ~300 / 2,5k / 9k / 18k | 130 / 181 / 193 / 210 | bei 18k: Prosa 14–15, Code 22–24 | Fenster 65k | MEM/dspark:23-26 |
| 19.09. | kurz / 18k | 106 / 118 | | qk_dsplit | MEM/dspark:44 |
| 19.09. | kurz / 18k | 79 / 92 | bei 18k: Prosa 32–33, Code 51–56 | Sparse-MLA als Gather + BMM | MEM/dspark:289-290 |
| 20.09. früh | kurz / 18k | 81 / 81 | bei 18k: Prosa 35–40, Code 50–62 | Indexer über cuBLAS, Fenster 65.536 | STAND:350-352, 378-384 |
| 20.09. | 18k | 79 (Fenster 65.536) vs. 101 (Fenster 524.288) | 35–40 vs. 30 | Zielkonflikt Fenstergröße gegen Tempo | STAND:2012-2017 |
| 20./21.09. | ~22k | 88–89 / 91 / 93 | 32–38 / 32–33 / 28–32 | Fenster 262k / 307k (gewählt) / 350k | STAND:2047, 2183-2187 |
| 22.09. | „18k“ | 90 / 93 | Prosa 32,0/34,9, Code 53,0/52,6 | MXFP4 | STAND:2326-2328 |
| 26.09. | kurz / 18k | 90–94 / 91–98 | Prosa 32,0–33,8, Code 45,6–52,8 | | BS/bench_dsv4_2026-09-26b.log:25-30 |
| 27.09. | kurz / 18k / 62k | cuBLAS an: 90 / 90–91 / 90–91; aus: 81–82 / 91 / 116 | bei 62k: an 33,7–36,0, aus 22,5–26,3 | A/B Indexer-cuBLAS | BS/ab_cublas62k.log:4-11, 15-22 |
| 28.09. | kurz / 18k | 90–94 / 90 | Prosa 31,9–32,6, Code 47,6–53,9 | | Q/prod_accept7.log:6-11 |
| 30.09. | 35,6k | 90–91 (erste Anfrage nach Start: 115) | 23,4–40,0 | | Q/merge30_ab.log:8-9, 20-21 |
| 01.10. | 35,8k | 91 → 84–86 | | S3 + #716 | Q/ab_sm70route.log:14-16, 44-46; STAND:98-99 |
| 02.10. sauber | 35,7–35,9k / kurz | 85–86 / Prosa 85–86, Code 88–90 | 33,6–40,7 / Prosa 31,4–35,3, Code 50,2–51,3 | fork-next gleich (erste Anfrage nach Start: 113) | clean:13-16, 25-28, 43-46, 55-58 |

Zwei llama.cpp-Referenzen:
- 25.08., M-bench: math 40,4 ± 1,1 und code 42,8 ± 0,4 tok/s (RES:393-402).
- 03.09., gleiche Prompts, temp 0: Essay 21,2 und Code 37,8 tok/s, Schritt ~110 ms (J/TUR:698-701, 1136-1139).

### 1c Präfix-Cache (TTFT der Folgeanfrage)

| Datum | Fall | TTFT (s bzw. min:s) | Quelle |
|---|---|---|---|
| 19.09. | identische zweite Anfrage / 18k-Folgefrage | 20,8 → 1,8 s / 3,2 s statt 1:39 min (Backport vllm#44082) | MEM/dspark:22 |
| 19.09. | 18k-Folgefrage | 2,6 → 1,4–1,6 s | MEM/dspark:256 |
| 20.09. | gecachter Präfix | 1,3 → 0,8 s | STAND:349 |
| 20.09. | 22k nach einer 125k-Anfrage | 14,6 s (komplett verdrängt) | STAND:2057-2061 |
| 21.09. | 22,9k nach einer 30k- bzw. 125k-Anfrage | 14,4 → 0,8 / 0,7 s | MEM/pcache:10-11, 41; STAND:2188 |
| 26.09. | A nach einer Fremdanfrage: main vs. #667 | 10,6 s vs. 0,7 s | UC/pr-667-body-gesendet-2026-09-27.md:68-71 |
| 02.10. | 35,7–35,9k wiederholt | 0,7–1,4 s | clean:44, 46 |

### 1d Boot und Kontext

| Datum | Boot (min:s) | Messart / Stand | Quelle |
|---|---|---|---|
| 12.09. | 11:50 | ds_accept.sh, tilelang 0.1.14 | STAND:1566-1568 |
| 12./13.09. (Basis) | 8:07 / 8:39 | exakter Befehl / warm über llama-swap inkl. einer Antwort; NVFP4 | HO/2026-09-12/abnahme_prod_rerun.out:14, 34 |
| 14.09. | 9:30 | nach Merge 80c88e8d | HO/2026-09-14/abnahme_merge.out:2 |
| 21.09. | 10:25 → 6:03 | Drafter liest den Checkpoint nicht mehr doppelt; Drafter-Phase 4:15 min → 17 s | MEM/drafter:13; UC/pr-drafter-skip-checkpoint-weights.md:84-85 |
| 22.09. | Gewichte lesen 3:44 statt 4:24–4:46 | MXFP4 | STAND:2329 |
| 28.09. | 9:16 → 5:48 (b+g); mit 12 GiB 8:48 | MemoryHigh 16 GiB für llama-swap | Q/pressure-dontneed.run.log:2, pressure-memhigh.run.log:2, pressure-memhigh12.run.log:2; MEM/memhigh:16-17 |
| 29.09. | 5:30 (mmap) → 5:07 → 4:39 → 4:22 | Direct-IO v1, v2, Produktion | MEM/dio:41; Q/pressure-directio.run.log:2; Q/directio_v2.log:24; Q/prod_accept8.log:16 |
| 30.09. / 01.10. | 4:04–4:25 | b+g | Q/merge30_ab.log:2, 14; Q/accept_union.log:2; Q/prod_union_accept.log:2 |
| 02.10. | 4:02 (Produktion) / 4:20 (fork-next) | b+g | clean:33, 2 |

Kontext:
- **11.09. (Basis):** 65.536 Tok, KV-Pool 93.622 (STAND:1877-1879).
- **20.09.:** 524.288 Tok erprobt und verworfen (STAND:1989-1996, 2012-2017).
  - Pool 721.221 Tok, Nadel bei 497k 4/4, Prefill ~13 min.
  - Preis: Decode-Schritt +27 %.
- **20.09.:** 262.144 Tok, Pool 294.958, Nadel 125k 4/4 (STAND:2040-2049).
- **21.09.:** 307.200 Tok gewählt, Pool 399.133, Nadel 124.471 4/4 (STAND:2180-2195).
- **Heute:** unverändert 307.200 / 399.133 (CFG:36; clean:36).

### 1e Annahme

Zwei Maße kommen vor und sind nicht direkt vergleichbar: „%“ = Anteil angenommener Entwurfstoken; „Tok/Runde“ = 1 + angenommene Token / Drafts.

| Datum | Annahme (% bzw. Tok/Runde) | Bedingungen | Quelle |
|---|---|---|---|
| 01.09. | ~5 % | Essay | J/TUR:486 |
| 02.09. | 36 % | Embedding-Fix | J/TUR:523 |
| 03.09. | 32 % / 64 % (llama.cpp 27,9 % / 68,8 %) | Essay / Code, temp 0 | J/TUR:698-701 |
| 03.09. | 51 % | mHC fp16 | J/TUR:813-814 |
| 19.09. | 2,20 Tok/Runde | AIfred-Betrieb, temp 1,0 | MEM/dspark:18 |
| 19.09. (Basis M-lang) | Prosa ~3,0, Code ~4,7 Tok/Runde | unabhängig vom Kontext | MEM/dspark:26 |
| 26.09. | Prosa 2,88–3,05, Code 4,19–4,97, 18k 2,77–3,07 Tok/Runde | | BS/bench_dsv4_2026-09-26b.log:25-30 |
| 02.10. | lang 2,88–3,47, Prosa 2,70–3,00, Code 4,42–4,61 Tok/Runde | | clean:43-46, 55-58 |

Coding-K7-Eintrag (k=7, Fenster 65.536):
- 01.10.: Prefill 35,8k 21,0/21,2 → 20,3/20,4 s; Schritt 85–86 → 80–81 ms (Q/ab_sm70route.log:72-74, 102-104).
- Produktionsabnahme: 20,2 s / 80 ms (Q/prod_sm70route_accept.log:42).
- Sonst keine Historie: Peuqui hält den Eintrag aus den Messreihen heraus.

## 2. Qwen3.8-Flash-Next 180B-A4B (NVFP4, MTP k=4) — eingefroren seit 21.10., gelöscht am 04.11.2026

Historie. Gewichte, HF-Links und die acht llama-swap-Einträge sind seit 04.11. entfernt (Peuqui; Config-Sicherung `config.yaml.vor-flashnext-loeschen-2026-11-04`). Fork-Code und PRs bleiben.

Wechsel von Checkpoint und Topologie:
- Bis 14.09.: RadixArk-MTPQ-Transplantat, TP2×PP2.
- Ab 14./15.09.: nvidia-Checkpoint fc694b54 mit FP8-MTP-Kopf (MEM/ho14:17).
- Ab 23.09.: PP4.
- Ab 30.09.: zusätzlich wieder ein TP2×PP2-Eintrag.

### 2a Prefill, kalt

| Datum | Topologie | Prompt (Tok) | TTFT kalt (s bzw. min:s) | Durchsatz (tok/s) | Stand / Bedingungen | Quelle |
|---|---|---|---|---|---|---|
| 30.08. | TP2×PP2 | 13k | 33 → 7,7 s | 392–448 → 1.482–1.696 | QSA-Kacheln für Pre-Ampere; alter Stack, MTPQ | J/SLH:274-277 |
| 07.09. | TP2×PP2 | – | – | 413–466 | 1Cat 1.5.0, MTPQ | STAND:453 |
| 14.09. (Basis, heutiger Checkpoint) | TP2×PP2 | 13.049–13.092 / 51.999 | 18,4–19,2 s (erste Anfrage 26,6 s) / 1:15 min | 680–708 / 691 | nvidia, M-deep, echter Text | HO/2026-09-14/flashnext_deep.out:125-135 |
| 16.09. | TP2×PP2 | 13k / 39k Fülltext | 11,8 / 35,6 s | 1.092–1.100 | Fülltext ist zu schnell; echter Text 22k/74k: 653–664 tok/s | PLEK:349-351, 419-426 |
| 22.09. (Basis 29k) | TP2×PP2 | ~29k (als „18k“ beschriftet) | 26,6–27,2 → 19,3–19,4 s (Marlin 17,7–17,8 s) | ~1.080 → ~1.510 | SM70-Gate berücksichtigt `--moe-backend`: TurboMind → Skinny | STAND:2560-2571, 2683-2686 |
| 22./23.09. | TP4 | ~29k | 36,1 s | ~810 | verworfen | STAND:2578-2584 |
| 23.09. | TP2×PP2 → PP4 | 29.159–29.247 | 18,6–19,1 → 13,5–14,0 s | ~1.540 → ~2.160 | M-probe | STAND:2748-2757; FNOP:79-85 |
| 23.09. | PP4 | ~29,2k / 15–17k echter Text | 13,5 s / 7,7–12,5 s | | Produktionsabnahme (PLE in Karten + Host 3 GiB) | STAND:2870-2871, 2900-2909 |
| 24.09. | PP4 | 12 echte Texte, 8–17k | Summe 1:45 min (Host 0 + Platte) vs. 1:43 min (Host 3) | | Rückbau; seitdem Host 0 + Platte 28,8 GiB | STAND:2988-2997 |
| 26.09. | PP4 | 14,7k | 7,5–8,5 s (erste Anfrage 11,5 s) | ~1.730–1.960 | | BS/bench_fn_prod_2026-09-26.log:13; BS/bench_fn_prefill_repeat_2026-09-26.log:7-8 |
| 27.09. | TP2×PP2 | 14,7k | 10,5 s (Fork) vs. 19,2 s (1Cat-main-Pfad) | ~1.400 vs. ~770 | | BS/ab_rest2_2026-09-27.log:10, 35 |
| 30.09. | PP4 | 4.933 / 14.732 / 29.203 / 60.064 | 4,1 / 9,8 / 16,9* / 39,0 s | 1.200 / 1.500 / 1.730 / 1.540 | *erste lange Anfrage nach Start | Q/topo_bench_pp4.log:7, 9; Q/longctx_bench.log:3, 5 |
| 30.09. | TP2×PP2 Host 0 | gleiche Prompts | 7,8* / 9,7 / 18,9* / 43,2 s | 630 / 1.520 / 1.550 / 1.390 | *erste Anfrage nach Start | Q/topo_bench_host0.log:7, 9; Q/longctx_bench.log:23, 25 |
| 30.09. | PP4 / TP2×PP2 | 29.149 | 13,5 / 18,6–18,7 s | 2.160 / 1.560 | zweite frische Anfrage; die erste nach Start dauert 18,8–21,5 bzw. 19,9–23,0 s | Q/merge30_recheck.log:4-27 |
| 30.09. | PP4 (Partition 12,12,13,11) | 29.149 | Skinny 17,4 / TurboMind 18,6 / Marlin 13,9 s | | MoE-Backend-A/B, je ein Boot | Q/moe_backend_ab.log:12, 25, 38 |
| 02.10. | PP4 | ~29,2k | 13,5–18,4 s je nach Boot | | Häppchen 2048/4096/8192 ohne belastbaren Unterschied | STAND:984-994 |
| 02.10. sauber | PP4 | 29.167–29.243 | Produktion 16,9–19,6 s; fork-next 13,6–18,5 s | 1.490–1.730 / 1.580–2.150 | Major-Faults: Produktion 0,86–1,06 Mio., fork-next B 165k | clean:68-75, 90, 101-108, 123, 132-139, 154, 165-172, 187 |
| 02.10. | TP2×PP2 | 29.193 / 29.287 | 18,5 / 19,8 s | ~1.480–1.580 | | BS/ab_next_fn2_2026-10-02.log:64, 66 |

### 2b Decode

| Datum | Topologie | Kontext (Tok) | Schritt (ms) | Decode (tok/s) | Stand / Bedingungen | Quelle |
|---|---|---|---|---|---|---|
| 27.08. | TP2×PP2 | kurz | – | k=0: 31,4; k=4 mit BF16-MTP-Kopf: 14,4 | M-bench; llama.cpp ohne Spekulation: 33,2 | J/QWH:925-935, 1178-1183 |
| 28.08. (Basis) | TP2×PP2 | kurz | – | k=0: 32,2; MTPQ k=4: 49,2 schwer / 67,2 vorhersagbar; mit Capture [1,2,4,5,8]: 51,9 / 68,2 | MML 16.384 | J/QWH:2444-2452, 2512-2519; FNOP:64-68 |
| 30.08. | TP2×PP2 | 13k | – | 26–29 → 22,5–25,6 | Kachel-Umbau senkte die Annahme | J/SLH:274-277 |
| 07.09. | TP2×PP2 | kurz / lang repetitiv / ~9–10k echter Text | – | 56,3 / 75,6 / 20–21 | MTPQ, MML 262.144 | STAND:444-462 |
| 14.09. | TP2×PP2 | kurz / 13k / 52k | – | 64,7 / 62,6–78,2 / 60,4 | nvidia, M-deep | HO/2026-09-14/flashnext_deep.out:125-135 |
| 14./15.09. | TP2×PP2 | Betrieb | – | ~47–50 | Produktion nvidia | MEM/ho14:17 |
| 16.09. | TP2×PP2 | 4 Sondenfragen | – | 56,5–66,8 | | PLEK:341-343 |
| 22.09. | TP2×PP2 | ~29k | 53–56 → 52–55 (Marlin 56–59) | Code 70–73 → 77–78 | TurboMind → Skinny | STAND:2563-2569 |
| 22./23.09. | TP4 / TP2×PP2 | ohne MTP | – | 30,1 / 28,9–31,2 | Decode gleichauf | FNOP:83-92 |
| 23.09. | TP2×PP2 / PP4 | 29k | – | 32,5–40,4 / 40,5–41,0 (Store-Karte) bzw. 35,5–43,7 (SSD) | M-probe | STAND:2753-2757 |
| 23.09. | PP4 | 29k | – | Mittel 36,9 (32,0–43,3); Abnahme 40,0–43,4 | Produktion | STAND:2834-2839, 2870-2871 |
| 24.09. | PP4 / TP2×PP2 | 8–17k echter Text | – | Mittel 40,8 / 49,0 | PP4 ist Produktion mit Host 0 + Platte; TP2×PP2 nur Nachmessung für #646 | STAND:2996, 3045-3049 |
| 26.09. (Basis ms PP4) | PP4 | kurz / 14,7k | Prosa 65–69, Code 75–76 / 63–64 | Prosa 32,1–33,2, Code 51,3–52,0 / 32,9–39,5 | M-kurz / M-lang | BS/bench_fn_prod_2026-09-26.log:9-13; BS/bench_fn_prefill_repeat_2026-09-26.log:7-8 |
| 27.09. (Basis ms TP2) | TP2×PP2 | kurz / 14,7k | 55–56 / 58 | Prosa 40,6–41,7, Code 68,1–70,6 | 1Cat-main-Pfad: 57–68 / 60 | BS/ab_rest2_2026-09-27.log:6-10, 31-35 |
| 28.09. | PP4 | kurz / 14,7k | 66–68 / 69 | | | Q/prod_accept7.log:25-30 |
| 30.09. | PP4 | kurz / 4,9k / 14,7k / 29k / 60k | 64–68 / 69–70 / 69 / 77–78 / 75–81 | | | Q/topo_bench_pp4.log:3-10; Q/longctx_bench.log:3-6 |
| 30.09. | TP2×PP2 Host 0 | kurz / 4,9k / 14,7k / 29k / 60k | 55–63 / 57–58 / 59–60 / 60–61 / 62–63 | | | Q/topo_bench_host0.log:3-10; Q/longctx_bench.log:23-26 |
| 30.09. | PP4 (12,12,13,11) | 29k | Skinny 69–71, TurboMind 79–80, Marlin 80–81 | | | Q/moe_backend_ab.log:11-13, 24-26, 37-39 |
| 01.10. | PP4 | kurz / 29k | 64–69 / 69–71 | | union = Produktion | Q/ab_union.log:3-16 |
| 02.10. | PP4 | kurz | K=4 ~66, K=3 ~60, K=2 ~54 | K=4: Prosa 33,6, Code 57,0, Bearbeitung 83,5 | K-Sweep | STAND:1024-1031 |
| 02.10. sauber | PP4 Produktion | kurz greedy / 29k | 66–69 / 70–82 | Prosa 36,5–36,8, Code 63,6–64,7, Bearbeitung 73,3–76,3 / 26,5–38,8 | | clean:68-81, 132-145 |
| 02.10. sauber | PP4 fork-next | kurz greedy / 29k | 53–63 / 67–73 | 41,0–48,9 / 67,2–78,4 / 79,0–91,0 | Entwurfsvokabular 98.304 | clean:101-114, 165-178 |
| 02.10. | TP2×PP2 Produktion | kurz greedy / 29k | 49–53 / 59–61 | Prosa 45,2–48,8, Code 79,6–84,1, Bearbeitung 94,0–94,6 / 41,0–42,5 | | BS/ab_next_fn2_2026-10-02.log:64-73 |

### 2c Boot und Kontext

| Datum | Topologie | Boot (min:s) | Messart / Stand | Quelle |
|---|---|---|---|---|
| 28.08. (Basis) | TP2×PP2 | ~7 min | MTPQ | FNOP:59 |
| 07.09. | TP2×PP2 | ~9 min | Skript-Weg | STAND:439 |
| 10.09. | TP2×PP2 | 10:12 kalt / 5:16 warm | | STAND:247-250 |
| 12./13.09. | TP2×PP2 | 5:16 / 5:01 | exakter Befehl / warm inkl. Antwort | HO/2026-09-12/abnahme_prod_rerun.out:10, 30 |
| 13.09. | TP2×PP2 | 5:40 kalt, warm 5:12 / 5:43 | | STAND:268-271 |
| 23.09. | PP4 | 9:30 | Store-Transfer 9:05 min → 50,8 s durch MADV_SEQUENTIAL | STAND:2730-2743, 2870 |
| 29.09. | PP4 | 4:48 (mmap) → 3:57 | Direct-IO + Filter im PLE-Worker | MEM/dio:30-34, 43; Q/directio_ab3.log:3; Q/prod_fn_again.log:1 |
| 29./30.09. | TP2×PP2 | 9:31 → 6:24; neuer Eintrag Host 0: 5:21 beim ersten Start, danach 4:12 | Direct-IO, einmaliges Lesen je TP-Gruppe | UC/pr-direct-io-entwurf-2026-09-30.md:119-120; Q/prod_accept9.log:2; Q/tp2_readonce.log:2; MEM/dio:61-64 |
| 30.09. / 01.10. | PP4 / TP2 | 7:24–8:59 bzw. 8:25–9:09; union-Test 3:29 | nach Leeren der Caches bzw. Code-Wechsel wird kalt kompiliert | Q/merge30_ab.log:50, 62; Q/merge30_recheck.log:2-23; Q/accept_union.log:52, 70; Q/prod_union_accept.log:46, 61; Q/ab_union.log:2, 10; MEM/m30:55-58 |
| 02.10. | PP4 | Produktion 3:27–4:04; fork-next 3:56–4:08 | b+g | clean:63, 94, 127, 158; BS/ab_next_fn2_2026-10-02.log:2, 30 |
| 02.10. | TP2×PP2 | Produktion 4:18; fork-next 5:22 | b+g | BS/ab_next_fn2_2026-10-02.log:60, 88 |

Kontext und KV-Pool:
- **27.08.:** MTP-Läufe mit MML 4.096 (J/QWH:1633); k=0 mit 262.144 und 797.226 Slots (J/QWH:1848).
- **28.08.:** MML 16.384 (J/QWH:2446).
- **Ab 07.09.:** 262.144 mit MTP (STAND:434, 1868-1871).
- **14.09.:** Pool 319.131 beim ersten Boot, warm 645.599 (HO/2026-09-14/flashnext_deep.out:138; MEM/ho14:17).
- **22.09.:** Pool 592.612 (TurboMind) / 550.781 (Skinny) / 446.202 (Marlin); Nadeln 30k und 124k 4/4 (STAND:2563-2569).
- **23.09., PP4:** Pool 564.725; Nadeln 24.488 und 101.605 4/4 (STAND:422-424, 2762).
- **24.09.:** 437.836 (STAND:3003).
- **30.09.:** Nadeln in beiden Topologien 4/4 (Q/longctx_bench.log:7-20, 27-40).
- **01.10.:** PP4 472.695 / TP2 659.543 (Q/prod_union_accept.log:48, 63).
- **02.10.:** PP4 476.878, fork-next 425.286; TP2 750.178 / 762.727 (clean:66, 99; BS/ab_next_fn2_2026-10-02.log:63, 93).

### 2d Annahme

| Datum | Annahme (% bzw. Tok/Runde) | Bedingungen | Quelle |
|---|---|---|---|
| 27.08. | 23 % / 1,92 | BF16-MTP-Kopf | J/QWH:932-935 |
| 28.08. (Basis) | 73,1 % / 3,92; mit Capture [1,2,4,5,8] 69,8 % / 3,79 | MTPQ | J/QWH:2455-2457, 2519 |
| 30.08. | lange Prompts 19,0 → 13,3 % | Kachel-Numerik | J/SLH:276-277 |
| 07.09. | 3,71 von 5 Tok/Runde | MTPQ | STAND:454-455 |
| 14.09. | 3,18–3,97 (nvidia) / 3,15–3,93 (MTPQ) Tok/Runde | M-deep, greedy | HO/2026-09-14/flashnext_deep.out:79-89, 125-135 |
| 26.09.–01.10. | Prosa 2,00–2,22, Code 3,21–4,35, lang 1,87–2,68 Tok/Runde | temp 1,0, PP4 | BS/bench_fn_prod_2026-09-26.log:9-13; Q/topo_bench_pp4.log:3-10; Q/longctx_bench.log:3-6; Q/ab_union.log:3-16 |
| 02.10. | greedy, Produktion: 2,52 / 4,39 / 5,00; fork-next: 2,60 / 4,21 / 5,00; 29k bei temp 1,0: 2,12–2,83 Tok/Runde | | clean:68-81, 101-114 |

## 3. Qwen3.8-27B NVFP4 (TP2 auf dem RTX-Paar, MTP k=3)

### 3a Prefill, kalt

Vor dem 26.09. habe ich in den gelesenen Quellen keinen 27B-Prefill-Wert gefunden.

| Datum | Prompt (Tok) | TTFT kalt (s) | Durchsatz (tok/s) | Stand / Bedingungen | Quelle |
|---|---|---|---|---|---|
| 26.09. (Basis) | 14.692–14.728 | 27,4–27,8 | ~530 | Fork-Pfad, M-lang | BS/bench_27b_2026-09-26.log:10-11, 21-22 |
| 27.09. | 14.713 / 14.735 | Fork 27,5 vs. #604 22,7 | ~535 vs. ~650 | Produktion läuft ab 27.09. mittags auf dem #604-Pfad | BS/ab_paths_2026-09-27.log:102; BS/ab_rest2_2026-09-27.log:56; MEM/m26:189-190, 230-235 |
| 28.09. | 14.666 / 14.710 | 22,3 / 22,8 | ~650 | | Q/prod_accept7_q27.log:10-11 |
| 30.09. | 29.203 | 47,1 | ~620 | | Q/merge30_ab.log:32, 44 |
| 01.10. | 14.585–14.602 | 22,5–22,6 | ~645 | | Q/ab_union.log:19, 27; Q/prod_union_accept.log:79 |
| 02.10. Nachmittag | 14.555 / 14.594 | Produktion 22,1–22,4; fork-next 19,8–20,2 | ~655 / ~730 | Nebenlast nicht ausgeschlossen | BS/ab_next_fn_2026-10-02.log:77, 79, 103, 105 |

### 3b Decode

| Datum | Kontext (Tok) | Schritt (ms) | Decode (tok/s) | Stand / Bedingungen | Quelle |
|---|---|---|---|---|---|
| 24.08. | kurz | – | 2× V100, k=7: math 88,1 / code 58,6 / prose 86,3; k=3: 80,5 / 60,2 / 81,1 | Original-v100-skinny-Fork, M-bench | RES:25-36 |
| 24.08. | kurz | – | 1× RTX: vLLM-AWQ k=3 52,2 / 36,3 / 46,0; llama.cpp Q8 n=3 31,5 / 26,3 / 34,8 | Referenzen | RES:27-30 |
| 25.08. | kurz | – | NVFP4 2× V100: K=0 40,5, k=7 88,2; 2× RTX: K=0 43,2, k=7 79,1 | Korrektheit auf Turing nicht belegt (RES:54) | RES:193-199, 230-233 |
| 08.09. | kurz / 13k | – | RTX, k=3: Fork-sm75 74,33, Upstream mit Fixes 69,64; k=0: 43,5 / 25,0 | M-speed | MEM/turfix:29-40 |
| 09.09. (Basis) | kurz | – | RTX MTP k=3: 73,35; V100: 66,13 | M-speed, gemeinsamer GDN-Pfad | STAND:524-535, 557-560 |
| 14.09. | kurz | – | RTX: 73,34; PP2: 61,05 | | STAND:119-121 |
| 26.09. (Basis ms) | kurz / 14,7k | 39–46 / 48 | Prosa 48,6–55,8, Code 91,3–99,8 / 45,7–47,6 | temp 1,0, Fork-Pfad | BS/bench_27b_2026-09-26.log:6-11 |
| 27./28.09. | kurz / 14,7k | 38–46 / 48 | Code 84,0–96,9 | #604 | BS/ab_rest2_2026-09-27.log:52-56; Q/prod_accept7_q27.log:6-11 |
| 30.09. | 29k | 56–57 (erste Anfrage nach Start: 83–84) | 39,4–39,6 | | Q/merge30_ab.log:32-33 |
| 01.10. | kurz / 14,6k | 39 / 48 (erste Anfrage nach Start: 81–85) | | | Q/ab_union.log:19-32 |
| 02.10. Nachmittag | kurz greedy / 14,6k | 37–39 / 48 (erste Anfrage nach Start: 73–74) | Prosa 66,2–66,3, Code 102,0–102,5, Bearbeitung 103,1–103,5 | M-greedy / M-lang | BS/ab_next_fn_2026-10-02.log:77-86 |

### 3c Boot, Kontext, Annahme

| Datum | Boot (min:s) | Messart / Stand | Quelle |
|---|---|---|---|
| 07.09. (Basis) | 6:30 (RTX-Paar) / ~2:00 (V100-Paar) | probe.sh | STAND:512-516 |
| 10.09. | 8:31 kalt / 2:01 warm | | STAND:247-249 |
| 12./13.09. | 2:25 / 2:02 | | HO/2026-09-12/abnahme_prod_rerun.out:2, 22 |
| 13.09. | 7:56 kalt, 1:25 / 1:20 warm | Backport torch #173556 | STAND:272-276 |
| 29.09. | 3:27–3:29 (mmap) → 2:35–2:47 | Direct-IO | Q/directio_ab3.log:21, 30; Q/prod_accept8.log:9; MEM/dio:42 |
| 30.09. | 2:25 (Gewichte 34 statt 50 s) | einmaliges Lesen je TP-Gruppe | Q/prod_accept9.log:11-13; MEM/dio:61-62 |
| 30.09. / 01.10. | 7:45–8:28; union-Test 2:35 | Kaltkompilierung | Q/merge30_ab.log:26; Q/accept_union.log:88; Q/prod_union_accept.log:76; Q/ab_union.log:18, 26 |
| 02.10. | 2:43; fork-next 8:16 (eigener Cache, kalt) | b+g | BS/ab_next_fn_2026-10-02.log:72, 97 |

Kontext:
- **07.09.:** 32.768 Tok im Bench; KV 661.796 (STAND:518-519).
- **Ab 10.09.:** Eintrag mit 256K und Präfix-Cache (STAND:249).
- **Heute:** 262.144 Tok; KV 955.335 (01.10.) bzw. 979.027 (02.10.) (CFG:89; Q/prod_union_accept.log:78; BS/ab_next_fn_2026-10-02.log:75).
- **Längster gemessener Prompt:** 29.203 Tok. Einen Nadeltest habe ich nicht gefunden.

Annahme:
- **24./25.08.:** 39,5 % (V100, k=7) bzw. 36,6 % (RTX, k=7) (RES:195, 232).
- **09.09. (Basis):** 2,963 Tok/Runde (STAND:526-528).
- **26.09., temp 1,0:** Prosa 2,15–2,22, Code 3,52–3,89, 14,7k 2,22–2,26 (BS/bench_27b_2026-09-26.log:6-11).
- **02.10., greedy:** 2,47 / 3,82 / 3,99; bei 14,6k und temp 1,0: 1,95–2,16 (BS/ab_next_fn_2026-10-02.log:77-86).

## 4. DFlash2 (nur 27B, nie in Produktion)

Alle Werte unter M-speed. In allen Läufen derselbe Text-SHA (0106659946c064b1).

| Datum | Karten | Verfahren | Decode (tok/s) | Annahme (Tok/Runde) | Quelle |
|---|---|---|---|---|---|
| 09.09. | 2× RTX | MTP k=3 / DFlash2 vor Gate-Patch / nach Gate-Patch / mit Block-Pack | 73,36 / 21,35 / 69,13 / 72,72 | 2,963 / 1,015 / 3,353 / 3,353 | STAND:560-563 |
| 09.09. | 2× V100 | MTP k=3 / DFlash2 / mit Block-Pack | 66,13 / 74,09 / 74,02 | 2,963 / 3,381 / 3,381 | STAND:557-559 |
| 10.09. | 2× RTX / 2× V100 | mit quantisiertem Entwurfskopf | 77,13 / 76,33 | 3,325 | STAND:496-498, 564-565 |
| 10.09. | 2× RTX | Eintrag `Qwen3.8-27B-NVFP4-DFlash2-vllm` (256K) | Boot 7:10 kalt / 2:20 warm | – | STAND:251 |
| 12.09. | 2× RTX | tilelang 0.1.14 | 77,14 | 3,325 | STAND:1570-1571 |
| 12./13.09. | RTX / V100 | Produktionskopf (Kopf incoai: 72,68–73,15 / 74,08–75,09) | 76,88–76,92 / 76,42 | 3,325 | STAND:198-203 |
| 14.09. | RTX / V100 | nach Merge | 76,72 / 76,48 | – | STAND:119-121 |

Danach gibt es keine Messung mehr. Der Eintrag steht nicht mehr in CFG, und DFlash2 wurde nie unter Produktionsbedingungen gemessen (STAND:506-510, 1038-1039).

## 5. Meilensteine mit gemessener Wirkung

### DSv4

| Datum | Änderung | Wirkung | Quelle |
|---|---|---|---|
| 02.09. | Embedding-Fix im Drafter | Annahme 5 → 36 %; 3,6 → 7,97 tok/s | J/TUR:523-524 |
| 02./03.09. | moe_simt → mHC fp16 → moe_qpn | Schritt ~290 → 113 ms; Essay 9,4 → 25,2 tok/s | J/TUR:655-687, 813, 1136-1142 |
| 19.09. | Präfix-Cache-Backport vllm#44082 | Folgefrage 1:39 min → 3,2 s | MEM/dspark:22 |
| 19.09. | qk_dsplit + Sparse-MLA als Gather/BMM | Schritt bei 18k: 210 → 92 ms | MEM/dspark:44, 289-290 |
| 19./20.09. | bmm-Prefill, Häppchen 128 → 256, gebündelter MoE | 21,9k: 1:41 min → 18,3 s; 62k: 1:48 min → 49 s | MEM/dspark:59, 347, 402, 506 |
| 20.09. | Indexer über cuBLAS | 18k: 91 → 81 ms. Im A/B vom 27.09.: 62k 116 → 90 ms, kurzer Kontext +8–9 ms | STAND:378-384; BS/ab_cublas62k.log |
| 20./21.09. | Häppchen 512 + Fenster 307k | Prefill 16,3 → 14,4–14,6 s; Preis: Schritt 81 → 91 ms durch das größere Fenster | STAND:2032-2050, 2183-2187 |
| 21.09. | Drafter-Skip | Boot 10:25 → 6:03 min | MEM/drafter:13 |
| 22.09. | moe_qpn-Umbau, Partition, Vorladen | „18k“: 14,5 → 11,1–11,3 s (−23 %) | STAND:2417-2491 |
| 26.09. | #667 | Präfix nach Fremdanfrage: 10,6 → 0,7 s | UC/pr-667-body-gesendet-2026-09-27.md:68-71 |
| 28./29.09. | MemoryHigh 16 GiB, dann Direct-IO | Boot 9:16 → 5:48 → 4:22 min | Q/pressure-*.run.log:2; MEM/dio:41 |
| 30.09. | Kontrolle: ohne Skinny-MoE (ohne MTP) | 35,8k-Prefill 31,9 s statt 18,9 s; Decode 6,8 statt 15,5 tok/s | UC/pr-skinny-s1-moe-entwurf-2026-09-30.md:42-43 |
| 30.09. | nativer QPN8 | 16,8 → 15,8 s | STAND:107-110 |
| 01.10. | S3 + #716 | 15,8 → 15,2 s; Schritt 91 → 84–86 ms | STAND:98-99 |

### Flash-Next

| Datum | Änderung | Wirkung | Quelle |
|---|---|---|---|
| 28.08. | NVFP4-MTP-Block (MTPQ) | k=4: 14,0 → 49,2 tok/s; Annahme 51 → 73,1 % | J/QWH:2449-2457 |
| 30.08. | QSA-Kacheln | 13k-Prefill 33 → 7,7 s | J/SLH:274-277 |
| 22.09. | SM70-MoE-Gate → Skinny-MoE | 29k: 27 → 19,4 s; Code 70–73 → 77–78 tok/s | STAND:2560-2571 |
| 23.09. | PP4 statt TP2×PP2 | 29k: 18,6–19,1 → 13,5–14,0 s; danach misst sich der Decode-Schritt aber langsamer (64–78 ms gegen 55–61 ms bei TP2) | STAND:2753-2757; Q/topo_bench*.log |
| 23.09. | MADV_SEQUENTIAL | Store-Transfer 9:05 min → 50,8 s | STAND:2742 |
| 24.09. | Rückbau auf Host 0 + Platte | Prefill-Summe 1:43 → 1:45 min, Decode gleich, mehr freier RAM | STAND:2993-2997 |
| 29.09. | Direct-IO | Boot PP4 4:48 → 3:57; TP2×PP2 9:31 → 6:24 | MEM/dio:43; UC/pr-direct-io-entwurf-2026-09-30.md:119-120 |

### 27B

| Datum | Änderung | Wirkung | Quelle |
|---|---|---|---|
| 09./10.09. | DFlash2-Fixes | RTX 21,35 → 77,13 tok/s | STAND:561-565 |
| 13.09. | torch-Backport | Warmstart 2:55 → 1:20–1:25 min | STAND:272-276 |
| 27.09. | #604 | Prefill 14,7k: 27,5 → 22,7 s (−17 %), Decode gleich | MEM/m26:189 |
| 29./30.09. | Direct-IO + einmaliges Lesen | Boot 3:27 → 2:25 min | MEM/dio:42, 62 |

## 6. Lücken und nicht vergleichbare Werte

1. **Die Messmethode hat mehrfach gewechselt.**
   - Bis 04.09.: DSv4 mit temp 0, die 21–28 tok/s (MEM/dspark:18).
   - August: M-bench mit temp 0,6 und Thinking an.
   - Ab 19.09.: temp 1,0 / top_k 40.
   - 02.10.: zusätzlich greedy.
   - M-speed rechnet die TTFT ins tok/s ein.
   - tok/s-Werte aus verschiedenen Methoden lassen sich nicht vergleichen. Die Schrittzeit in ms ist robuster.
2. **„18k“ ist kein fester Prompt.**
   - 19./20.09.: 21.857 Tok.
   - 22.09. bis 23.09. vormittags: Messfehler, in Wahrheit 35.812 Tok. Die A/B-Verhältnisse bleiben gültig (STAND:2670-2688).
   - Ab 23.09.: 17,8–18,1k Tok.
   - Ab 30.09.: 35,6–35,9k Tok.
   - Vor dem 23.09. wurde die Tokenzahl nicht je Lauf mitgeschrieben.
3. **Der Fülltext schmeichelt dem Prefill.** 16- und 22-Wort-Fülltexte fallen für MoE und PLE-Cache zu günstig aus: 1.100 tok/s gegen 653–664 tok/s bei echtem Text (PLEK:419-426; STAND:2896-2899). Alle Flash-Next-Werte bei 29k sind deshalb zu optimistisch.
4. **Die DSv4-Schrittzeit hängt vom Kontextfenster ab.**
   - 65k: 79–81 ms; 262k: 88–89 ms; 307k: 91 ms (STAND:2013-2016, 2183-2187).
   - Der Indexer über cuBLAS kostet bei kurzem Kontext etwa +9 ms.
   - Die 81 ms vom 20.09. früh gegenüber 85–90 ms heute sind also kein Rückschritt.
5. **Checkpoints haben gewechselt.**
   - DSv4: NVFP4 → MXFP4 am 22.09., bitgleich.
   - Flash-Next: MTPQ → nvidia am 14./15.09.
   - Die August-Werte von Flash-Next gelten für einen anderen Checkpoint und einen Stand vor moe_qpn; FNOP:94-101 nennt sie selbst „als Vergleich untauglich“.
6. **Flash-Next PP4 streut zwischen Boots um etwa ±20 %.**
   - Ursache ist der Seiten-Cache der PLE-Plattenstufe: 165k statt ~950k Major-Faults (STAND:35-41; MEM/pledisk:11-17).
   - Die erste lange Anfrage nach einem Start kostet beim Prefill etwa +8 s und beim Schritt +25–40 ms (MEM/m30:53-55). Bei DSv4 sind es 18,7 statt 16,7 s bzw. 113–115 statt 85–91 ms.
   - Prefill-A/B-Vergleiche aus nur einem Boot taugen deshalb nicht.
7. **Nebenlast am 02.10.** Die Nachmittagsläufe sind durch eigene Nebenlast um bis zu +50 % verfälscht (STAND:35-37). Die 27B-Werte vom 02.10. stammen aus diesem Fenster und wurden nicht sauber wiederholt.
8. **Boot-Zeiten folgen mehreren Faktoren.**
   - Zustand des Compile-Caches: Kaltstart ~+200 s, nach einem Code-Wechsel sind zwei Starts langsam (MEM/m30:55-58; MEM/dio:80-85).
   - Außerdem Seiten-Cache, MemoryHigh und die Messart (exakter Befehl, llama-swap oder b+g mit drei Antworten).
9. **KV-Pool.** Der Pool taugt nicht als A/B zwischen Boots (STAND:2960-2966) und ist bei einem einzigen Nutzer kein Kriterium.
10. **Annahme.** „%“ und „Tok/Runde“ sind verschiedene Maße. Beide hängen vom Prompt ab und fallen greedy höher aus als bei temp 1,0.
11. **Fehlende Daten.**
    - DSv4: Prefill zwischen 25.08. und 10.09.; Boot-Zeiten zwischen 14.09. und 21.09. nicht durchgehend.
    - Flash-Next: keine ms-Werte vor dem 22.09.; kein Prefill bei 29k vor dem 22.09.
    - Flash-Next: Der Sprung von 1.482–1.696 tok/s (30.08.) auf 413–466 tok/s (07.09.) ist in den Quellen nicht erklärt (Stack- und Promptwechsel).
    - 27B: kein Prefill vor dem 26.09.; kein Langkontext über 29k; kein Nadeltest.
    - DFlash2: keine Messung nach dem 14.09.
    - Turing-Korrektheit der RTX-Werte vom August ist nicht belegt.

## 7. Entwicklungsstände, nicht in Produktion

- **fork-next 46220f58:** Messung vom 02.10.
  - DSv4 gleich schnell wie die Produktion.
  - Flash-Next PP4: kurzer Schritt 53–63 statt 66–69 ms.
  - Die Produktionsumstellung wartete auf Peuquis Okay (STAND:16-30); umgestellt am 03.10., siehe Abschnitt 8.
- **Branch ple-disk-fast-path:** Messreihe 02.10., 22:39–23:48, Flash-Next PP4 bei 29k.

| Variante | Prefill 29k (s) | Schritt 29k (ms) | Major-Faults |
|---|---|---|---|
| v0 | 17,7–18,5 | 71–75 | 958k |
| v1 | 16,5–16,9 | 62–63 | 14,5k |
| Zeilen-Cache 0,5–4 GiB | 13,5–13,7 (erste Anfrage nach Start 24,7–26,0) | 63–64 | 6–21k |

  - Kurzer Schritt greedy: 52–57 ms.
  - Stand 02.10. nicht abgenommen (BS/ab_pledisk_2026-10-02.log:7-205; MEM/pledisk:11-34); Abnahme und Umstellung am 03.10., siehe Abschnitt 8.

## 8. Nachtrag 03.10.: Endstand, Prüflauf, Produktionsumstellung

### 8a Abschlussmessung Produktion gegen Endstand (03.10., 06:20–07:56)

Endstand = fork-next 46220f58 + PLE-Plattenstufe (c84aaaee, d0cb9bce, 138059c8) + Entwurfsliste
(98.304 Token) + Zeilen-Cache 0,5 GiB. Reihenfolge A/B/A/B; vor jedem Boot wird die PLE-Datei per
posix_fadvise aus dem Seiten-Cache genommen. Skripte BS/ab_final.sh und BS/ab_final_tp2.sh, Logs
BS/ab_final_2026-10-03.log und BS/ab_final_tp2_2026-10-03.log, Auswertung je Lauf: zweite Anfrage
jedes Paares für die kurzen Prompts, Prompts 2–4 für den Prefill (die erste lange Anfrage nach
einem Boot trägt Einmalkosten).

| Lauf | Prefill 29k, Prompts 2–4 (s) | Präfix-Folgeanfrage (s) | Schritt kurz greedy (ms) | Prosa / Code / Bearbeitung greedy (tok/s) | Decode 29k, Mittel (tok/s) | Platte gelesen (MiB) | memory.high-Treffer |
|---|---|---|---|---|---|---|---|
| PP4 Produktion A | 13,5 | 2,3 | 58–60 | 43,6 / 74,5 / 83,8 | 33,0 | 754 | 154 |
| PP4 Endstand A | 13,5–13,6 | 2,3–2,4 | 52–54 | 48,6 / 79,0 / 91,9 | 35,1 | 736 | 361 |
| PP4 Produktion B | 18,3 | 2,6 | 68 | 36,7 / 63,9 / 73,5 | 31,8 | 4.055 | 1.059 |
| PP4 Endstand B | 13,6–13,8 | 2,3–2,4 | 52–56 | 48,1 / 75,4 / 92,2 | 35,9 | 785 | 405 |
| TP2×PP2 Produktion (Wiederholung) | 18,5 | 1,9–2,0 | 49–51 | 48,8 / 83,5 / 98,9 | 38,8 | 179 | 114 |
| TP2×PP2 Endstand (Wiederholung) | 18,5–18,6 | 1,9–2,0 | 48–49 | 49,0 / 88,7 / 101,7 | 40,3 | 209 | 153 |

- Boot b+g 207–258 s; die beiden ersten Endstand-Boots 504 bzw. 526 s (neuer Compile-Hash, einmalig).
- Erste lange Anfrage nach dem Boot: Produktion 15,2 / 17,2 s, Endstand 16,4 s (Endstand A 24,5 s
  nach Neukompilierung).
- Greedy: PP4 4/4 identisch zur Referenz. TP2 Frage 3 kippt bei Zeichen 625 von 662 zwischen zwei
  Fassungen, in Produktion und Endstand gleichermaßen.
- Der erste TP2-Produktionslauf wurde um 06:45 von AIfreds Scheduler gestört (DSv4 eingewechselt,
  8 min Wartezeit) und ist deshalb oben durch die Wiederholung ersetzt; seine langen Prompts liefen
  vor der Störung (18,5 s, gleich).
- Kernaussage: Die Produktion schwankt mit dem Speicherdruck der llama-swap-cgroup (13,5–18,3 s
  Prefill, 58–68 ms Schritt), der Endstand nicht.

### 8b Determinismus und Prüflauf des Zeilen-Caches (03.10., 09:08–09:32)

Qualitätsfragen (acht Prompts, Q/<lauf>-ds.json) wortgleich zur eigenen Grundfassung:

| Variante | Läufe | wortgleich |
|---|---|---|
| Produktion PP4 (02./03.10.) | 5 | 5 von 5 |
| fork-next PP4 ohne Zeilen-Cache (02.10.) | 5 | 5 von 5 |
| PP4 mit Zeilen-Cache (c05, c1, c2, c4, Endstand A/B) | 6 | 4 von 6 |
| Produktion TP2×PP2 | 2 | 2 von 2 |
| Endstand TP2×PP2 | 2 | 5 von 8 Fragen verschieden |

Alle Antworten inhaltlich korrekt; die Abweichungen sind immer dieselben Alternativ-Formulierungen
an Fast-Gleichständen. Prüflauf BS/ab_verify.sh (Debug-Commit 34faff7a6 auf ple-disk-verify-debug,
nie gepusht): jede vom Cache-Pfad ausgelieferte Zeile wird mit frischem Direktlesen der Datei
verglichen.

| Lauf | geprüfte Zeilen | davon Cache-Treffer | Abweichungen |
|---|---|---|---|
| pp4-verifyA | 1.397.561 | 1.224.571 | 0 |
| pp4-verifyB | 1.397.493 | 1.223.580 | 0 |
| tp2-verify | 484.098 | 437.921 | 0 |

Die beiden PP4-Prüfläufe sind untereinander wortgleich, liegen aber bei drei Fragen auf den anderen
Fast-Gleichstands-Fassungen als Endstand A und fork-next — bei belegt identischen Daten. Die
wechselnden Formulierungen kommen also vom Timing bzw. vom Compile-Artefakt (vgl. FORTSCHRITT,
„Compile-Münze“), nicht vom Cache.

### 8c Produktionsumstellung (03.10., ab 09:50)

- fork-union 368e74fd → 138059c8 (reiner Fast-Forward, gepusht); alter Stand als Tag
  archive-fork-union-2026-10-03, neuer Stand als verified-2026-10-03-pledisk; fork-next ebenfalls
  auf 138059c8.
- CFG: alle 8 Flash-Next-Einträge mit draft_token_map und VLLM_PLE_DISK_ROW_CACHE_GIB=0.5; Backup
  ~/.cache/prod-switch-2026-09-29/config.yaml.vor-prod-pledisk-2026-10-03.
- Rauchtest (BS/smoke_prod_2026-10-03.log): PP4 7:40, TP2×PP2 8:43, 27B 7:49 (je einmal neu
  kompiliert), DSv4 4:22; Greedy 3/3 identisch (TP2: 2/3 + Kippfassung 018b693f), keine Fehler.

### 8d Gesamtbild vom Ausgangspunkt bis 03.10.

| Modell | Kennzahl | Ausgangspunkt | Stand 02./03.10. | Faktor |
|---|---|---|---|---|
| DSv4 PP5 | Prefill-Durchsatz (tok/s) | 119 (11.09., 64k in 9:01 min) | ~2.010 bei 61,6k (27.09.); 2.340 bei 35,9k (02.10.) | ~17–20× |
| DSv4 PP5 | Decode-Schritt (ms) | 210 bei 18k (19.09.) | 85–86 bei 35,9k (02.10.) | ~2,5× bei doppeltem Kontext |
| DSv4 PP5 | Folgefrage mit Präfix (s) | 99 (19.09.) | 0,7–1,4 (02.10.) | ~100× |
| DSv4 PP5 | Boot (min:s) | 8:07–8:39 (12./13.09.) | 4:02 (02.10.) | ~2× |
| Flash-Next | Prefill 29k (s) | 27 (22.09., TP2×PP2) | 13,5–13,8 (03.10., PP4) | 2× |
| Flash-Next | Schritt kurz greedy (ms) | 66–69 (02.10., PP4 vor der Umstellung) | 52–56 (03.10., PP4) | ~1,25× |
| Flash-Next | Schritt bei 29k, temp 1,0 (ms) | PP4 70–82, TP2×PP2 59–61 (02.10.) | PP4 61–69, TP2×PP2 56–57 (03.10.) | ~1,1× |
| Flash-Next | Boot warm (min:s) | 5:16 (10.09.) | 3:27–4:18 (03.10.) | ~1,4× |
| 27B TP2 | Prefill 14,7k (s) | 27,4–27,8 (26.09.) | 19,8–20,2 (02.10., fork-next, Nebenlast nicht ausgeschlossen) | ~1,4× |
| 27B TP2 | Schritt bei 14,6k, temp 1,0 (ms) | 48 (26.09.) | 48 (02.10.) | gleich |
| 27B TP2 | Boot (min:s) | 6:30 (07.09.) | 2:43 (02.10.) | ~2,4× |

## 9. Nachtrag 03.10.–17.10.

Zusammengestellt am 17.10. aus den STAND-Nachträgen „03.10.“ bis „17.10. nachmittags“ und den dort genannten Logs (nur gelesen, nichts neu gemessen). Quellenangabe „STAND 15.10. früh“ = STAND-Block „Nachtrag 15.10. früh“; Logs unter BS/.

**Messverfahren in diesem Abschnitt**
- **29k / 35,7k:** M-lang, gezählt werden die Prompts 2–4 mit 29.167–29.243 Qwen-Tok bzw. 35.663–35.729 DSv4-Tok. Prefill = TTFT der kalten Erstanfrage; Durchsatz = Prompttoken / s, gerundet und mit „~“ als gerechnet markiert.
- **Schritt bei 29k / 35,7k:** temp 1,0; Spanne aller Anfragen außer der ersten nach dem Boot. Die tok/s stammen aus denselben Logzeilen und hängen von der Annahme ab.
- **Kurz greedy (M-greedy):** Prosa 33 / Code 45 Qwen-Tok, 26 / 36 DSv4-Tok.
  - Der Bearbeitungstext wechselte: am 03.10. 1.460 Qwen-Tok bzw. 1.437 DSv4-Tok, ab 05.10. 1.867–1.911 Tok. Die Länge steht jeweils dabei.
- **M-sonde:** BS/longctx_decode_probe.py (seit 16.10.).
  - Greedy, 400 Ausgabetoken, echter Text (Quellen und Doku des Repos, kein Fülltext).
  - Qwen: 184.133–184.134 Tok („184k“) und 249.950 Tok („250k“); DSv4: 178.479–178.480 Tok („178k“) und 287.077–287.078 Tok („287k“).
  - Schritt = Decode-Zeit / Engine-Schritte.
- **A/B-Reihen:** Fork kalt/a/b gegen Produktion a/b. Der Kaltboot nach einem Compile-Hash-Wechsel zählt nicht; STAND schließt ihn in einigen Spannen ein, daher können die Spannen hier etwas enger sein.
- „x ms = y tok/s“ heißt: beide Werte aus derselben Messung.

Richtung in allen Tabellen dieses Abschnitts: Zeiten (s, ms, min:s) – weniger ist besser; tok/s – mehr ist besser.

### 9a Produktionsumstellungen

Wirkung jeweils gegen den Produktionsstand davor.

| Datum, Uhrzeit | Stand | Änderung | Gemessene Wirkung | Quelle |
|---|---|---|---|---|
| 03.10., ab 09:50 | fork-union 138059c8 | PLE-Plattenstufe mit Zeilen-Cache 0,5 GiB, Entwurfsvokabular 98.304 Tok (siehe 8c) | Ausgangspunkt dieses Abschnitts; Messung in 8a | STAND 03.10.; BS/ab_final_2026-10-03.log |
| 05.10., spätabends | fork-main 65a3bf176 = 1Cat main 2164365ab + PLE-Plattenstufe (PR C), #715, Entwurfsvokabular, FLA-Fix, sync-PP-Korrekturen, FP8-Tuning als KernelConfig-Feld (Standard aus) | Basis 1Cat main; alle 13 vLLM-Einträge auf `--kernel-config` umgeformt | DSv4: Schritt 35,7k 85–86 → 74–75 ms (29,6–39,1 → 32,7–43,6 tok/s), edit (1.867 Tok) 91 → 77 ms (62,0–62,4 → 73,6–74,1 tok/s). PP4-Prefill 29k 13,6–13,7 → 13,9–14,0 s (~2.130–2.150 → ~2.080–2.100 tok/s); TP2×PP2 18,5–18,6 → 18,7–18,8 s (~1.570–1.580 → ~1.550–1.560 tok/s); 27B gleich | STAND 05.10. abends, 05.10. spätabends; BS/ab_forkmain_nm_2026-10-05.log (Kopf: b0083716d, Fassung vor dem DSv4-Setter-Fix) |
| 06.10., mittags | fork-main ee5813de2 | Host-Allreduce für TP2 ohne P2P (mzen17, `sm70_host_reduce`), PLE-Policy-Fix; PP4-Aufteilung 12,12,12,12 → 11,11,14,12 | 27B prosa 37 → 33–34 ms (66,2–66,3 → 73,5–73,9 tok/s); TP2×PP2 edit (1.885 Tok) 48 → 46 ms (104,5–104,8 → 109,0–109,3 tok/s); PP4-Prefill 29k 13,8–14,0 → 13,1–13,2 s (~2.080–2.120 → ~2.210–2.230 tok/s); DSv4 gleich | STAND 06.10. mittags; BS/ab_acc_2026-10-06.log, BS/ab_accds_2026-10-06.log |
| 11.10., abends | fork-main-next 2991fbfdc = 1Cat main be3722bc0 (~570 Upstream-Commits) + 12 eigene Commits + drei Korrekturen an 1Cats Policy-Migration | Upstream-Nachzug | Tempo gleich bis auf DSv4 prosa 70 → 71 ms (42,9–43,0 → 42,5–42,7 tok/s, −0,7 %), von Peuqui akzeptiert | STAND 11.10. abends; BS/ab_fmnext_2026-10-11.log, BS/ab_fmnext_ds5_2026-10-11.log |
| 15.10., 03:40 | fork-main-1013 aa7087485 = 1Cat main 6f3557c97 + 16 eigene Commits + GDN-Fix | Upstream-Nachzug (im Kern #1203) | Tempo gleich; DSv4 prosa in beiden Armen 70–71 ms = 42,8–42,9 tok/s (laut STAND ist der −0,7-%-Rest vom 11.10. weg) | STAND 15.10. früh; BS/ab_fm1013_2026-10-14.log, BS/ab_fm1013b_2026-10-15.log |
| 15.10., mittags | ple-prefill-overlap-v2 baaa5a687 | PLE-Abruf im Prefill vorgezogen (`ple_prefill_early_request`); PP4-Aufteilung 11,10,15,12 | PP4-Prefill 29k 13,1–14,1 → 12,5–12,8 s (~2.070–2.230 → ~2.280–2.340 tok/s); Decode gleich | STAND 15.10. mittags; BS/prodcheck2_2026-10-15.log |
| 15.10., abends (Kontrolle 21:00) | baaa5a687, nur Config | 27B-Eintrag auf V2-Runner | 27B kurz ~+3 %: prosa 33–34 → 32–33 ms (73,2–73,8 → 74,8–76,3 tok/s) | STAND 15.10. abends; BS/q27v2_ab_2026-10-15.log |
| 16.10., ~02:10 (K=7-Eintrag ~03:10) | fork-main-v2b 62b127eab | DSpark auf V2-Runner + Context-Buckets für die V2-Decode-Graphen; DSv4-Einträge auf V2 | DSv4 K=5 +11–12 %: prosa 70 → 63 ms (42,9–43,0 → 48,2–48,3 tok/s); K=7 prosa 76 → 68 ms (42,1 → 47,1 tok/s) | STAND 16.10. nachts; BS/dsv4_v2dspark_ab_2026-10-16.log, BS/dsv4k7_v2_ab_2026-10-16.log |
| 16.10., ~11:40 | df0941355 | DSv4-Indexer über 131.072 Tok: Score-Kacheln im cuBLAS-Pfad, letzter Bucket bei der maximalen Modelllänge | DSv4 287k 241,4–242,4 → 93,1–93,5 ms (12,6–13,1 → 34,1–34,3 tok/s) | STAND 16.10. vormittags; BS/longctx_fix_2026-10-16.log |
| 17.10., ~04:25 | 9e81ffeb0 | #1219 (P2P-Prüfung, gruppenlokal umgebaut), Testreparatur, delta_h-Autotune mit `maxnreg=255` | Prefill 29k: 27B 41,2–41,3 → 38,5–38,6 s (~710 → ~760 tok/s), PP4 12,5–12,6 → 11,6–11,9 s (~2.320–2.340 → ~2.450–2.520 tok/s), TP2×PP2 18,6–18,7 → 17,6–17,7 s (~1.560–1.570 → ~1.650–1.660 tok/s); Decode gleich | STAND 17.10. früh, 16./17.10. nachts; BS/ab_maxnreg_2026-10-16.log, BS/prodcheck_2026-10-17.log |
| 17.10., 08:53 | 9a41a8e67 | GQA-gepackte FA2-Verify-Attention (df08fe7a9, 9a41a8e67) | 27B 250k 182,5 → 63,2 ms (14,2 → 41,5–41,6 tok/s); sehr kurzer Kontext −2 % | STAND 17.10. vormittags; BS/ab_gqapack_2026-10-17.log, BS/prodcheck_2026-10-17b.log |
| 17.10., 20:38 | turing-prefill ee261cc74 = 9a41a8e67 + GDN-TileLang-Prefill auf Turing (548ed0cf4) + cuBLAS-QSA-Indexer und exakte Top-k auf Turing | Turing-Prefill (Freigabe Peuqui nach A/B/A/B; Kontrolle BS/prodcheck_2026-10-17c.log und 17d.log bestanden) | Prefill 29k: 27B 38,5–38,6 → 35,3–35,4 s (~760 → ~825 tok/s), TP2×PP2 17,6–17,7 → 14,8 s (~1.650–1.660 → ~1.970–1.980 tok/s), PP4 11,6 → 10,2–10,6 s (~2.510–2.520 → ~2.750–2.870 tok/s). 250k: 27B 592,6 → 565,1–565,2 s (~422 → ~442 tok/s); TP2×PP2 253,3–275,7 → 157,0–162,4 s (~910–990 → ~1.540–1.590 tok/s). Decode gleich. Qualität: 27B wortgleich zur Produktion; TP2×PP2 Greedy 0/3 wortgleich (Formulierungsvarianten), 8/8 Fragen richtig; PP4 Kuanda in beiden Armen durchgefallen, der Zweig erfindet „Kenneth Kaunda, sambischer Fußballspieler“ | STAND 17.10. nachmittags; BS/ab_turingprefill_2026-10-17.log ; STAND 17.10. abends |
| 18.10., 08:52 | qsa-page4-turing 58415430e = ee261cc74 + native page4-QSA-Prefill (Flash-V100) auf V100 UND RTX mit mehreren KV-Köpfen je Rang + vorübergehende Diagnose bei `host_reduce_open`-Fehlern; `flash_attn_v100` für sm_70 + sm_75 | QSA-Prefill auf den Tensorkern-Kernel statt Triton | Prefill 29k: TP2×PP2 14,8 → 11,8 s (~1.970 → ~2.475 tok/s, −20 %), PP4 10,2–10,3 → 7,7 s (~2.845 → ~3.800 tok/s, −25 %); 27B und DSv4 unberührt. Decode gleich (TP2 45 ms, PP4 54 ms). Kuanda 40 Seeds je Arm gleichwertig (Route greift beim kurzen Prompt nicht). Kontrolle: Greedy 27B/DSv4 3/3, Flash-Next 1/3 wie vorher, Qualität 8/8 richtig | STAND 18.10. nachts, 18.10. vormittags; BS/ab_turing_2026-10-18.log, BS/nachlauf_turing_2026-10-18.log, BS/prodcheck_2026-10-18.log |
| 18.10., 13:39 | ple-prefetch-window cf50e1a2c = 58415430e + begrenztes Vorladefenster im PLE-Plattenzugriff (`ple_disk_prefetch_window_kib`, 4 MiB; nur `_C` neu) | Langprefill-Stillstände: vorgeladene Dateiseiten wurden vor dem Kopieren verdrängt (Freigabe Peuqui nach A/B/A/B; Kontrolle BS/prodcheck_2026-10-18b.log bestanden) | PP4 184k 131,8–183,0 → 63,6–69,4 s (~1.010–1.400 → ~2.650–2.900 tok/s), 250k 80,8–148,8 → 81,3–82,0 s; TP2×PP2 184k 108,5–127,1 → 78,6–98,6 s, 250k im Rauschen (113,5–137,9 gegen 125,5–136,8 s). Faults im PLE-Worker PP4 536k–1,06 Mio. → 110k–208k. 29k und Decode gleich; PP4-Greedy fm/prod wortgleich, Qualität gleichwertig. Kontrolle: PP4 184k 72,9 s (vorher 134,6 s), Greedy 27B/DSv4 3/3, Qualität 27B/DSv4 bytegleich zu 08:52 | STAND 18.10. vormittags (Fix gebaut, A/B im Modell); BS/ab_plewindow_2026-10-18.log, BS/swap_plewindow_2026-10-18.csv, BS/prodcheck_2026-10-18b.log |
| 18.10., ~21:50 | ple-cascade-runtime-merge 6bbcd40be = cf50e1a2c + Entscheidung „VRAM-Zeilen selbst einmischen“ beim Aufbau festgehalten (nur Python) | Flash-Next rechnete seit fork-main ohne die VRAM-Zeilen der PLE-Einbettung: der Forward las die Kaskaden-Config, die zur Laufzeit nicht gesetzt ist, und nahm den rohen Worker-Puffer (VRAM-Plätze Nullen/Reste; PP4 41 % der Plätze, TP2×PP2 ~78 % der Zeilen resident) | Qualität: alle Plätze bitgleich zum Checkpoint (vorher VRAM-Plätze 0/10.592), mittlere NLL deutscher Text 1,4115/1,4023 → 1,3609/1,3609 (weniger ist besser), Ausgaben deterministisch, PP4 und TP2×PP2 wortgleich (Greedy 3/3 in der Kontrolle). Tempo gleich: Decode edit PP4 54 ms = 92,3 gegen 92,5 tok/s, TP2×PP2 45 ms = 110,0 gegen 110,0 tok/s; 29k-TTFT gleich; PP4 184k 71,9/72,2 gegen 73,3/74,5 s. Kontrolle (Kaltkompilat + Cache-Boot identisch): PP4 184k 71,1 s, TP2×PP2 99,6 s; Greedy 27B/DSv4 3/3; neue PP4/TP2-Referenzen | STAND 18.10. abends (Planpunkt 5); BS/ab_plemerge_2026-10-18.log, BS/ple_dump_truth_run3_2026-10-18.txt, BS/ple_dump_truth_fixdump_2026-10-18.txt, BS/prodcheck_2026-10-18c.log, BS/prodcheck_2026-10-18d.log |

- Zwischen 03.10. und 05.10. lief 138059c8 unverändert.
- Jede Umstellung wurde mit Greedy-Vergleich und den acht Qualitätsfragen abgenommen (händisch gelesen). Greedy-Abweichungen bei Flash-Next treten auch zwischen Boots desselben Codes auf und sind Formulierungsvarianten (STAND 16./17.10. nachts).
- Die Kontrolle nach der Umstellung um 08:53 lief für PP4 unter hohem Speicherdruck (943.977 Major Faults, 4.853 memory.high-Treffer): Greedy 1/3, Kuanda verzettelt. Der Textpfad von Flash-Next ist von 9a41a8e67 nicht berührt (STAND 17.10. vormittags).

### 9b Meilensteine mit gemessener Wirkung

#### DSv4

| Datum | Änderung | Wirkung | Quelle |
|---|---|---|---|
| 05.10. | Basis 1Cat main 2164365ab (fork-main, Produktion 65a3bf176) | Kurz greedy: prosa 84 → 69–71 ms (37,5–37,6 → 43,1–44,7 tok/s), code 87 → 72 ms (54,8–54,9 → 63,2–63,3 tok/s), edit (1.867 Tok) 91 → 77 ms (62,0–62,4 → 73,6–74,1 tok/s). 35,7k: 85–86 → 74–75 ms (29,6–39,1 → 32,7–43,6 tok/s). Prefill 35,7k 15,3 → 15,5–15,6 s (~2.330 → ~2.290–2.310 tok/s). Ursache des schnelleren Schritts nicht untersucht | STAND 05.10. abends, 05.10. morgens; BS/ab_forkmain_nm_2026-10-05.log |
| 16.10. | DSpark auf V2-Runner + Context-Buckets (62b127eab), Eintrag K=5 | Kurz greedy: prosa 70 → 63 ms (42,9–43,0 → 48,2–48,3 tok/s), code 73 → 65 ms (65,7–65,8 → 73,5–73,6 tok/s), edit (1.868 Tok) 78 → 70 ms (72,6–72,8 → 80,7–81,0 tok/s). 35,7k: 75–76 → 69–71 ms (31,4–46,7 → 32,8–51,1 tok/s). Prefill 35,7k 15,5–15,6 → 15,2–15,3 s (~2.290–2.310 → ~2.330–2.350 tok/s). Annahme gleich | STAND 16.10. nachts; BS/dsv4_v2dspark_ab_2026-10-16.log |
| 16.10. | dasselbe, Coding-Eintrag K=7 | Kurz greedy: prosa 76 → 68 ms (42,1 → 47,1 tok/s), code 79 → 71 ms (63,0–63,2 → 70,3–70,4 tok/s), edit (1.868 Tok) 85 → 77 ms (77,9–78,8 → 86,3–87,3 tok/s) | STAND 16.10. nachts; BS/dsv4k7_v2_ab_2026-10-16.log |
| 16.10. | Indexer: Score-Kacheln + Bucket bis zur maximalen Modelllänge (df0941355) | M-sonde: 178k 174,8–175,4 → 86,7–87,2 ms (19,1–20,1 → 38,4–42,0 tok/s); 287k 241,4–242,4 → 93,1–93,5 ms (12,6–13,1 → 34,1–34,3 tok/s). Unter 131.072 Tok unverändert | STAND 16.10. vormittags; BS/longctx_v1v2_2026-10-16.log, BS/longctx_fix_2026-10-16.log |

#### Flash-Next

| Datum | Änderung | Wirkung | Quelle |
|---|---|---|---|
| 06.10. | Host-Allreduce für TP2 ohne P2P (ee5813de2), TP2×PP2 | Kurz greedy: code 47–48 → 46 ms (83,6–88,8 → 90,0–91,0 tok/s), edit (1.885 Tok) 48 → 46 ms (104,5–104,8 → 109,0–109,3 tok/s). Prefill 29k gleich (18,7–18,8 s, ~1.550–1.560 tok/s) | STAND 06.10. nachts, 06.10. mittags; BS/ab_acc_2026-10-06.log |
| 06.10. | PP4-Aufteilung 12,12,12,12 → 11,11,14,12 | Prefill 29k 13,8–14,0 → 13,1–13,2 s (~2.080–2.120 → ~2.210–2.230 tok/s); Decode gleich; KV 467.118 → 439.091 Tok | STAND 06.10. früh, 06.10. mittags; BS/ab_partition_2026-10-06.log, BS/ab_acc_2026-10-06.log |
| 15.10. | PLE-Abruf im Prefill vorgezogen + Aufteilung 11,10,15,12 (baaa5a687), PP4 | Prefill 29k 13,1–14,1 → 12,5–12,8 s (~2.070–2.230 → ~2.280–2.340 tok/s); Decode gleich; KV 446.955 → 423.362 Tok | STAND 15.10. vormittags, 15.10. mittags; BS/partsweep_2026-10-15.log, BS/partsweep2_2026-10-15.log, BS/earlyparts_2026-10-15.log, BS/prodcheck2_2026-10-15.log |
| 16./17.10. | delta_h-Autotune mit `maxnreg=255` (9e81ffeb0), PP4 | Prefill 29k 12,5–12,6 → 11,6–11,9 s (~2.320–2.340 → ~2.450–2.520 tok/s); 250k 152,4–154,9 → 139,9–140,1 s (~1.610–1.640 → ~1.790 tok/s); Decode gleich | STAND 16./17.10. nachts; BS/ab_maxnreg_2026-10-16.log |
| 16./17.10. | dasselbe, TP2×PP2 | Prefill 29k 18,6–18,7 → 17,6–17,7 s (~1.560–1.570 → ~1.650–1.660 tok/s); 250k 291,4–294,8 → 253,4–262,6 s (~850–860 → ~950–990 tok/s); Decode gleich | STAND 16./17.10. nachts; BS/ab_maxnreg_2026-10-16.log |
| 17.10. | GDN-TileLang-Prefill + cuBLAS-QSA-Indexer auf Turing (turing-prefill ee261cc74) | Prefill 29k: TP2×PP2 17,6–17,7 → 14,8 s (~1.650–1.660 → ~1.970–1.980 tok/s), PP4 11,6 → 10,2–10,6 s (~2.510–2.520 → ~2.750–2.870 tok/s); TP2×PP2 250k 253,3–275,7 → 157,0–162,4 s; Decode gleich | STAND 17.10. nachmittags; BS/ab_turingprefill_2026-10-17.log |
| 18.10. | native page4-QSA-Prefill auf V100 UND RTX, mehrere KV-Köpfe je Rang (qsa-page4-turing) | Prefill 29k: TP2×PP2 14,8 → 11,8 s (1.972 → 2.475 tok/s), PP4 10,20–10,33 → 7,67–7,70 s (2.844 → 3.802 tok/s); der V100-Teil allein brachte nichts, der Gewinn kommt von den RTX-Stufen; Decode gleich. Langprefill 184k/250k bei PP4 vom Seiten-Cache beherrscht (51,7–184,0 s je Boot in beiden Armen) | STAND 18.10. nachts; BS/ab_turing_2026-10-18.log |
| 18.10. | begrenztes Vorladefenster im PLE-Plattenzugriff (ple-prefetch-window cf50e1a2c) | PP4 184k 131,8/183,0 → 69,4/63,6 s (~1.400/1.010 → ~2.650/2.900 tok/s), 250k 80,8/148,8 → 81,3/82,0 s; TP2×PP2 184k 108,5/127,1 → 78,6/98,6 s, 250k gleich im Rauschen; Ursache wieder gelesene Dateiseiten, nicht Swap (PLE-Worker-VmSwap 0 MiB im schlimmsten Lauf); 29k und Decode gleich | STAND 18.10. vormittags; BS/ab_plewindow_2026-10-18.log |

#### 27B

| Datum | Änderung | Wirkung | Quelle |
|---|---|---|---|
| 06.10. | Host-Allreduce für TP2 ohne P2P (ee5813de2) | Kurz greedy: prosa 37 → 33–34 ms (66,2–66,3 → 73,5–73,9 tok/s), code 37 → 33–34 ms (102,1–102,5 → 113,1–114,1 tok/s), edit (1.885 Tok) 39 → 35 ms (102,8–102,9 → 114,0–114,1 tok/s). 29k: 56–57 → 53 ms (31,6–40,6 → 34,0–42,6 tok/s). Prefill 29k gleich (41,4–41,5 s, ~705 tok/s) | STAND 06.10. nachts, 06.10. mittags; BS/ab_acc_2026-10-06.log |
| 15.10. | V2-Runner (nur Config) | Kurz greedy: prosa 33–34 → 32–33 ms (73,2–73,8 → 74,8–76,3 tok/s), code 33–34 → 32–33 ms (113,1–114,0 → 115,9–117,9 tok/s), edit (1.882 Tok) 35 → 34 ms (113,8–114,0 → 116,8–117,4 tok/s). 29k: 52–53 → 52 ms (34,1–42,7 → 38,0–47,4 tok/s). Prefill 29k 41,4–41,5 → 41,2–41,3 s (~705 → ~708 tok/s) | STAND 15.10. abends; BS/q27v2_ab_2026-10-15.log |
| 16./17.10. | delta_h-Autotune mit `maxnreg=255` (9e81ffeb0) | Prefill 29k 41,2–41,3 → 38,5–38,6 s (~710 → ~760 tok/s); 184k 395,6 → 378,8 s (~465 → ~486 tok/s); 250k 615,5 → 592,7 s (~406 → ~422 tok/s); Decode gleich | STAND 16./17.10. nachts; BS/ab_maxnreg_2026-10-16.log |
| 17.10. | GQA-gepackte FA2-Verify-Attention (9a41a8e67) | M-sonde: 184k 142,9–143,0 → 55,2–55,3 ms (19,4 → 50,1–50,2 tok/s), 250k 182,5 → 63,2 ms (14,2 → 41,5–41,6 tok/s). 29k bei temp 1,0: 52 → 38–39 ms (37,9–47,3 → 50,9–63,5 tok/s). Sehr kurzer Kontext: prosa 32 → 33 ms (76,1–76,3 → 74,4–74,7 tok/s), code 32–33 → 33 ms (116,4–117,7 → 114,1–115,3 tok/s). Prefill gleich | STAND 17.10. früh, 17.10. vormittags; BS/ab_gqapack_2026-10-17.log |

### 9c Geprüft und verworfen

- **sync-Scheduling unter PP (Issue #852), DSv4 PP5, 05.10.; am 15.10. gestrichen:** Prefill 35,7k 61,1–61,3 s (~580 tok/s) statt 15,5–15,6 s (~2.290–2.310 tok/s) bei async; prosa 72 ms = 41,8–41,9 tok/s statt 70 ms = 43,0 tok/s. STAND 05.10. spätnachmittags, 15.10. abends; BS/ab_sync_fix_2026-10-05.log, BS/ab_fm_notune_2026-10-05.log.
- **27B PP2 statt TP2, 06.10.:** Prefill 29k 24,7–24,9 s (~1.170–1.180 tok/s) statt 41,4–41,5 s (~705 tok/s), 81k 86,0–86,3 s (~940 tok/s) statt 134,2–134,7 s (~600 tok/s). Aber Schritt kurz 52 ms = 47,1–47,2 tok/s statt 37 ms = 66,3–66,5 tok/s und nach 81k 141–142 ms = 13,3–17,5 tok/s statt 87–88 ms = 21,5–27,0 tok/s → TP2 bleibt. STAND 06.10. vormittags (dort „36k“; die Prompts haben 29.167–29.243 Tok); BS/ab_pp2_2026-10-06.log, BS/ab_pp2_long_2026-10-06.log.
- **Oktober-Plan 3, adaptive Prüflänge für DSv4, 11.10.:** braucht sync. Schwelle 0,3: prosa 82–83 ms = 36,1–36,8 tok/s statt 70 ms = 42,9–43,0 tok/s (async); Schwelle 0,6: 109–126 ms = 25,6–29,7 tok/s. Erstes Token bei 11.876–11.930 Tok: sync 19,1–19,2 s (~620 tok/s) statt 5,2–5,4 s (~2.200–2.290 tok/s). Je ein Boot. STAND 11.10. nachts; BS/dsv4_av_2026-10-11.log, BS/dsv4_av2_2026-10-11.log.
- **Oktober-Plan 7, nicht-blockierende PP-Metadaten (Upstream #49274), 11.10.:** ohne eigene Messung verworfen. Upstream maß mit zwei gleichzeitigen Anfragen, unser Decode sendet schon ohne Metadaten. STAND 11.10. spätabends.
- **PP4-Aufteilungen ohne PLE-Überlappen, 15.10.:** keine übernommen.
  - 10,10,16,12: Prefill 29k 12,5 s (~2.330 tok/s), aber KV 281.061 statt 446.955 Tok (−37 %).
  - 9,11,16,12: 13,1–13,2 s (~2.210–2.230 tok/s); 10,11,15,12: 13,1–13,7 s (~2.130–2.230 tok/s).
  - 10,10,15,13: OOM auf Stufe 3; 9,10,17,12: KV unter 262.144 Tok. Schon am 06.10.: 11,11,13,13 OOM auf GPU 3.
  - Übernommen wurde 11,10,15,12 mit Überlappen, siehe 9b.
  - STAND 15.10. vormittags, 06.10. früh; BS/partsweep_2026-10-15.log, BS/partsweep2_2026-10-15.log, BS/partsweep3_2026-10-15.log.
- **MoE-Decode DSv4, 15.10.:** Roofline je Experte V100 754 von 866 GB/s (87 %), RTX 613 von 606 GB/s (am Anschlag) → kein Hebel über ~2 %. STAND 15.10. abends.
- **Probabilistische Entwürfe, Flash-Next PP4, 16./17.10.** (temp 1,0 / top_k 40 / min_p 0,1): Annahme Prosa 30,0 → 31,8 %, Code 77,2 → 76,9 %; tok/s Prosa +2,5 %, Code −1,5 bis −2 % → nicht umgestellt. STAND 16./17.10. nachts.
- **Volta-MMA-Kernel für sm_75 neu bauen, 17.10.:** hilft nicht. Die RTX 8000 führt m8n8k4 mit 45,5 TFLOPS aus (m16n8k8: 90,2; V100 m8n8k4: 92,4), der Compiler behält HMMA.884. Nur m16n8k8-Varianten würden helfen. STAND 17.10. nachmittags; BS/mma_shape_bench.cu.
- **TP2×PP2-Aufteilung, 17.10. (auf turing-prefill):** 24,24 bleibt. 23,25: 14,8 s (~1.970 tok/s, gleich) bei KV 666.170 statt 851.968 Tok; 22,26: 15,1–15,2 s (~1.920–1.940 tok/s) und Kuanda durchgefallen. STAND 17.10. nachmittags; BS/profile_partsweep_tp2_2026-10-17.log.
- **Kachel-Sweep der QSA-Prefill-Attention, 17.10.:** BLOCK_N 16/32 × 2/4/8 Warps × 1/2 Stufen, 1.616 Zeilen, Top-k 2.051, 184k Kontext. Die Produktionseinstellung (16, 4, 2) ist auf beiden Karten schon die schnellste: RTX 38,75 ms, V100 23,3 ms je Aufruf (weniger ist besser). Ursache des RTX-Rückstands: Triton 3.6 nutzt vor sm_80 keine Tensorkerne, der Kernel ist L1/Shared-gebunden, und Turing hat die halbe L1-Bandbreite je SM. STAND 17.10. nachmittags; BS/qsa_splitk_tile_bench_2026-10-17.log, BS/ncu_qsa_splitk_gpu0/1.ncu-rep.
- **FP8- bzw. Int4-quantisiertes Allreduce ohne P2P (vLLM #56551, #39783):** ohne Messung abgelehnt, weil verlustbehaftet (Qualität vor Tempo). STAND, Arbeitsplan Oktober 2026 (Recherche 02.10.).

### 9d Gesamtbild Stand 03.10. → Stand 17.10.

Quellen:
- **03.10.:** DSv4 und 27B aus den Produktionsarmen der nativen Gegenprobe (BS/ab_main_2026-10-03.log, 10:26–11:30, je ein Boot). PP4 und TP2×PP2 aus der Abschlussmessung des Endstands (= Produktion ab 09:50): PP4 Läufe endA/endB in BS/ab_final_2026-10-03.log, TP2×PP2 Lauf endB in BS/ab_final_tp2_2026-10-03.log. Boot-Zeiten von PP4 und TP2×PP2 aus BS/ab_main_2026-10-03.log (die ersten Endstand-Boots kompilierten neu).
- **17.10.:** Produktion 9a41a8e67. DSv4 aus BS/prodcheck_2026-10-17b.log (ein Boot). 27B, PP4, TP2×PP2 aus den Produktionsarmen prod-a/prod-b von BS/ab_turingprefill_2026-10-17.log.

Einheiten stehen in der Spalte „Kennzahl“; „ms = tok/s“ aus derselben Messung. Richtung: Zeiten weniger ist besser, tok/s mehr ist besser.

| Modell | Kennzahl | Stand 03.10. | Stand 17.10. | Vergleichbarkeit |
|---|---|---|---|---|
| DSv4 PP5 | Prefill 35,7k kalt (s; tok/s) | 15,3 (~2.330) | 15,2–15,3 (~2.330–2.350) | vergleichbar |
| DSv4 PP5 | Schritt 35,7k, temp 1,0 (ms = tok/s) | 85–86 = 31,3–36,4 | 70–71 = 42,0–51,2 | vergleichbar |
| DSv4 PP5 | Schritt kurz greedy, Prosa / Code (ms = tok/s) | 84–85 = 37,5 / 87 = 54,8–54,9 | 62–63 = 48,3 / 65 = 73,5 | vergleichbar, gleiche Prompts |
| DSv4 PP5 | Schritt Bearbeitung greedy (ms = tok/s) | 91 = 61,8–62,0 | 70 = 80,6–80,9 | eingeschränkt: Text 1.437 → 1.895 Tok |
| DSv4 PP5 | Schritt 178k / 287k, M-sonde (ms = tok/s) | nicht gemessen | 86,5 = 43,9 / 92,9 = 36,1 | Ausgangswert erst 16.10. (Produktion 62b127eab vor dem Fix): 174,8–175,4 = 19,1–20,1 / 241,4–242,4 = 12,6–13,1 |
| DSv4 PP5 | Prefill 178k / 287k, M-sonde (s; tok/s) | nicht gemessen | 113,1 (~1.580) / 222,9 (~1.290) | am 16.10. vor dem Fix gleich: 112,7 (~1.580) / 222,7–222,8 (~1.290) |
| DSv4 PP5 | Boot b+g (min:s) | 4:20 | 4:20 | vergleichbar, warmer Compile-Cache |
| DSv4 PP5 | KV-Pool (Tok) | 399.133 | 399.133 | |
| Flash-Next PP4 | Prefill 29k kalt (s; tok/s) | 13,5–13,8 (~2.110–2.170) | 11,6 (~2.510–2.520) | eingeschränkt: Aufteilung 12,12,12,12 → 11,10,15,12; Speicherdruck siehe unten |
| Flash-Next PP4 | Schritt 29k, temp 1,0 (ms = tok/s) | 61–66 = 30,7–41,0 | 61–65 = 28,3–41,0 | vergleichbar |
| Flash-Next PP4 | Schritt kurz greedy, Prosa / Code (ms = tok/s) | 52–55 = 45,7–48,6 / 53–56 = 74,5–79,0 | 53–54 = 44,0–48,2 / 53–55 = 75,6–80,3 | vergleichbar; Ausgaben wechseln zwischen Boots, daher tok/s weniger robust als ms |
| Flash-Next PP4 | Schritt Bearbeitung greedy (ms = tok/s) | 54 = 91,8–92,2 | 54 = 92,4–92,6 | eingeschränkt: Text 1.460 → 1.911 Tok |
| Flash-Next PP4 | Prefill 184k / 250k, M-sonde (s; tok/s) | nicht gemessen | 124,5–183,0 (~1.010–1.480) / 139,3–180,1 (~1.390–1.790) | streut mit den Major Faults der PLE-Plattenstufe |
| Flash-Next PP4 | Schritt 184k / 250k, M-sonde (ms = tok/s) | nicht gemessen | 61,6–62,5 = 46,9–48,7 / 65,8–67,3 = 39,1–40,6 | |
| Flash-Next PP4 | Boot b+g (min:s) | 3:28 | 3:31–4:00 | vergleichbar |
| Flash-Next PP4 | KV-Pool (Tok) | 421.103–425.286 | 423.362 | |
| Flash-Next TP2×PP2 | Prefill 29k kalt (s; tok/s) | 18,5–18,6 (~1.570–1.580) | 17,6–17,7 (~1.650–1.660) | vergleichbar; 03.10. ein Lauf |
| Flash-Next TP2×PP2 | Schritt 29k, temp 1,0 (ms = tok/s) | 56–57 = 37,6–43,5 | 54–56 = 38,0–44,8 | vergleichbar |
| Flash-Next TP2×PP2 | Schritt kurz greedy, Prosa / Code (ms = tok/s) | 48 = 48,8–49,0 / 48–51 = 84,8–88,7 | 45–46 = 54,2–56,3 / 45–46 = 88,4–97,8 | vergleichbar; Ausgaben wechseln zwischen Boots |
| Flash-Next TP2×PP2 | Schritt Bearbeitung greedy (ms = tok/s) | 49 = 101,7–101,8 | 46 = 109,1–109,6 | eingeschränkt: Text 1.460 → 1.911 Tok |
| Flash-Next TP2×PP2 | Prefill 184k / 250k, M-sonde (s; tok/s) | nicht gemessen | 178,9–194,1 (~950–1.030) / 253,3–275,7 (~910–990) | |
| Flash-Next TP2×PP2 | Schritt 184k / 250k, M-sonde (ms = tok/s) | nicht gemessen | 53,4–53,6 = 57,0–60,5 / 58,0–59,0 = 45,1–46,1 | |
| Flash-Next TP2×PP2 | Boot b+g (min:s) | 4:26 | 4:16–4:29 | vergleichbar |
| Flash-Next TP2×PP2 | KV-Pool (Tok) | 762.727 | 843.601 | |
| 27B TP2 | Prefill 29k kalt (s; tok/s) | 41,4 (~705) | 38,5–38,6 (~756–760) | vergleichbar; 03.10. ein Boot |
| 27B TP2 | Schritt 29k, temp 1,0 (ms = tok/s) | 56–57 = 34,1–40,0 | 38–39 = 50,7–63,6 | vergleichbar |
| 27B TP2 | Schritt kurz greedy, Prosa / Code (ms = tok/s) | 37 = 66,3–66,5 / 37 = 102,5–102,7 | 33 = 74,4–74,7 / 33 = 115,0–115,2 | vergleichbar, gleiche Prompts |
| 27B TP2 | Schritt Bearbeitung greedy (ms = tok/s) | 38 = 103,7–103,8 | 34 = 118,6–119,2 | eingeschränkt: Text 1.460 → 1.911 Tok |
| 27B TP2 | Prefill 184k / 250k, M-sonde (s; tok/s) | nicht gemessen | 378,7–378,8 (~486) / 592,6 (~422) | Ausgangswert erst 16.10. (Produktion df0941355): 395,6 (~465) / 615,5 (~406) |
| 27B TP2 | Schritt 184k / 250k, M-sonde (ms = tok/s) | nicht gemessen | 55,2–55,3 = 50,1–50,2 / 63,1–63,2 = 39,0 | Ausgangswert 16.10.: 142,9–143,0 = 19,4 / 182,4–182,6 = 14,2 |
| 27B TP2 | Boot b+g (min:s) | 2:27 | 1:52–1:55 | eingeschränkt: b+g enthält die Antwortzeit, die mit dem schnelleren Decode sinkt |
| 27B TP2 | KV-Pool (Tok) | 979.027 | 1.037.111 | V2-Runner seit 15.10. |

Nicht vergleichbar bzw. Vorbehalte:
- **Bearbeitungstext:** gewechselt (1.460 / 1.437 → 1.911 / 1.895 Tok), die Bearbeitungszeilen zeigen daher nur die Richtung.
- **Speicherdruck PP4:** 03.10. Endstand 361 / 405 memory.high-Treffer bei 736 / 785 MiB von der Platte; 17.10. Produktionsarme 3.504 / 2.620 Treffer bei 10.927 / 8.642 MiB. Die Läufe vom 17.10. enthalten die Lang-Kontext-Sonde, die Zähler gelten je Lauf und sind deshalb nicht vergleichbar. Der 29k-Prefill liegt vor der Sonde und ist in beiden PP4-Armen vom 17.10. gleich (11,6 s, ~2.510–2.520 tok/s).
- **Lange Kontexte:** M-sonde gibt es erst seit 16.10.; für 03.10. fehlen Werte über 35,7k. Die Ausgangswerte vom 16.10. sind keine Messung des Stands 03.10.
- **Je ein Boot:** DSv4 an beiden Tagen sowie 27B und TP2×PP2 am 03.10.

## 31.10.2026: prod-v5b (Baum `1Cat-vLLM-v5b`, 9bc45c663, FA2 802051016046)

Belege `ab_v5b_{dsv4,dflash2,glm}_2026-10-31*.log`, `ab_fa2wave_q27_2026-10-31a.log`, Kontrolle `validate_prod_v5b_*_2026-10-31.log`; ms je Runde (weniger besser), tok/s (mehr besser), gegen prod-v5/v5a.

| Eintrag | Kontext | vorher ms | prod-v5b ms | vorher tok/s | prod-v5b tok/s |
|---|---|---|---|---|---|
| DSv4 | 287 039 | 73,0 | 64,3 | 42,5 | 50,2 |
| DSv4 | 336 216 | 74,4 | 65,0 | 43,5 | 52,3 |
| 27B MTP | 249 992 | 60,4 | 57,1 | 42,1 | 44,9 |
| 27B MTP | 259 552 | 61,7 | 58,0 | 42,6 | 45,3 |
| 27B DFlash2 | 249 992 | 66,3 | 63,1 | 39,4 | 41,3 |
| 27B DFlash2 | 259 552 | 66,8 | 63,8 | 38,1 | 40,1 |
| GLM | 516 196 | 94,2 | 94,7 | 35,8 | 41,5 |

GLM gleich innerhalb der Streuung (tok/s folgen der je Lauf schwankenden Annahme). Kurzer Kontext, Prefill, Pools, Betriebsspeicher gleich; Texte gleich.

## 04.11.2026: Abschluss-Sweep aller Produktionseinträge (prod-v5d)

Peuqui 04.11.: „abschlussmäßig einen Sweep … mit GSM8K-30 und ein bisschen Coding, eine vernünftige Benchmark-Tabelle“. Gemessen 05:41–07:48 nach dem Neustart um 05:30, AIfred-Dienst aus, ein Boot je Eintrag über llama-swap, Baum `1Cat-vLLM-v5d` (Zweig `prod-v5d` ae0d76216, 0 geänderte Dateien), Kette BS/sweep_2026-11-04/run_chain.sh, Einzelskript BS/sweep_entry_2026-11-04.sh.

**Belege:** Log BS/sweep_2026-11-04.log, Rohdaten BS/sweep_2026-11-04/<Eintrag>/ (client, gsm8k, coding, quality, prefix, reasoning, robustness, gpu-mem), Langkontext Q/longctx-sweep-2026-11-04-<Eintrag>-max.json. Die Tabellen erzeugt BS/sweep_table_2026-11-04.py aus diesen Dateien (Ausgabe BS/sweep_2026-11-04/table.md und table.json).

**Messverfahren**
- **Prefill / Decode (BS/glm_ab_client.py):** temperature 0, Median aus 3 Prefill-Läufen (Fülltext 8.490–8.921 Tok je Tokenizer, max_tokens 1), 3 kurzen Decodes zu 192 Tok und 2 Decodes nach dem Fülltext; Decode = Token nach dem ersten / Zeit danach, „tok/s = ms/Token“ aus derselben Messung.
- **GSM8K-30 (BS/gsm8k_api_client.py):** die ersten 30 Testfragen, temperature 0, Denken an, max_tokens 1.024 (wie in allen früheren Kontrollen); Annahme = Token je Prüfrunde.
- **Coding (BS/coding_probe.py, neu):** sechs kleine Aufgaben (römische Zahlen, Intervalle, Dauer-Parser, Fehler in einer Binärsuche, häufigste Wörter, LRU-Cache), temperature 0, Standard-Denkmodus des Eintrags; der letzte Python-Block läuft mit verdeckten Asserts in eigenem Interpreter (`python3 -I`, 20 s). DeepSeek und Qwen antworten ohne Denken, GLM denkt immer (sein Median enthält die Denkphase).
- **Langkontext (M-sonde, BS/longctx_decode_probe.py mit `LONGCTX_MAX=1`):** greedy, 400 Ausgabetoken, echter Text bis nahe an die maximale Länge des Eintrags; Schritt = Decode-Zeit / Engine-Runden.
- **Texte:** acht Qualitätsfragen byteweise gegen `validate_v5d_<Eintrag>_2026-10-31/quality.json`; Abweichungen von Hand gelesen.
- **Boot:** „bereit nach“ = erste Anfrage bis Server bereit (ohne Antwortzeit, anders als b+g in Abschnitt 1–9).

Richtung: Zeiten (s, ms, min:s) – weniger ist besser; tok/s, Annahme, richtige Antworten, KV-Pool – mehr ist besser.

### Ergebnis je Eintrag

Einträge: dsv4 = DeepSeek-V4-Flash 284B PP5 DSpark k=5 (500.000 Tok), k7 = derselbe als Coding-Eintrag k=7 (307.200 Tok), glm = GLM-5.3-Flash NVFP4 PP5 DFlash2 (524.288 Tok), q27 = Qwen3.8-27B NVFP4 TP2 RTX MTP k=3, fp8rtx = Qwen3.8-27B FP8 TP2 RTX MTP k=3, fp8v100 = dasselbe auf dem V100-Paar (alle 27B 262.144 Tok).

| Eintrag | Prefill (s @ Tok; tok/s) | Decode kurz (tok/s = ms/Token) | Decode nach Prompt (tok/s = ms/Token) | GSM8K-30 richtig | GSM8K Decode (tok/s) | Annahme (Tok/Runde) | Coding (bestanden; Median tok/s) | Texte gleich | Boot bis bereit |
|---|---|---|---|---|---|---|---|---|---|
| dsv4 | 2,28 @ 8921 (3 918) | 55,86 = 17,9 | 56,38 = 17,8 @ 8921 | 29/30 (3 abgeschnitten) | 69,32 | 4,103 | 6/6; 89,07 | 8/8 | 4:23 min |
| k7 | 2,28 @ 8921 (3 917) | 52,59 = 19,0 | 56,44 = 17,8 @ 8921 | 29/30 (3 abgeschnitten) | 68,84 | 4,449 | 6/6; 94,18 | 8/8 | 4:00 min |
| glm | 4,27 @ 8687 (2 034) | 41,81 = 23,9 | 45,57 = 22,0 @ 8687 | 29/30 (0 abgeschnitten) | 61,94 | 5,430 | 6/6; 56,34 (mit Denken) | 8/8 | 6:36 min |
| q27 | 5,60 @ 8490 (1 517) | 78,11 = 12,8 | 79,52 = 12,6 @ 8490 | 28/30 (3 abgeschnitten) | 99,73 | 3,348 | 6/6; 120,93 | 7/8 (zug) | 1:36 min |
| fp8rtx | 5,55 @ 8490 (1 530) | 54,66 = 18,3 | 63,95 = 15,7 @ 8490 | 27/30 (3 abgeschnitten) | 75,00 | 3,326 | 6/6; 88,32 | 7/8 (zug) | 2:34 min |
| fp8v100 | 6,63 @ 8490 (1 280) | 47,44 = 21,1 | 55,30 = 18,1 @ 8490 | 27/30 (4 abgeschnitten) | 63,80 | 3,298 | 6/6; 76,32 | 8/8 | 2:18 min |

Langkontext (Prefill-Durchsatz mit „~“ gerechnet als Prompttoken / Prefill-Zeit):

| Eintrag | Stufe | Prompt (Tok) | Prefill (s bzw. min:s; ~tok/s) | Schritt je Runde (ms) | Decode (tok/s) |
|---|---|---|---|---|---|
| dsv4 | warmup | 32668 | 7,1 s (~4 610) | 57,6 | 62,4 |
| dsv4 | ctx150k | 178480 | 40,8 s (~4 380) | 62,1 | 58,9 |
| dsv4 | ctx250k | 287039 | 1:13 min (~3 930) | 68,2 | 47,2 |
| dsv4 | ctxmax | 486316 | 2:26 min (~3 340) | 69,2 | 45,4 |
| k7 | warmup | 32668 | 7,1 s (~4 630) | 62,3 | 63,4 |
| k7 | ctx150k | 178480 | 40,9 s (~4 370) | 69,7 | 52,1 |
| k7 | ctx250k | 287039 | 1:13 min (~3 940) | 70,4 | 42,0 |
| k7 | ctxmax | 302833 | 1:18 min (~3 880) | 70,4 | 45,4 |
| glm | warmup | 31320 | 14,6 s (~2 140) | 82,3 | 44,1 |
| glm | ctx150k | 169693 | 1:17 min (~2 190) | 86,0 | 36,5 |
| glm | ctx250k | 283230 | 2:11 min (~2 170) | 91,6 | 50,1 |
| glm | ctxmax | 516196 | 4:04 min (~2 110) | 94,0 | 39,7 |
| q27 | warmup | 33208 | 22,8 s (~1 460) | 34,5 | 89,0 |
| q27 | ctx150k | 184134 | 2:55 min (~1 050) | 49,5 | 55,6 |
| q27 | ctx250k | 249992 | 4:30 min (~926) | 56,2 | 45,2 |
| q27 | ctxmax | 259552 | 4:45 min (~910) | 57,1 | 46,3 |
| fp8rtx | warmup | 33208 | 22,9 s (~1 450) | 45,7 | 66,2 |
| fp8rtx | ctx150k | 184134 | 2:56 min (~1 050) | 60,8 | 43,2 |
| fp8rtx | ctx250k | 249992 | 4:31 min (~923) | 67,4 | 39,2 |
| fp8rtx | ctxmax | 259552 | 4:46 min (~907) | 68,3 | 38,7 |
| fp8v100 | warmup | 33208 | 29,0 s (~1 150) | 53,7 | 56,3 |
| fp8v100 | ctx150k | 184134 | 4:44 min (~648) | 75,3 | 35,1 |
| fp8v100 | ctx250k | 249992 | 7:37 min (~546) | 84,8 | 31,0 |
| fp8v100 | ctxmax | 259552 | 8:06 min (~534) | 86,9 | 30,8 |

Die tok/s im Langkontext folgen der Annahme je Runde (bei glm ctx250k 50,1 über ctx150k 36,5); vergleichbar ist der Schritt in ms.

| Eintrag | KV-Pool (Tok) | Spitze memory.used je Karte (MiB, PCI 0–4; 0 und 2 RTX 8000, 1, 3, 4 V100) |
|---|---|---|
| dsv4 | 509 292 | 0=39885 1=30818 2=47089 3=30818 4=30818 |
| k7 | 317 261 | 0=39885 1=30394 2=46627 3=30394 4=30394 |
| glm | 676 645 | 0=48139 1=30746 2=47517 3=30502 4=30748 |
| q27 | 1 040 933 | 0=48331 1=0 2=48331 3=0 4=0 |
| fp8rtx | 876 615 | 0=46925 1=0 2=46925 3=0 4=0 |
| fp8v100 | 444 804 | 0=1 1=32342 2=1 3=32342 4=0 |

**Befunde**
- **Tempo gleich zum Kontrolllauf** (BS/validate_v5d_<Eintrag>_2026-11-03.log, GLM BS/validate_v5d_glm_2026-11-02.log), Decode kurz: dsv4 55,86 gegen 55,88, k7 52,59 gegen 52,58, glm 41,81 gegen 41,83, q27 78,11 gegen 78,02, fp8rtx 54,66 gegen 54,76, fp8v100 47,44 gegen 47,45 tok/s (höchstens 0,2 % Abstand). GSM8K-Treffer gleich bis auf q27 (28 statt 29, eine Antwort mehr an der Längengrenze).
- **Texte:** 46 von 48 byteweise gleich. Die zwei abweichenden (Zugfrage bei q27 und fp8rtx) von Hand gelesen: beide rechnen 9:40–13:05 = 41/12 h und 287 km zu genau 84 km/h, nur der Rechenweg ist anders formuliert. Dieselbe Frage schwankte schon am 03.11. zwischen Boots (fp8rtx 754 gegen 741 Tok, q27 782 gegen 760).
- **GSM8K-Fehler sind keine Rechenfehler:** Falsch sind nur Frage 12 und bei allen drei 27B-Fassungen die Fragen 2 und 16. Frage 12 (Zitronenbaum, 12 oder 13 Jahre) ist mehrdeutig: GLM antwortet fertig gerechnet 12, die übrigen brechen beim Abwägen an der Grenze von 1.024 Token ab und werden mit der letzten Zahl im Text gewertet, q27 dabei zufällig mit der richtigen 13. Die Fragen 2 und 16 brechen ebenfalls an der Grenze mitten im Abwägen ab (dsv4 falsch: 12; k7: 12; glm: 12; q27: 2, 16; fp8rtx und fp8v100: 2, 12, 16). GSM8K-30 mit 1.024 Token trennt NVFP4 und FP8 deshalb nicht in der Qualität.
- **Coding 6/6 bei allen Einträgen.** k7 gegen dsv4: Coding-Median 94,18 gegen 89,07 tok/s (+5,7 %), Decode kurz 52,59 gegen 55,86 (−5,9 %), KV-Pool 317 261 gegen 509 292 Tok.
- **27B-FP8 von der SSD:** Boot bis bereit fp8rtx 5:29 → 2:34 min, fp8v100 5:27 → 2:18 min (03.11. von `/mnt/speicher`, jetzt `/home/mp/models`); Texte und Tempo gleich. Die HDD-Kopie ist danach gelöscht.

### 27B: NVFP4 gegen FP8 (Grundlage für Peuquis Entscheidung)

Prozent gegen fp8rtx; mehr ist besser bei tok/s und Pool, weniger bei s und ms.

| Kennzahl | q27 NVFP4 (RTX) | fp8rtx FP8 (RTX) | fp8v100 FP8 (V100) |
|---|---|---|---|
| Decode kurz (tok/s = ms/Token) | 78,11 = 12,8 (+42,9 %) | 54,66 = 18,3 | 47,44 = 21,1 (−13,2 %) |
| GSM8K Decode (tok/s) | 99,73 (+33,0 %) | 75,00 | 63,80 (−14,9 %) |
| Coding Median (tok/s) | 120,93 (+36,9 %) | 88,32 | 76,32 (−13,6 %) |
| Prefill 8.490 Tok (s) | 5,60 | 5,55 | 6,63 |
| 250k: Prefill (min:s); Schritt (ms = tok/s) | 4:30; 56,2 = 45,2 | 4:31; 67,4 = 39,2 | 7:37; 84,8 = 31,0 |
| KV-Pool (Tok) | 1 040 933 | 876 615 | 444 804 |
| GSM8K-30 / Coding / Texte | 28/30 / 6/6 / richtig | 27/30 / 6/6 / richtig | 27/30 / 6/6 / richtig |

Eine Qualitätsdifferenz zwischen NVFP4 und FP8 zeigt keiner unserer Tests; die Rangfolge BF16 > FP8 > NVFP4 folgt aus der Quantisierung, nicht aus einer Messung hier. **Überholt am selben Abend:** Der Qualitätsvergleich gegen das unquantisierte Original (Abschnitt „04.11.2026: Qualitätsvergleich 27B“) misst den Unterschied. fp8v100 ist in jeder Tempokennzahl langsamer als fp8rtx und hat den halben Pool.

### Gesamtbild seit August je Modell

Die Messarten wechselten über die Monate (Abschnitt 1–9); die Spalte „Vergleichbarkeit“ sagt, wie weit die Zahlen nebeneinander taugen.

| Modell | Kennzahl | Anfang (Datum; Quelle) | 04.11.2026 | Vergleichbarkeit |
|---|---|---|---|---|
| DSv4 PP5 | Decode kurz (tok/s) | 25.08.: 0,07–0,36 (eager, Emulation); 04.09.: 27,4 / 28,0 (temp 0) (Abschnitt 1b) | 55,86 = 17,9 ms | eingeschränkt: Messart wechselt; llama.cpp-Referenz 25.08. 40,4 / 42,8 tok/s (M-bench) |
| DSv4 PP5 | Prefill | 11.09.: 64.349 Tok in 9:01 min (~119 tok/s) (1a) | 32.668 Tok in 7,1 s (~4 610), 178.480 in 40,8 s (~4 380), 486.316 in 2:26 min (~3 340) | grob ~37× bei größerem Prompt |
| DSv4 PP5 | Decode bei 287k (ms = tok/s) | 16.10. vor dem Indexer-Fix: 241,4–242,4 = 12,6–13,1 (9b) | 68,2 = 47,2 (287.039 Tok) | vergleichbar (M-sonde) |
| DSv4 PP5 | Kontext / KV-Pool (Tok) | 11.09.: 65.536 / 93.622 (1d) | 500.000 / 509.292, gemessen bis 486.316 | |
| DSv4 PP5 | Boot | 12./13.09.: 8:07 / 8:39 min b+g (1d) | 4:23 min bis bereit | eingeschränkt: b+g enthält Antwortzeit |
| 27B NVFP4 TP2 RTX | Decode kurz (tok/s) | 09.09.: 73,35 (M-speed, MTP k=3) (3b) | 78,11 = 12,8 ms | eingeschränkt: M-speed schließt TTFT ein; 26.09. temp 1,0 Prosa 48,6–55,8 |
| 27B NVFP4 TP2 RTX | Prefill | 26.09.: 14,7k in 27,4–27,8 s (~530 tok/s) (3a) | 8.490 in 5,60 s (1 517), 33.208 in 22,8 s (~1 460) | vergleichbar in der Größenordnung |
| 27B NVFP4 TP2 RTX | 250k: Prefill; Schritt (ms = tok/s) | 16.10.: 615,5 s (~406 tok/s); 182,4–182,6 = 14,2 (9d) | 270,0 s (~926); 56,2 = 45,2 | vergleichbar (M-sonde) |
| 27B NVFP4 TP2 RTX | Kontext / KV-Pool (Tok) | 07.09.: 32.768 / 661.796 (3c) | 262.144 / 1.040.933 | |
| 27B NVFP4 TP2 RTX | Boot | 07.09.: 6:30 min (probe.sh) (3c) | 1:36 min bis bereit | eingeschränkt |
| 27B FP8 TP2 RTX | 184k / 250k: Prefill; Schritt (ms = tok/s) | 20.10. (erste Messung, BS/ab_q27fp8turing_2026-10-20.log:83-84): 351,7 s (~524) / 556,4 s (~449); 67,1 = 39,4 / 75,0 = 35,2 | 176,0 s (~1 046) / 270,9 s (~923); 60,8 = 43,2 / 67,4 = 39,2 | vergleichbar (M-sonde) |
| 27B FP8 TP2 V100 | 184k / 250k: Schritt (ms = tok/s) | 31.10. (BS/validate_prod_v5b_fp8v100_2026-10-31.log:69-70): 126,7 = 20,9 / 155,8 = 17,2 | 75,3 = 35,1 / 84,8 = 31,0 | vergleichbar (M-sonde); Hebel V100-Verify 01.11. |
| GLM PP5 | Decode kurz (tok/s = ms/Token) | 25.10. ohne Entwurf: 24,02 = 41,6 (BS/ab_glm_dflash2_m_2026-10-25.log:13); erste DFlash2-Fassung: 32,28 = 31,0 (BS/ab_glm_dflash2_j_2026-10-24.log:20) | 41,81 = 23,9 | vergleichbar (gleicher Client); ×1,74 gegen ohne Entwurf |
| GLM PP5 | GSM8K Decode (tok/s) | 25.10. ohne Entwurf: 23,26, 59/60 (BS/ab_glm_dflash2_m_2026-10-25.log:36-40); DFlash2: 53,35, 59/60, Annahme 5,511 (BS/ab_glm_dflash2_j_2026-10-24.log:35-40) | 61,94, 29/30, Annahme 5,430 | eingeschränkt: GSM8K-60 gegen -30; ×2,66 gegen ohne Entwurf |
| GLM PP5 | 516.196 Tok: Prefill; Schritt (ms = tok/s) | 25.10. ohne Entwurf: 254,8 s; 69,6 = 14,4 (Q/longctx-glm53-dflash2m-1-D512.json); DFlash2: 273,1 s; 129,9 = 24,8 (Q/longctx-glm53-dflash2j-2-E512.json) | 244,4 s; 94,0 = 39,7 | vergleichbar (M-sonde); ×2,76 gegen ohne Entwurf |
| GLM PP5 | Prefill 8.687 Tok (s; tok/s) | 25.10.: ohne Entwurf 4,26 (2 038), DFlash2 4,56 (1 906) | 4,27 (2 034) | vergleichbar |
| GLM PP5 | KV-Pool (Tok) | 25.10. DFlash2: 667.683 (ohne Entwurf 1.167.414) | 676.645 | |
| GLM PP5 | Boot bis bereit | 25.10.: 9:53 min (BS/ab_glm_dflash2_j_2026-10-24.log:11, Swap-Sturm) | 6:36 min | eingeschränkt |

## 04.11.2026: Qualitätsvergleich 27B NVFP4 gegen FP8 gegen das Original

Anlass: Peuqui nach dem Sweep: „besserer Test der NVFP4 gegen FP8. Qualität muss herausgearbeitet werden.“ Bezug ist das unquantisierte Qwen/Qwen3.8-27B (BF16-Gewichte, Revision 1d4bf0f2ff = Quellrevision e13a4f0e35 von RadixArks NVFP4 bis auf die README), auf unseren Karten wie die Produktion in fp16 gerechnet. Alle drei Modelle laufen aus `1Cat-vLLM-v5d` (ae0d76216) auf den zwei RTX 8000, TP2, MTP k=3, KV fp16 (die FP8-KV-Anweisung des NVFP4-Checkpoints ignoriert der Stack auf Volta/Turing). RadixArks Rezept ist W4A4 (MLP und `lm_head` NVFP4 Gruppe 16, Attention FP8, MTP und Bildteil BF16); unser `TuringQpn2NvFp4LinearKernel` rechnet die Aktivierungen in fp16.

Werkzeuge in `~/.cache/bench-scripts/`: Kette `qref_chain_2026-11-04.sh` (Log `qref_chain_2026-11-04.log`), Ergebnisse `qref_2026-11-04/` (`report.md`, `report.json`). Teil 1 auf Testeinträgen `*-qref-vllm` (Produktionseintrag mit GMU 0,90, sonst gleich), Teil 2 auf den unveränderten Produktionseinträgen. Ein erster Lauf (11:35–11:56) ist verworfen (Fehler in meinem Antwort-Generator, STAND 04.11. 11:40).

### Teil 1: Token für Token gegen das Original

Alle Modelle bewerten dieselben Token-IDs (prompt_logprobs, Top-20): 163 840 Token Korpus (deutsche AIfred-Doku, Wikitext-2, frische englische PR-Texte, eigener Code, GSM8K-Lösungswege, ein 32k-Dokument Deutsch) plus 11 946 Token aus 24 Antworten des Originals (greedy mit Denken, alle 24 von Hand gelesen: inhaltlich richtig, drei an der Grenze von 1 536 Token im Denkteil abgeschnitten). Kontrolle der Sonde: Das Original wählt bei der Nachbewertung seiner eigenen Antworten an 99,8–99,9 % der Stellen dasselbe Top-Token. KL über die Top-20 des Originals plus Restmasse genähert (liegt unter der vollen KL, für beide Modelle gleich). 95-%-Intervalle per Bootstrap über Blöcke zu 512 Positionen.

| Bereich (Positionen) | Perplexität Original / NVFP4 / FP8 (weniger ist besser) | KL zum Original NVFP4 / FP8 (Nats, weniger ist besser) | anderes Top-Token als das Original NVFP4 / FP8 (weniger ist besser) |
|---|---|---|---|
| alle (175 721) | 3,610 / 3,675 (+1,8 %) / 3,616 (+0,15 %) | 0,0199 [0,0188; 0,0211] / 0,0023 [0,0021; 0,0024] | 6,74 % / 1,99 % |
| deutsche Prosa (32 752) | 5,414 / 5,514 / 5,418 | 0,0187 / 0,0021 | 7,14 % / 2,21 % |
| Wikitext-2 (32 752) | 5,688 / 5,838 / 5,699 | 0,0247 / 0,0020 | 8,50 % / 2,02 % |
| frische englische Texte (16 376) | 7,112 / 7,270 / 7,123 | 0,0221 / 0,0025 | 9,95 % / 2,88 % |
| eigener Code (32 752) | 2,546 / 2,580 / 2,548 | 0,0152 / 0,0019 | 4,75 % / 1,52 % |
| GSM8K-Lösungswege (16 376) | 2,338 / 2,381 / 2,351 | 0,0384 / 0,0052 | 5,81 % / 1,91 % |
| 32k-Dokument Deutsch (32 767) | 2,807 / 2,841 / 2,810 | 0,0116 / 0,0017 | 6,18 % / 1,96 % |
| Antworten des Originals: Deutsch (2 930) | 1,313 / 1,342 / 1,317 | 0,0236 / 0,0028 | 5,49 % / 1,95 % |
| Antworten des Originals: Englisch/Code (6 681) | 1,310 / 1,327 / 1,309 | 0,0174 / 0,0019 | 5,36 % / 1,65 % |
| Antworten des Originals: Mathe (2 335) | 1,126 / 1,133 / 1,126 | 0,0067 / 0,0008 | 1,97 % / 0,56 % |

Mehrverlust gegen das Original (ΔNLL, Nats je Token, weniger ist besser) über alle Positionen: NVFP4 0,0177 [0,0163; 0,0190], FP8 0,0015 [0,0011; 0,0020]. KL des schlechtesten Prozents der Stellen (99. Perzentil): NVFP4 0,190, FP8 0,026. Die KL des NVFP4 liegt je Bereich beim 6,9- bis 12,2-Fachen der FP8-KL. Mit der Position im 32k-Dokument wächst keine der beiden Abweichungen (KL NVFP4 0,0187 / 0,0132 / 0,0096 / 0,0123, FP8 0,0022 / 0,0018 / 0,0014 / 0,0018 für die Positionen 1–1k / 1k–4k / 4k–16k / 16k–32k).

### Teil 2: Aufgaben

| Test | Original | NVFP4 | FP8 | gepaart NVFP4 gegen FP8 (McNemar exakt, zweiseitig) |
|---|---|---|---|---|
| MMLU-Pro, 1 400 Fragen (je Fachgebiet 100, fester Startwert), ohne Denken, richtig (mehr ist besser) | 870 (62,1 %) | 849 (60,6 %) | 880 (62,9 %) | nur FP8 richtig 66, nur NVFP4 35, p = 0,003 |
| dasselbe, Zahlenantworten gegen die Optionen abgeglichen | 873 | 851 | 881 | 64 zu 34, p = 0,003 |
| gleiche MMLU-Antwort wie das Original | – | 1 187 (84,8 %) | 1 327 (94,8 %) | Original gegen FP8: 13 zu 23, p = 0,13; gegen NVFP4: 61 zu 40, p = 0,046 |
| GSM8K, alle 1 319 Fragen, Denken xhigh, max_tokens 16 384, richtig (mehr ist besser) | – | 1 277 (96,82 %) | 1 288 (97,65 %) | nur FP8 richtig 16, nur NVFP4 5, p = 0,027 |
| Nadeltest 60k/120k/240k: Einzelfragen; „alle zehn auflisten“ | 30/30; 10, 10, 9 | 30/30; 10, 10, 10 | 30/30; 10, 10, 9 | kein Unterschied (fehlend bei 240k jeweils „Otter“) |

GSM8K, die 21 abweichenden Fälle gelesen: Unter den 16 nur beim NVFP4 falschen sind fünf klare Rechen- oder Lesefehler (7 − 1 = 8; −6 − 12 + 4 = −4; Wochensumme 42 statt 48; April mit 6 Wochen; „doppelt so viele Jungen“ umgekehrt), eine Denkschleife bis 16 384 Token, zehn Auslegungen unklaren Wortlauts. Von den 5 nur bei FP8 falschen sind zwei keine Fehler: Frage 1038 ist im Datensatz falsch beschriftet (Lösungsweg 6 Jahre, Label „#### 4“; FP8 antwortet 6), Frage 753 beantwortet FP8 mit „86 glasses and 42 plates“ statt der Summe 128. RadixArk nennt für das NVFP4 97,27 % (Sampling mit Temperatur 1,0, SGLang, B300). MMLU-Pro verliert das NVFP4 vor allem in Chemie (Original/NVFP4/FP8: 38/31/35), Engineering (52/49/55), Business (47/43/47) und Philosophie (64/61/66).

### Befund und Entscheidung

Das NVFP4 weicht rund neunmal so stark vom Original ab wie FP8 und verliert das messbar bei Wissensfragen (−2,2 Punkte gegen FP8) und bei Rechenaufgaben (−0,8 Punkte, typisch kleine Rechenpatzer). FP8 ist in keinem Test vom Original zu unterscheiden. Im langen Kontext (Auffinden, Abweichung über die Position) gibt es keinen Unterschied. Peuqui (04.11. abends): beim 27B auf FP8 konzentrieren, die anderen Fassungen löschen und aus den Profilen nehmen.

### Tempo mit einer und mit drei gleichzeitigen Anfragen (A/B/A/B, 19:40–20:15)

Anlass: Im Qualitätslauf (GSM8K, drei Anfragen parallel) lag FP8 je Anfrage gleichauf mit NVFP4 (53,6 gegen 51,5 tok/s auf 189 gleichen Fragen), obwohl NVFP4 einzeln ein Drittel schneller ist. Nachmessung `~/.cache/bench-scripts/ab_concurrency_27b_2026-11-04.sh` (Log `ab_concurrency_27b_2026-11-04.log`, Dateien `ab_concurrency_27b_2026-11-04/`), Arme N F N F auf den unveränderten Produktionseinträgen, je Arm Boot und Aufwärmen mit einem Dreierstapel (zählt nicht). Aufsätze: 12 feste deutsche Aufgaben ohne Denken, min_tokens = max_tokens = 384, also exakt 4 608 Token je Stufe (`concurrency_probe_2026-11-04.py`). GSM8K-30 mit Denken, max_tokens 4 096. Mehr tok/s ist besser; je Arm einzeln, die Arme 1/3 und 2/4 sind Wiederholungen.

| Messung | NVFP4 (N1 / N3) | FP8 (F2 / F4) | NVFP4 gegen FP8 |
|---|---|---|---|
| Aufsätze, eine Anfrage (tok/s = ms/Token) | 75,23 / 75,24 = 13,3 | 55,35 / 55,37 = 18,1 | +35,9 % |
| Aufsätze, drei parallel, gesamt (tok/s) | 126,92 / 126,95 | 120,58 / 120,58 | +5,3 % |
| Aufsätze, drei parallel, je Anfrage (tok/s) | 43,90 / 43,91 | 42,04 / 41,99 | +4,5 % |
| Steigerung von einer auf drei Anfragen (gesamt) | ×1,69 | ×2,18 | |
| Annahme je Runde (Aufsätze, eine / drei) | 2,385 / 2,366 | 2,381 / 2,354 | |
| GSM8K-30, eine Anfrage (tok/s) | 97,81 / 97,82 | 73,79 / 73,82 | +32,5 % |
| GSM8K-30, drei parallel, je Anfrage (tok/s) | 56,59 / 56,59 | 55,56 / 55,95 | +1,5 % |
| GSM8K-30, drei parallel, gesamt (tok/s) | 165,40 / 165,38 | 160,22 / 141,63 | (F4: eine Antwort lief bis 4 096 Token allein weiter) |

Befund: Einzeln ist NVFP4 ein Drittel schneller, mit drei gleichzeitigen Anfragen bleiben 1,5–5,3 %. Die Beobachtung aus dem Qualitätslauf („FP8 dann sogar schneller“) bestätigt sich nicht; sie war ungesteuert (andere Antwortlängen, max_tokens 16 384). Die Annahme je Runde ist bei beiden gleich, der Unterschied liegt also im Rechnen je Runde: Drei Anfragen mit MTP k=3 sind 12 Zeilen je Schritt; FP8 nutzt dort den Turing-Kern m16n8k8 für M 9–512, NVFP4 ab M 9 die Zweizeilen-Kachel (`QPN2 native M=9..16 two-row-tile`). Diese Zuordnung ist nicht per Profil belegt. Speicherspitze je RTX: NVFP4 47 895 MiB, FP8 46 173–46 183 MiB.


## 05.11.2026: GLM-Lader liest fehlende Randmodule nicht mehr (prod-v5e, Baum `1Cat-vLLM-v5e`, f0a168c29)

Anlass (Peuqui 04.11. 22:25): Jeder GLM-Boot lagerte 13–16 GB aus. Ursache: Die Stufen PP0–PP3 haben keinen `lm_head`, entpackten den MXFP8-Kopf ([154880, 4096]) aber trotzdem auf der CPU nach BF16 (≈ 6 GiB je Stufe) und verwarfen ihn; dazu lasen PP1–PP3 die Einbettung (1,2 GB) umsonst. Korrektur im allgemeinen Lader (`default_loader._missing_module_filter`, `direct_io.missing_module_filter`): Tensoren von Modulen, die eine Stufe als `PPMissingLayer` führt, werden vor dem Lesen übersprungen. Befund-Boot mit Mitschrift: STAND Nachtrag 04.11. 22:55, `~/.cache/bench-scripts/glm_load_memtrace_2026-11-04/`.

A/B/A/B 04.11. 23:15–00:46 (`ab_variant_2026-11-04.sh ppskip pp-skip glm 2026-11-04a T T P T P`, Log `~/.cache/bench-scripts/ab_ppskip_glm_2026-11-04a.log`, Daten `ab_ppskip_glm_2026-11-04a/`). T = Baum `1Cat-vLLM-pp-skip` (f0a168c29) mit Kopien der Produktions-Caches, P = Produktion prod-v5d; vor jedem Boot Seiten-Cache beider Checkpoints geräumt, Host-Speicher je Boot mit `load_memtrace.py`. T1 zählt nicht (erster Boot der Reihe).

| Messung | T2 / T4 (neu) | P3 / P5 (prod-v5d) | Änderung |
|---|---|---|---|
| Gewichte laden PP0 (s, weniger ist besser) | 192,6 / 192,3 | 263,1 / 258,6 | −26 % |
| Model loading PP0 gesamt (s, weniger ist besser) | 207,0 / 206,6 | 283,1 / 273,3 | −25 % |
| bereit nach (s, weniger ist besser) | 301 / 306 | 397 / 346 | −18 % |
| Swap-Spitze der Gruppe llama-swap beim Boot (GiB, weniger ist besser) | 5,00 / 4,68 | 14,94 / 10,66 | −62 % |
| Swap des Rechners: vorher → Spitze (GiB, weniger ist besser) | 2,45 → 7,39 / 2,45 → 7,07 | 2,45 → 17,39 / 2,46 → 13,06 | |
| Prefill 8 687 Token (s; tok/s, mehr ist besser) | 4,28 (2 029) / 4,25 (2 042) | 4,26 (2 041) / 4,40 (1 975) | gleich |
| Decode kurz (tok/s = ms/Token) | 41,82 = 23,9 / 41,82 = 23,9 | 41,81 = 23,9 / 41,80 = 23,9 | gleich |
| GSM8K-30: richtig; Decode (tok/s, aus dem Log); Annahme je Runde | 29; 61,85; 5,430 / 29; 61,87; 5,430 | 29; 61,87; 5,430 / 29; 61,84; 5,430 | gleich |
| Langer Kontext 516 196 Token: TTFT (s); ms/Schritt; tok/s (Log) | 244,3; 95,1; 47,7 / 244,2; 93,8; 34,3 | 244,2; 96,0; 38,1 / 244,0; 92,3; 33,8 | gleich (tok/s folgt der Annahme) |
| GPU-Speicherspitze je Karte 0/1/2/3/4 (MiB) | 48 139 / 30 746 / 47 517 / 30 502 / 30 748 (T4: Karte 2 47 519) | dasselbe | gleich |
| KV-Pool (Token) | 676 645 | 676 645 | gleich |
| Qualitätsfragen (8, je 1 500 Token), T1 gegen P3 | – | – | alle 8 Texte zeichengleich |

„Decode lang“ (zwei Einzelanfragen nach 8 687 Token) streut schon innerhalb eines Arms um bis zu ±13 % (T1: 64,46 und 49,93 tok/s) und trägt keinen Vergleich; T2/T4 59,63 und 49,90 / 55,11 und 46,91, P3/P5 59,72 und 55,49 / 53,34 und 49,82 tok/s.

Befund: Laden ein Viertel schneller, Boot-Swap um zwei Drittel kleiner, Tempo und Texte unverändert. Rest-Swap ~5 GiB: GLM liegt auch nach dem Laden knapp über MemoryHigh 16 GiB (offen). Umstellung 05.11. 00:47 (`install_prod_entry_2026-11-03.sh`, Sicherung `config.yaml.vor-prod-v5e-glm-2026-11-05`, Rücksprung `rollback_prod_v5e_glm_2026-11-05.sh` → v5d); Kontrolllauf `validate_v5e_glm_2026-11-05.log`.

## 05.11.2026: GLM mit Bildteil (prod-v5f, Baum `1Cat-vLLM-v5f`, d81d54535, `image:12`)

Anlass (Peuqui 05.11. 06:00 „Ich will, dass GLM funktioniert“): Der Bildteil ließ sich nicht starten. Sechs Commits auf prod-v5e (STAND Nachtrag 05.11. 07:45): Bildteil mit der Quantisierung des Checkpoints (MXFP8-Attention, W4A16-NVFP4-MLP über QPN8/QPN2), Türme nur auf PP0 (Port vllm#60238), V2-Encoder-Profilierung (vllm#47985), begrenzte Dummy-Video-Frame-Suche (vllm#48729), Lader überspringt fehlende Türme, Bildteil in 4096-Zeilen-Stücken (Aktivierung größtes Bild 1338 → 720 MiB). Eintrag zusätzlich `--limit-mm-per-prompt '{"image":12,"video":0}' --mm-processor-cache-gb 1`.

A/B/A/B 05.11. 07:48–09:17 (`ab_variant_2026-11-04.sh vision v5f glm 2026-11-05a T T P T P`, Log `~/.cache/bench-scripts/ab_vision_glm_2026-11-05a.log`, Daten `ab_vision_glm_2026-11-05a/`). T = Eintrag mit Bildteil auf v5f, P = Produktion prod-v5e (`image:0`); vor jedem Boot Seiten-Cache beider Checkpoints geräumt, Host-Speicher je Boot mitgeschrieben. T1 zählt nicht (erster Boot, Download und Gewichtsvergleich liefen parallel).

| Messung | T2 / T4 (mit Bildteil) | P3 / P5 (prod-v5e) | Änderung |
|---|---|---|---|
| bereit nach (s, weniger ist besser) | 317 / 311 | 307 / 290 | +3…+9 % |
| Model loading PP0 (s, weniger ist besser) | 218,7 / 220,6 | 205,3 / 206,3 | +7 % (Druck an MemoryHigh, s. u.) |
| init engine (s, weniger ist besser) | 36,0 / 26,3 | 32,2 / 23,0 | +3,5 s (Encoder-Profilierung 3,6 s) |
| Swap-Spitze der Gruppe llama-swap (GiB, weniger ist besser) | 5,36 / 5,53 | 5,59 / 4,44 | gleich |
| Prefill 8 687 Token (s; tok/s, mehr ist besser) | 4,27 (2 032) / 4,27 (2 035) | 4,29 (2 026) / 4,17 (2 081) | gleich |
| Decode kurz (tok/s = ms/Token) | 41,81 = 23,9 / 41,81 = 23,9 | 41,82 = 23,9 / 41,81 = 23,9 | gleich |
| GSM8K-30: richtig; Decode (tok/s, aus dem Log); Annahme je Runde | 29; 61,69; 5,423 / 29; 61,74; 5,423 | 29; 61,78; 5,430 / 29; 61,84; 5,430 | gleich |
| Langer Kontext 516 196 Token: TTFT (s); ms/Schritt; tok/s (Log) | 245,6; 95,9; 42,5 / 245,4; 95,8; 42,9 | 244,4; 95,5; 44,9 / 244,6; 94,0; 31,0 | gleich (tok/s folgt der Annahme) |
| GPU-Speicherspitze je Karte 0/1/2/3/4 (MiB) | 48 313 / 30 646 / 46 997 / 30 502 / 30 828 | 48 139 / 30 746 / 47 517 / 30 502 / 30 748 | Karte 0 +174 |
| KV je Stufe (GiB) / KV-Pool (Token) | 1,85 / 2,78 / 2,77 / 2,78 / 3,51; 578 061 | 2,35 / 2,78 / 2,77 / 2,78 / 3,51; 676 645 | PP0 −0,50, Pool ≥ 524 288 |
| Qualitätsfragen (8, je 1 500 Token), T1 gegen P3 | – | – | alle 8 tokengleich |

Bootzeit: T erreicht MemoryHigh (16 GiB) schon beim Gewichteladen (Grenzereignisse im Ladefenster T 669 / 1 180 gegen P 0 / 610, Lesen 850 gegen 900–912 MB/s); der Seiten-Cache, den der vorige Arm in der Gruppe lässt, schwankt 0,9–2,7 GiB und überlagert das. Mit angehobener Grenze entfällt dieser Teil. Bilder (Testläufe c/d, gleicher Code): erstes Token 2,8–4,6 s bei ~3 662 Bild-Token, größtes Bild im Encoder 3,6 s; Beschreibungen händisch geprüft (STAND).

Umstellung 05.11. 09:20 (`install_prod_v5f_glm_2026-11-05.sh`, Sicherung `config.yaml.vor-prod-v5f-glm-2026-11-05`, Caches `*-glm-prod-v5f-2026-11-05`, Rücksprung `rollback_prod_v5f_glm_2026-11-05.sh` → v5e ohne Bildteil); Kontrolllauf `validate_v5f_glm_2026-11-05.log`.


## 05.11.2026: GLM mit geteilter Einbettung (prod-v5g, Baum `1Cat-vLLM-v5g`, 1f17e135f)

Anlass (Peuqui 05.11. 10:00 „nimm dir den doppelten RAM-Verbrauch vor“): Der UVA-Offloader pinnte jede ausgelagerte Tabelle mit `Tensor.pin_memory()`, das über den Caching-Host-Allocator auf die nächste Zweierpotenz aufrundet; GLM lagert die BF16-Einbettung (1,18 GiB) auf PP0 und ihre DFlash-Kopie auf PP4 aus, jede belegte 2,00 GiB Shmem, zusammen 4,0 GiB für eine Tabelle. 1f17e135f (Zweig `glm-vision-pp`, eingefroren als `prod-v5g`): genau bemessene memfd-Abbildung mit `cudaHostRegister`, Einbettungstabellen gleichen Namens, gleicher Form und gleichen Rangs teilen sich die Abbildung über den torch.distributed-Store (nur der Erzeuger kopiert die Werte).

A/B/A/B 05.11. 10:32–12:00 (`ab_variant_2026-11-04.sh shared v5g glm 2026-11-05b T T P T P`, Log `~/.cache/bench-scripts/ab_shared_glm_2026-11-05b.log`, Daten `ab_shared_glm_2026-11-05b/`). T = Eintrag auf v5g, P = Produktion prod-v5f (Bildteil, `image:12`); Kommandozeile gleich, vor jedem Boot Seiten-Cache beider Checkpoints geräumt, Host-Speicher je Boot mitgeschrieben. T1 zählt nicht.

| Messung | T2 / T4 (geteilte Einbettung) | P3 / P5 (prod-v5f) | Änderung |
|---|---|---|---|
| bereit nach (s, weniger ist besser) | 318 / 280 | 322 / 315 | −1…−11 % |
| Model loading PP0 (s, weniger ist besser) | 207,1 / 202,9 | 211,0 / 211,2 | −2…−4 % |
| init engine (s, weniger ist besser) | 35,5 / 23,2 | 37,4 / 37,7 | bis −14 s |
| Shmem-Spitze der Gruppe llama-swap (GiB, weniger ist besser) | 1,29 / 1,30 | 4,12 / 4,12 | −2,8 GiB |
| Swap-Spitze der Gruppe (GiB, weniger ist besser) | 3,76 / 1,06 | 4,70 / 5,00 | −1,0…−3,9 GiB |
| MemoryHigh-Ereignisse im Boot (weniger ist besser) | 1 845 / 1 059 | 3 012 / 2 476 | −40 % |
| Prefill 8 687 Token, Median aus drei Läufen (s; tok/s, mehr ist besser) | 4,18 (2 078) / 4,18 (2 077) | 4,29 (2 026) / 4,27 (2 035) | −2,4 % Zeit, nur in den ersten Läufen nach dem Boot |
| Prefill, Läufe 1 / 2 / 3 nach dem Boot (s, weniger ist besser) | 4,18 / 4,25 / 4,16 und 4,18 / 4,24 / 4,17 | 4,32 / 4,29 / 4,17 und 4,27 / 4,28 / 4,17 | dritter Lauf gleich |
| Decode kurz (tok/s = ms/Token) | 41,79 = 23,9 / 41,78 = 23,9 | 41,58 = 24,1 / 41,61 = 24,0 | gleich (+0,5 %) |
| GSM8K-30: richtig; Decode (tok/s, aus dem Log); Annahme je Runde | 29; 61,73; 5,423 / 29; 61,77; 5,423 | 29; 61,74; 5,423 / 29; 61,67; 5,423 | gleich |
| Langer Kontext 516 196 Token: TTFT (s); ms/Schritt; tok/s (Log) | 245,4; 94,8; 44,3 / 245,7; 94,6; 41,0 | 245,7; 95,4; 45,5 / 245,9; 94,2; 49,8 | gleich (tok/s folgt der Annahme) |
| GPU-Speicherspitze je Karte 0/1/2/3/4 (MiB) | 48 311 / 30 646 / 47 015 / 30 502 / 30 848 | 48 313 / 30 646 / 46 999 / 30 502 / 30 828 | ±20 |
| KV je Stufe (GiB) / KV-Pool (Token, mehr ist besser) | 1,85 / 2,78 / 2,77 / 2,78 / 3,51; 582 542 | 1,85 / 2,78 / 2,77 / 2,78 / 3,51; 578 061 | +4 481 Token |
| Qualitätsfragen (8, je 1 500 Token), T1 gegen P3 | – | – | alle 8 zeichengleich |

Der Seiten-Cache, den der vorige Arm in der Gruppe lässt (0,9–2,7 GiB beim Bootbeginn), überlagert Swap und Bootzeit weiter; der Abstand T gegen P ist trotzdem in jedem Paar da. Der Prefill-Median ist bei T niedriger, im eingeschwungenen Zustand aber gleich: Der dritte Lauf liegt in allen fünf Armen bei 4,16–4,17 s, langsamer sind nur die ersten beiden Läufe nach dem Boot, bei P mehr als bei T. Vermutlich holen die ersten Anfragen ausgelagerte Seiten zurück (nicht geprüft); kein Rechentempo-Gewinn.

Umstellung 05.11. 12:01 (`install_prod_v5g_glm_2026-11-05.sh`, Sicherung `config.yaml.vor-prod-v5g-glm-2026-11-05`, Caches `*-glm-prod-v5g-2026-11-05`, Rücksprung `rollback_prod_v5g_glm_2026-11-05.sh` → v5f). Kontrolllauf `validate_v5g_glm_2026-11-05.log` (12:02–12:29, Skript `validate_prod_v5f_2026-11-05_run.sh` mit `VALIDATE_TREE=v5g`) bestanden: bereit 297 s, Prefill 4,48 / 4,37 / 4,18 s (Median 1 989 tok/s; wieder nur die ersten Läufe langsamer), Decode kurz 41,81 tok/s (23,9 ms/Token), Präfix-Cache 55 296 von 62 372 Token (erstes Token 29,1 → 4,4 s), Robustheit 5/5, 8 Qualitätstexte = A/B-T1, GSM8K 29/30 (Annahme 5,423), Langkontext 516 196 Token 96,0 ms/Schritt, GPU-Spitzen 48 311 / 30 646 / 47 015 / 30 502 / 30 848 MiB, KV-Pool 582 542 Token. Bildfälle (7, `reasoning_effort` max, 4 000 Token): Beschreibungen von Hand gelesen, inhaltlich richtig; der handschriftliche Medikationsplan las alle Zeilen richtig, kreiste dann aber bis zur Grenze um „1A Ph“ (Hersteller 1A Pharma) und gab keine Antwort (im v5f-Lauf 2 183 Token mit Antwort, in Testlauf f 2 468). Der gedruckte Medikationsplan läuft mit max in jedem Lauf in die Grenze; lange Prompts sind über Boots nicht bitgleich (Altbefund).

## 05.11.2026: 1Cat main b2b6b3bb9 nachgezogen (`fork-main-v6`, Baum `1Cat-vLLM-main-v6`, 33a070e99)

`fork-main-v6` = glm-vision-pp 49be961c1 (= prod-v5g + Stückelungstest) + Merge von 1Cat main b2b6b3bb9 (43 Commits seit 6a143197e, davon 17 unsere als Squash) + zwei Nahtstellen-Commits; nativ neu gebaut (`build_v6merge_2026-11-05.sh`, FA2 mit dem fünften V100-Patch von #1298). Einzelheiten STAND Nachtrag 05.11. 14:50. A/B-Kette `v6merge_ab_chain_2026-11-05.log` (je T T P T P, T = Eintrag auf v6, P = installierte Produktion, Seiten-Cache vor jedem Boot geräumt, Speicherspur, T1 zählt nicht, Texte T1 gegen P3).

**GLM** (`ab_v6_glm_2026-11-05a.log`, 14:37–16:03, P = prod-v5g):

| Messung | T2 / T4 (v6) | P3 / P5 (v5g) | Änderung |
|---|---|---|---|
| bereit nach (s, weniger ist besser) | 277 / 265 | 283 / 273 | gleich |
| Model loading PP0 (s, weniger ist besser) | 206,9 / 202,7 | 203,9 / 201,7 | gleich |
| init engine (s, weniger ist besser) | 22,7 / 22,1 | 22,5 / 22,4 | gleich |
| Shmem / Swap-Spitze der Gruppe (GiB, weniger ist besser) | 1,29 / 1,29; 0,83 / 0,12 | 1,29 / 1,29; 0,87 / 0,58 | gleich |
| Prefill 8 687 Token, Median aus drei (s; tok/s, mehr ist besser) | 4,23 (2 054) / 4,17 (2 085) | 4,23 (2 056) / 4,18 (2 080) | gleich |
| Decode kurz (tok/s = ms/Token) | 41,81 = 23,9 / 41,81 = 23,9 | 41,80 = 23,9 / 41,81 = 23,9 | gleich |
| GSM8K-30: richtig; Annahme je Runde | 29; 5,423 / 29; 5,423 | 29; 5,423 / 29; 5,423 | gleich |
| Langer Kontext 516 196 Token: TTFT (s); ms/Schritt | 245,9; 94,8 / 245,7; 94,8 | 245,6; 92,6 / 245,6; 95,9 | gleich |
| GPU-Speicherspitze je Karte 0/1/2/3/4 (MiB) | 48 311 / 30 646 / 47 015 / 30 502 / 30 848 | dieselben | gleich |
| KV-Pool (Token, mehr ist besser) | 582 542 | 582 542 | gleich |
| Qualitätsfragen (8, je 1 500 Token), T1 gegen P3 | – | – | alle 8 zeichengleich |

**DeepSeek-V4** (`ab_v6_dsv4_2026-11-05a.log`, 16:03–17:10, P = prod-v5d):

| Messung | T2 / T4 (v6) | P3 / P5 (v5d) | Änderung |
|---|---|---|---|
| bereit nach (s, weniger ist besser) | 267 / 270 | 267 / 262 | gleich |
| Model loading PP0 (s, weniger ist besser) | 198,5 / 198,4 | 196,2 / 193,8 | gleich |
| Swap-Spitze der Gruppe (GiB, weniger ist besser) | 0,12 / 0,12 | 0,12 / 0,12 | gleich |
| Prefill 8 921 Token, Median aus drei (s; tok/s, mehr ist besser) | 2,28 (3 909) / 2,29 (3 898) | 2,28 (3 905) / 2,29 (3 901) | gleich |
| Decode kurz, Läufe 1 / 2 / 3 (tok/s, mehr ist besser) | 51,67 / 57,53 / 55,90 und 51,75 / 57,61 / 56,05 | 51,69 / 57,52 / 55,88 und 57,50 / 57,51 / 55,87 | gleich (Median P5 57,50 durch den ersten Lauf) |
| GSM8K-30: richtig; Decode (tok/s, aus dem Log); Annahme je Runde | 29; 69,35; 4,103 / 29; 69,32; 4,103 | 29; 69,35; 4,103 / 29; 69,34; 4,103 | gleich |
| Langer Kontext 486 316 Token: TTFT (s); ms/Schritt | 146,5; 69,2 / 146,7; 69,7 | 146,3; 68,9 / 146,4; 68,9 | gleich (+0,4 % in T4, s. u.) |
| GPU-Speicherspitze je Karte 0/1/2/3/4 (MiB) | 39 885 / 30 778 / 47 089 / 30 818 / 30 818; T4 Karte 0 42 583 | 39 885 / 30 778 / 47 089 / 30 818 / 30 818 | gleich |
| KV-Pool (Token, mehr ist besser) | 509 292 | 509 292 | gleich |
| Qualitätsfragen (8), T1 gegen P3 | – | – | alle 8 zeichengleich |

Karte 0 in T4: Um 16:52:10 lud der GPU-Worker der STT-Suite für eine Diktat-Anfrage (`device=auto`, Mundwerk) Parakeet auf Karte 0 (3 516 MiB, `docker logs stt-suite`); `memory.used` zählt alle Prozesse der Karte. Kein v6-Effekt; die Langkontext-Probe von T4 lief danach mit dem Fremdprozess auf der Karte.

**Qwen3.8-27B-FP8-RTX** (`ab_v6_fp8rtx_2026-11-05a.log` 17:11–18:48 T T P T P, dazu `ab_v6_fp8rtx_2026-11-05b.log` 18:51–20:08 T P T P; P = prod-v5d):

| Messung | T (v6): a-T2 / a-T4 / b-T1 / b-T3 | P (v5d): a-P3 / a-P5 / b-P2 / b-P4 | Änderung |
|---|---|---|---|
| bereit nach (s, weniger ist besser) | 110 / 110 / 112 / 110 | 109 / 112 / 109 / 110 | gleich |
| Prefill 8 490 Token, Median aus drei (s; weniger ist besser) | 5,57 / **6,83** / 5,55 / 5,57 | 5,56 / 5,55 / 5,56 / 5,55 | gleich bis auf a-T4 (+23 %) |
| Decode kurz (tok/s = ms/Token) | 54,74 / 54,74 / 54,73 / 54,74 = 18,3 | 54,68 / 54,67 / 54,67 / 54,67 = 18,3 | gleich |
| GSM8K-30: richtig; Annahme je Runde | 26; 3,296 in allen | 26; 3,296 in allen | gleich |
| Langer Kontext 259 552 Token: TTFT (s); ms/Schritt | 287,1; 68,4 / **317,6**; 68,3 / 287,3; 68,6 / 288,8; 69,2 | 287,1; 68,7 / 287,1; 68,5 / 287,1; 68,6 / 289,2; 68,7 | gleich bis auf a-T4 (TTFT +11 %) |
| GPU-Speicherspitze Karte 0 / 2 (MiB) | 46 911 / 46 911 | 46 925 / 46 925 | −14 |
| KV-Pool (Token) | 876 615 | 876 615 | gleich |
| Qualitätsfragen (8), T1 gegen P3 und T1 gegen P2 | – | – | alle 8 zeichengleich |

a-T4 lief über den ganzen Arm langsamer im Prefill (alle drei Läufe 6,83–6,85 s, Langkontext-TTFT +11…13 %), Decode gleich; Takt, Temperatur, Leistung und CPU-Last unauffällig, Routen im Journal gleich, keine STT-Last auf den Karten 0/2. In früheren 27B-FP8-Reihen nie gesehen. Ab Reihe b schreibt `pcie-log-0511` die PCIe-Linkgeneration der Karten 0/2 mit (b: unter Last durchgehend Gen 3 x4). Das 27B bleibt deshalb vorerst auf v5d; kurze Bootreihe T/P `ab_v6_fp8rtx_2026-11-05c.log`.

**Umstellung 05.11. 20:09–21:03** (`make_prod_v6_2026-11-05.sh`: Baum `1Cat-vLLM-v6`, Zweig `prod-v6` = 33a070e99, Tag `verified-2026-11-05-prod-v6`; `chain_v6_2026-11-05.sh glm dsv4 k7`: Eintrag aus dem A/B-T-Eintrag, Caches = Kopien der T-Caches als `*-<key>-prod-v6-2026-11-05`, Sicherungen `config.yaml.vor-prod-v6-<key>-2026-11-05`; Rücksprung je Eintrag `rollback_prod_v6_2026-11-05.sh <key>`). Kontrollläufe `validate_v6_{glm,dsv4,k7}_2026-11-05.log` bestanden:
- GLM: bereit 293 s, Prefill 4,18 s (2 080 tok/s), Decode kurz 41,81 tok/s, Präfix-Cache 55 296 von 62 372 Token (29,2 → 4,5 s), Robustheit 5/5, 8 Texte = A/B-T1, GSM8K 29/30 (61,84 tok/s, Annahme 5,423), 516k 94,7 ms/Schritt, 7 Bildfälle (Handschrift-Plan diesmal mit Antwort, gedruckter Plan wie immer bis zur Grenze im Denken). Karte 3 +1,9 GiB: STT-Worker (Whisper, 2 100 MiB) während des Laufs.
- DeepSeek: bereit 263 s, Prefill 2,28 s (3 918 tok/s), Decode kurz 55,88 tok/s, Präfix-Cache 66 560 von 66 761 Token (14,1 → 0,6 s), Robustheit 5/5, 8 Texte = A/B-T1, GSM8K 29/30 (Annahme 4,103), 486k 69,1 ms/Schritt, GPU-Spitzen wie im A/B.
- K7 (kein A/B, Kontrolllauf gegen den v5d-Kontrolllauf vom 03.11.): Prefill 2,29 gegen 2,29 s, Decode kurz 52,59 gegen 52,58 tok/s, GSM8K 29 gegen 29 (68,82 gegen 68,21 tok/s, Annahme 4,449), 303k 69,7 gegen 69,7 ms/Schritt, 8 Texte gleich.

**27B-Ausreißer, Nachmessung 21:03–21:47** (nur Boot + Client, `AB_ONLY_CLIENT`): Reihe c `ab_v6_fp8rtx_2026-11-05c.log` T P T P T P T P: Prefill T 5,54 / **6,83** / 5,54 / 5,55 s, P 5,55 / 5,55 / 5,55 / 5,54 s; Reihe d `ab_v6_fp8rtx_2026-11-05d.log` sechs T-Boots, alle 5,55 s. Der langsame Boot c-T3 trifft auf die Hundertstel den Wert von a-T4 (6,83–6,85 s je Lauf), also ein fester zweiter Zustand, gewählt beim Boot. PCIe der Karten 0/2 unter Last in jeder Probe Gen 3 x4 (`pcie-link.csv`), Initialisierung, Allreduce-Backends (`HOST_REDUCE`, `PYNCCL`) und Überlappungs-Meldung gleich. Bilanz v6 2 von 15 Boots langsam, v5d 0 von 8 (mit den älteren v5b/v5d-Läufen etwa 0 von 16). Ursache offen; das 27B bleibt auf v5d. Thread-Kern-Mitschnitt `ab_v6_fp8rtx_2026-11-05d/threads.csv` nur aus normalen Boots (kein Vergleich möglich).

**27B-Ausreißer, Ursachensuche 22:10–23:10** (Peuqui 22:10: „dem sollten wir nachgehen … alle Modelle in der neuesten Version“):
- nsys je Boot (`q27_slowboot_hunt_2026-11-05.log`, Aufnahmen `~/.cache/nsys-runs/q27-v6-hunt-{1,2}-1105/`): Lauf 1 langsam (8 490 Token 7,17 s unter nsys, 30k-Aufwärmen 23,9 s), Lauf 2 schnell (5,70 s; 19,7 s). Vergleich je Karte (`scratchpad/tools/nsys_compare.py`): Kernelzeit gleich (4 568 gegen 4 577 ms je Karte), aber alle Kopien langsamer: Host-Reduce-Kopier-Engine H2D/D2H je 10 920 MiB in 4 067 / 4 047 ms (2,82 GB/s) gegen 5 452 / 5 232 ms (2,10 GB/s), Gerät→Gerät 143 gegen 82 GB/s. Gleiche Streams, gleiche Stückgrößen (512 KB), gleiche Gleichzeitigkeit beider Richtungen (~80 %).
- Ausgeschlossen: PCIe (Gen 3 x4 unter Last, Replays 0 auf allen Karten), Seitenlage des `/dev/shm`-Puffers und Kopiermuster (`hostreg_dma_probe_2026-11-05.py`: 16 frische Prozesse mit großen Kopien je 3,31 GB/s, 12 mit 512-KB-Stücken in beiden Richtungen je 5,53 GB/s = 2,77 je Richtung, kein zweiter Zustand), Host-Reduce-Code (zwischen v5d und v6 gleich; tmpfs ohne große Seiten, IOMMU aktiv).
- v5d-Gegenprobe `ab_v6_fp8rtx_2026-11-05e.log`: 12 Boots alle 5,53–5,55 s. Bilanz v6 3 von 17 langsam, v5d 0 von 20 (Zufall ≈ 2 %) → der Zustand hängt am v6-Stand. Bisektion: 16 Boots auf v5g (unsere Linie ohne main-Merge), `ab_v5gq_fp8rtx_2026-11-05f.log`.
- Bisektion 23:12–23:52 `ab_v5gq_fp8rtx_2026-11-05f.log`: 16 Boots auf v5g (unsere Linie, ohne main-Merge) alle 5,54–5,56 s → Ursache im main-Merge. In den nsys-Aufnahmen trifft die Verlangsamung nur die Host-Reduce-Ströme (Stream 33 H2D 3 721 → 5 100 ms, Stream 145 D2H 4 047 → 5 232 ms), gewöhnliche H2D aus dem PyTorch-Pinned-Speicher auf dem Rechenstrom kaum (345 → 352 ms); NCCL-Allgather gleich (42 Aufrufe, 29 gegen 30 ms).
- Versuch `hostreduce-sequential-open` 531806ca6 (lokal, nicht gepusht: Rang 0 öffnet und pinnt den `/dev/shm`-Puffer allein, dann Rang 1), `ab_v6_fp8rtx_2026-11-05g.log` 00:05–00:41: wieder 1 von 16 langsam (T5 6,83 s) → Wettlauf der Ränge beim Anlegen widerlegt. Bilanz v6 4 von 33, v5g 0 von 16, v5d 0 von 20. Nächste Schritte: v6-Python mit v5g-Bibliotheken (nativ gegen Python trennen), dann main-Commits einzeln; Durchsatz des Puffers direkt nach dem Öffnen im Worker messen (Diagnose), um zu sehen, ob der Zustand beim Öffnen schon feststeht.
- 06.11. 02:44–03:34: Tauschversuch v6-Python mit v5g-Bibliotheken (`1Cat-vLLM-v6py5gso`) nicht verwertbar (`host_reduce_open` auf Rang 1: `CUDA error: invalid argument`, Bibliotheken und Python passen nicht zusammen). Neuer Verdacht: Im langsamen Zustand wird auch die Gerät→Gerät-Kopie des Rechenstroms langsamer → Streams teilen sich eine Hardware-Warteschlange (CUDA-Standard 8, `CUDA_DEVICE_MAX_CONNECTIONS`; je Kontext 590 Streams). Reihe `ab_v6cmc_fp8rtx_2026-11-06b.log` (v6-Eintrag + `CUDA_DEVICE_MAX_CONNECTIONS=32`): **16 von 16 schnell**, Prefill einheitlich 5,52–5,53 s (normale v6-Boots 5,54–5,56 s), Decode 54,73–54,75 tok/s. Zweite Reihe `…2026-11-06c.log` zur Absicherung.
- Zweite Reihe `ab_v6cmc_fp8rtx_2026-11-06c.log` (03:35–04:21, wieder `CUDA_DEVICE_MAX_CONNECTIONS=32`): T11 langsam (6,83 s), sonst 5,52–5,54 s → Hardware-Warteschlangen als Ursache widerlegt (allenfalls seltener: 1 von 32 gegen 4 von 33). Bilanz über alle v6-Varianten 6 von 81 langsam (≈ 7 %), v5g + v5d 0 von 36 (Zufall bei 7 % ≈ 7 %, mit den älteren v5b/v5d-Boots ≈ 2 %). Weitere v5d-Reihe `ab_v6_fp8rtx_2026-11-06d.log` (16 Boots).
- v5d-Reihe `ab_v6_fp8rtx_2026-11-06d.log` (04:23–05:07): 16 von 16 schnell (5,54–5,55 s). **Endbilanz der Nacht: v6 6 von 81 langsam (≈ 7,4 %, unabhängig von sequenziellem Öffnen und 32 Hardware-Warteschlangen), v5g + v5d 0 von 52** (Zufall ≈ 2 %) → Ursache im main-Merge, Mechanismus: nur die Host-Reduce-Kopien über den `/dev/shm`-Puffer laufen ~25 % langsamer, Kerne gleich. Das 27B bleibt auf v5d.
- 06.11. ~06:00: Öffnungsprobe ohne Modell (`hostreduce_open_probe_2026-11-06.py`, Log `hostreduce_open_probe_v6_2026-11-06.log`): 40 frische Prozesspaare mit der Umgebung des v6-Eintrags öffnen ohne Modell je Rang zwei Host-Reduce-Kanäle (den der TP-Gruppe und einen zusätzlichen) und messen je Kanal 20 Austausche à 10 MiB, 160 Werte 2,45–2,53 GB/s je Richtung (mehr ist besser), kein zweiter Zustand → der langsame Zustand entsteht erst im vollen Boot.
- 06.11. 06:43–07:30, Reihe `ab_v6_fp8rtx_2026-11-06e.log` (Zweig `q27-hostreduce-probe` 1f9fbd3bc im Baum `1Cat-vLLM-main-v6`: Durchsatzprobe des Kanals direkt nach dem Öffnen und nach der Graph-Aufnahme, je Rang geloggt; Auswertung `hostreduce_probe_summary_2026-11-06.py`): **16 von 16 Boots schnell**, Prefill 8 490 Token 5,54–5,55 s (1 530–1 534 tok/s, weniger Zeit ist besser), Probe beim Öffnen 2,48–2,53 GB/s, nach der Aufnahme 2,49–2,53 GB/s (mehr ist besser). Bei 7,4 % Ausreißerquote ist 0 von 16 mit ≈ 29 % Zufall, also noch kein Befund; denkbar ist aber, dass die Probe den Zustand verhindert, weil sie den Kopier-Stream des Kanals zum ersten Mal in ruhiger Lage benutzt (ohne Probe geschieht das erst im Profil- bzw. Aufwärmlauf, neben den anderen Strömen). Nächste Reihe: nur die Probe nach der Aufnahme.
- 06.11. 07:35–08:01, Reihe `ab_v6_fp8rtx_2026-11-06f.log` (e9a4266d5: nur noch die Probe nach der Graph-Aufnahme, der Kopier-Stream wird wie ohne Diagnose erst im Profillauf zum ersten Mal benutzt): 10 von 10 schnell (5,53–5,55 s; Probe 2,44–2,54 GB/s), nach Arm 10 an der Armgrenze angehalten (`stop_at_arm_2026-10-31.sh`, findet das A/B-Skript jetzt über sein Log). Grund: **Der Mini hat am 06.11. um 05:31 planmäßig neu gestartet.** Alle sechs langsamen Boots lagen bei 36–47 h Laufzeit (Neustart Mi 04.11. 05:30), beide Probe-Reihen auf frischem System; Fragmentierungsprotokoll seitdem in `buddyinfo_2026-11-06.csv` (alle 30 s, Dienst `buddyinfo-log`).
- 06.11. 08:02–08:03, Zerstückelungstest `fragment_dma_test_2026-11-06a.log` (Hypothese: Alle Karten hängen hinter einer übersetzenden IOMMU, Typ DMA-FQ; verstreute Seiten des `/dev/shm`-Puffers bräuchten je 4 KiB einen IOMMU-Eintrag): `hostreg_dma_probe_2026-11-05.py` im Kopiermodus des Host-Reduce (512-KB-Stücke, beide Richtungen zugleich), Datei vor dem Pinnen der Reihe nach gefüllt, je 6 Läufe Kontrolle / zerstückelt / Kontrolle. Zerstückelt: `fragment_memory_2026-11-06.py 8` hält jede zweite Seite von 8 GiB, Normal-Zone danach 1 043 537 freie Einzelseiten (vorher 173 579). **Alle 18 Läufe 5,53 GB/s je Rang (beide Richtungen zusammen, mehr ist besser) → IOMMU und Seitenlage widerlegt.** Seit dem Neustart 26 v6-Boots ohne Ausreißer (Zufall bei 7,4 % ≈ 13 %), alle mit Probe. Nächste Reihe g: v6 ohne jede Probe (Baum zurück auf `fork-main-v6` e3ebb36fb, der Stand der Ausreißer; Diagnosezweig `q27-hostreduce-probe` im Fork gesichert).
- 06.11. 08:05–09:11, Reihe `ab_v6_fp8rtx_2026-11-06g.log` (Baum `1Cat-vLLM-main-v6` auf `fork-main-v6` e3ebb36fb, genau der Stand der Ausreißer, ohne jede Probe): **24 von 24 schnell** (Prefill 8 490 Token 5,53–5,55 s, 1 529–1 534 tok/s, weniger Zeit ist besser). **Seit dem Neustart 50 von 50 v6-Boots schnell** (16 mit beiden Proben, 10 mit der Probe nach der Aufnahme, 24 ohne); bei 7,4 % wäre das ≈ 2 % Zufall → der langsame Zustand hängt am Systemzustand nach langer Laufzeit (alle sechs bei 36–47 h), nicht an der Probe; anfällig ist nur v6 (v5g/v5d 0 von 52 in derselben Zeit).
- 06.11. 09:12–09:13, IOVA-Löcher `iova_holes_dma_test_2026-11-06a.log` (`hostreg_dma_probe_2026-11-05.py` mit neuem Schalter `PROBE_IOVA_HOLES`: je Prozess 20 000 Einzelseiten bei CUDA registriert und jede zweite wieder freigegeben, bevor der Puffer gepinnt wird): Kontrolle / Löcher / Kontrolle je 6 Läufe, alle 5,53 GB/s je Rang (mehr ist besser) → zerklüfteter IOVA-Raum widerlegt, soweit er sich so erzeugen lässt. Weiter eingrenzbar erst wieder bei hoher Laufzeit (ab Sa 07.11. abends ≈ 36 h, nächster Neustart Mo 09.11. 05:30); dafür protokolliert der Dienst `buddyinfo-log` ab 09:13 alle 30 s Fragmentierung, MemAvailable, Shmem, Swap und `/dev/shm` (`buddyinfo_2026-11-06.csv`; der Teil davor ohne Speicherspalten in `buddyinfo_2026-11-06a.csv`). Plan bei hoher Laufzeit: v6 mit dem Diagnosezweig (beide Proben) im Wechsel mit v5d, je langsamem Boot die Proben und den Systemzustand lesen. Das 27B bleibt auf v5d (in der schnellen Lage ist v6 gleich schnell, ein Wechsel brächte nichts).

## 06.11.2026: GLM-mHC-Prenorm auf Tensorkernen (prod-v6a, Baum `1Cat-vLLM-v6a`, 0c5cbfe9b)

Anlass: GLM-Hebelliste vom 05.11. (STAND Nachtrag 05.11. 22:30), Punkt 4 „mHC-Prenorm auf Turing 1,6× langsamer“. Befund: kein Registerdeckel (der Kern `_sm70_mhc_prenorm_staging_kernel` nutzt auf sm_75 26–59 Register, Stack 0), sondern der Aufbau: Gitter Token × 24 Ausgabespalten × Splits, „Token zuerst“, die Eingabe (512 × 16 384 fp16 = 16 MiB je Chunk, L2 6 MiB) wird je Spalte neu gelesen (≈ 400 MB je Aufruf ≈ 0,64 ms auf der RTX). DeepSeek-V4 nutzt seit 5a11342ea (23.10.) für dieselbe Form (4 × 4096, 24 Mischungen) den Tensorkern-Weg `mhc_prenorm_tensor_cores` (Mikrobench `~/.cache/bench-scripts/mhc/choice_gpu{0,1}.log`: 508 Token RTX 427,6 → 60,4 µs, V100 463,9 → 56,8 µs; Fehler gegen fp64 kleiner, 5,45·10⁻⁹ statt 9,10·10⁻⁹). GLM erreicht mHC über die CustomOps `MHCPreOp`/`MHCFusedPostPreOp`, die `tensor_cores` nie an die Kerne weitergaben, und sein Eintrag hatte keinen `--kernel-config`. Änderung 0c5cbfe9b (Zweig `glm-mhc-tensor-cores` auf `fork-main-v6`): die Ops entscheiden den Weg einmal für ihre Karte aus `kernel_config.use_triton_sm7x_tensor_cores()`; Test `tests/kernels/test_mhc_prenorm_tensor_cores.py` (9 grün auf RTX und V100, neuer Fall vergleicht beide Wege bitgenau mit den Kernfunktionen). Der Schalter stellt bei GLM zusätzlich auf den V100-Stufen den Prefill-Index-Scorer auf Triton mit Tensorkernen (RTX-Stufen bleiben beim fusionierten SM75-Scorer; Tests `test_deepseek_v4_sm70_indexer.py` mit 32 Köpfen grün); im Decode ändert er nichts (keine Decode-Indexer-Meldung, 8 Zeilen unter der Schwelle 16 des mHC-Wegs).

A/B/A/B 06.11. 09:28–11:13 (`.run_ab_v6merge_2026-11-05.sh mhctc main-v6 glm 2026-11-06a T T P T P`, Log `~/.cache/bench-scripts/ab_mhctc_glm_2026-11-06a.log`): T = Produktionseintrag + `--kernel-config '{"triton_sm7x_tensor_cores":true}'` auf dem Baum `1Cat-vLLM-main-v6` (Eintrag `mhctc_entry_glm_2026-10-31.yaml`, Caches als Kopie der Produktion), P = Produktion prod-v6; Seiten-Cache vor jedem Boot geräumt, Speicherspur. Nachweis im T-Cache: `_mhc_prenorm_tensor_core_kernel` neu für sm_70 und sm_75, je 32 `mma.sync` (im Produktions-Cache nicht vorhanden). T1 zählt nicht (Compile-Wechsel).

| Messung | T2 / T4 (mHC-Tensorkerne) | P3 / P5 (prod-v6) | Änderung |
|---|---|---|---|
| Prefill 8 687 Token, Median aus drei (s; tok/s, mehr ist besser) | 3,87 (2 242) / 3,85 (2 254) | 4,18 (2 080) / 4,21 (2 061) | −7,8 % Zeit |
| TTFT 169 693 Token (s, weniger ist besser) | 72,4 / 72,3 | 77,5 / 77,6 | −6,8 % |
| TTFT 283 230 Token (s) | 122,9 / 122,3 | 131,2 / 131,3 | −6,6 % |
| TTFT 516 196 Token (s); Decode dort (ms/Schritt) | gestört¹ / 228,7; 94,7 | 244,7; 95,6 / 244,8; 95,6 | −6,5 %; gleich |
| GSM8K-30: richtig; Decode (tok/s, Log); Annahme je Runde | 29; 63,03; 5,533 / 29; 63,00; 5,533 | 29; 61,79; 5,423 / 29; 61,79; 5,423 | gleich richtig, +2,0 % |
| Decode kurz, drei Texte (tok/s, Median) | 39,44 / 39,44 | 41,82 / 41,82 | −5,7 %, nur Annahme² |
| Decode lang nach 8 687 Token (tok/s) | 54,37 / 48,60 | 58,62 / 54,80 | streut (05.11. P: 50,4–58,6) |
| GPU-Speicherspitze Karten 0/1/2/3/4 (MiB) | 48 311 / 30 522 / 47 015 / 30 502 / 30 520 | 48 311 / 30 646 / 47 015 / 30 502 / 30 848 | Karte 1 −124, Karte 4 −328 |
| KV-Pool (Token) | 582 542 | 582 542 | gleich |
| Qualitätsfragen (8, je 1 500 Token), T1 gegen P3 | 8 von 8 bestanden | 8 von 8 bestanden | 7 Texte anders formuliert, händisch gelesen gleichwertig |

¹ T2 516k: 311,8 s; um 10:00:04–10:01:37 Übertragungsfehler und Reset der Systemplatte (USB-Gehäuse, `uas_eh_device_reset_handler`), Ein-/Ausgabe und Swap standen ≈ 93 s; Wert ausgelassen. T4 brauchte bis „bereit“ 431 s (init engine 176 statt 23–27 s): die llama-swap-Gruppe hing 10:42:45–10:45:15 an `MemoryHigh` 16 GiB (Gruppe 16,00 GiB, Ereignisse steigen, Prozesse der Gruppe standen), kein Code-Effekt.
² Rundenmessung `ab_mhctc_glm_2026-11-06b.log` (neuer Zusatzschritt `AB_EXTRA_CLIENT` in `ab_variant_2026-11-04.sh`, Prüfskript `decode_round_probe_2026-11-06.py` liest vLLMs Spekulationszähler je Anfrage): ms je Runde T 77,8 / 76,4 / 76,9 gegen P 78,7 / 75,7 / 77,4 (weniger ist besser, gleich); T braucht 58 / 68 / 63 statt 56 / 66 / 59 Runden, weil je Runde 2,36 / 1,84 / 2,05 statt 2,45 / 1,89 / 2,24 Entwurfstoken angenommen werden. Die Texte verzweigen früh an knappen Wortwahlen (Zeichen 100–250). Über breitere Textmengen ist die Annahme nicht schlechter: GSM8K 5,533 gegen 5,423, Langkontext T2/T4 4,39 / 4,03 gegen P3/P5 4,13 / 4,13 Token je Runde.

Qualität händisch (T1 gegen P3): motor (vier Takte, Ventile richtig), zug (84 km/h), kuanda (Nichtexistenz benannt, Verweis auf Kenneth Kaunda; beide gleich), logik (zeichengleich), prime (beide im Längenlimit, Funktion bis dahin korrekt), code_bug (+1 entfernt, leere Liste), summary (Antwort wortgleich), english (Rayleigh, kurze Wellenlängen, längerer Weg) – alle bestanden.

Umstellung 06.11. 11:29 (`switch_prod_v6a_glm_2026-11-06.sh`: Eintrag = A/B-T-Eintrag, Baum `1Cat-vLLM-v6a` aus `make_prod_v6a_2026-11-06.sh` mit bytegleichen Bibliotheken von v6, Caches `*-glm-prod-v6a-2026-11-06` als Kopie der T-Caches, Sicherung `config.yaml.vor-prod-v6a-glm-2026-11-06`; der Installer `install_prod_entry_2026-11-03.sh` erlaubt jetzt mit `INSTALL_CMD_OLD`/`INSTALL_CMD_NEW` genau eine benannte Ersetzung im cmd), Rücksprung `rollback_prod_v6a_glm_2026-11-06.sh` (→ v6). Tag `verified-2026-11-06-prod-v6a`. Kontrolllauf `validate_v6a_glm_2026-11-06.log` (11:29–11:54) bestanden: Prefill 3,89 s (2 235 tok/s), Decode kurz 39,45 tok/s, Präfix-Cache 55 296 von 62 372 Token (erstes Token 26,55 → 3,88 s), Robustheit 5/5, GSM8K 29/30 (Annahme 5,533), 8 Texte zeichengleich zum A/B-T1, Langkontext 150k/250k/516k 72,3 / 122,4 / 228,7 s (Decode 89,3 / 91,2 / 95,5 ms/Schritt), GPU-Spitzen 48 311 / 30 522 / 47 015 / 30 502 / 30 520 MiB, KV-Pool 582 542; 7 Bildfälle von Hand gelesen (Blume, Segelboote, Heli mit „T-REX 550E“ und „Pitch or die“, Mini-PC „GEM10“, Handschrift alle sieben Zeilen, zwei Bilder samt Ameise; Medikationsplan mit `reasoning_effort` max nach 3 723 Denk-Token 265 Antworttoken mit richtigem Beginn bis zur 4 000-Token-Grenze, die v6-Kontrolle hatte dort keine Antwort).

## 06.11.2026: GLM-Prefill mit 1024er-Stücken und längenabhängiger Stückgröße

Frisches nsys-Profil der Produktion v6a (`~/.cache/nsys-runs/glm-v6a-{prefill,decode}16k-1106/`, Logs `profile_nsys_glm_v6a_{prefill,decode}_2026-11-06.log`; Prefill 16 256 Token unter nsys 7,53 s, am 05.11. auf v6 8,04 s): mHC S0 795 → 276 ms, S4 564 → 199 ms, V100 je ≈ 300 → 143 ms, sonst unverändert. Rechenzeit ohne NCCL S0 7,6 s, S4 6,6 s, V100 4,4–4,7 s; auf S0 MoE 3,49 s (249 ms je Schicht, ≈ 7,8 ms je 512er-Stück und Schicht, davon ≈ 5,6 ms Lesen der ≈ 3,5 GiB Expertengewichte bei 672 GB/s). QPN8-FP8 auf der RTX (111 ms je Schicht) ist zusammen mit „gemm“ je Schicht nicht langsamer als auf der V100 (165 gegen 187 ms; die V100 entpackt und rechnet über cuBLAS) → Hebel 3 zurückgestellt.

Versuch 1024er-Stücke (`ab_chunk1024_glm_2026-11-06a.log`, Eintrag = Produktion v6a mit `--max-num-batched-tokens 1024`, zwei T-Arme; Vergleich mit dem v6a-Kontrolllauf `validate_v6a_glm_2026-11-06.log`): Boot mit 524 288 Token Kontext geht, KV je Stufe 1,81 / 2,58 / 2,57 / 2,58 / 3,37 GiB (512er: 1,85 / 2,78 / 2,77 / 2,78 / 3,51), Pool 550 502 statt 582 542 Token; GPU-Spitze je Karte +40 / +364 / +690 / +40 / +386 MiB. Texte zeichengleich (8 Fragen, alle kürzer als ein Stück), GSM8K 29/29. TTFT (s, weniger ist besser) T1 / T2 gegen v6a: 169 693 Token 62,17 / 62,26 gegen 72,32 (−14 %), 283 230 Token 105,25 / 105,38 gegen 122,40 (−14 %), 516 196 Token 197,19 / 197,63 gegen 228,67 (−13,8 %); Decode dort 89,4 / 91,3 / 94,9 gegen 89,3 / 91,2 / 95,5 ms/Schritt (gleich). Prefill 8 687 Token 4,02 / 4,03 gegen 3,87 s (+4 %).

TTFT-Kurve (`ab_chunk1024_glm_2026-11-06b.log`, `ttft_curve_probe_2026-11-06.py` über `AB_EXTRA_CLIENT`, je zwei Läufe, der schnellere zählt; s, weniger ist besser), 1024er gegen 512er (Produktion): 1 007 Token 1,38 gegen 0,98 (+41 %), 2 072 Token 1,79 gegen 1,43 (+25 %), 4 124 Token 2,50 gegen 2,20 (+14 %), 8 297 Token 3,94 gegen 3,80 (+3,7 %), 16 784 Token 6,89 gegen 7,10 (−3,0 %), 33 796 Token 12,91 gegen 13,85 (−6,8 %). Gleichstand bei ≈ 11,7k Token. Ursache: Bei fünf Stufen kostet ein Prompt ≈ (Stücke + 4) × Stückzeit, ein 1024er-Stück kostet ≈ 1,67 512er-Stücke; wenige große Stücke verlängern Füllen und Leeren der Pipeline. Ein globaler Wechsel auf 1024 würde kurze Chat-Prompts verlangsamen.

Richtige Lösung: Stückgröße je Anfrage nach dem ungecachten Promptteil. Neu im Fork a8244aad8 (Zweig `prefill-short-prompt-chunks` auf `fork-main-v6`): `SchedulerConfig.short_prompt_chunk_tokens` / `short_prompt_threshold` (`--short-prompt-chunk-tokens`, `--short-prompt-threshold`, Vorgabe aus); eine Anfrage, deren ungecachter Teil beim Verlassen der Warteschlange unter der Schwelle liegt, bekommt Stücke dieser Größe (gespeichert als `Request.prefill_chunk_cap`), alle anderen das volle Budget. Tests `tests/v1/core/test_short_prompt_chunks.py` (6), mit `test_scheduler.py` 115 grün, `tests/engine/test_arg_utils.py` 89 grün, mypy grün. A/B T T P T P ab 13:15 (`ab_adachunk_glm_2026-11-06a.log`, T = Budget 1024 + Stücke 512 unter 12 288 Token).

A/B/A/B 06.11. 13:14–14:42 (`.run_ab_adachunk_2026-11-06.sh adachunk main-v6 glm 2026-11-06a T T P T P`, Log `ab_adachunk_glm_2026-11-06a.log`, Zusatzschritt TTFT-Kurve je Arm): T = Produktion v6a mit `--max-num-batched-tokens 1024 --short-prompt-chunk-tokens 512 --short-prompt-threshold 12288` auf a8244aad8, P = Produktion v6a (512er-Stücke). Seiten-Cache vor jedem Boot geräumt, Speicherspur.

| Messung (weniger ist besser, außer tok/s) | T2 / T4 | P3 / P5 | Änderung |
|---|---|---|---|
| Prefill 8 687 Token, Median aus drei (s) | 3,89 / 3,87 | 3,88 / 3,88 | gleich |
| TTFT 1 007 / 2 072 / 4 124 / 8 297 Token (s) | 0,98 / 1,43 / 2,20 / 3,80 und 0,98 / 1,42 / 2,19 / 3,80 | 0,98 / 1,42 / 2,20 / 3,80 (beide) | gleich |
| TTFT 16 784 Token (s) | 6,90 / 6,91 | 7,07 / 7,08 | −2,4 % |
| TTFT 33 796 Token (s) | 12,92 / 12,95 | 13,84 / 13,87 | −6,7 % |
| TTFT 169 693 / 283 230 / 516 196 Token (s) | 62,2 / 105,4 / 197,5 und 62,2 / 105,7 / 197,9 | 72,5 / 122,8 / 230,1 und 72,4 / 123,1 / 230,2 | −14,1 % |
| Decode bei 516k (ms/Schritt) | 94,7 / 95,1 | 93,2 / 94,3 | gleich (±1 %) |
| Decode kurz (tok/s) | 39,42 / 39,41 | 39,43 / 39,44 | gleich |
| GSM8K-30: richtig; Decode (tok/s, Log); Annahme | 29; 63,01; 5,533 / 29; 63,02; 5,533 | 29; gestört³; 5,533 / 29; 63,10; 5,533 | gleich |
| Qualitätsfragen (8), T1 gegen P3 | – | – | alle 8 zeichengleich |
| KV-Pool (Token, mehr ist besser) | 550 502 | 582 542 | −5,5 %, über 524 288 |
| GPU-Speicherspitze Karten 0/1/2/3/4 (MiB) | 48 351 / 30 886 / 47 725 / 30 542 / 30 926 | 48 311 / 30 522 / 47 017 / 30 502 / 30 520 | +40 / +364 / +708 / +40 / +406 |

³ P3-GSM8K 51,57 tok/s, 161 statt 132 s: 13:49:38–13:57:26 erneut Übertragungsfehler, Abbrüche und Reset der Systemplatte (USB-Gehäuse, zweites Mal an diesem Tag), Wert ausgelassen.

Umstellung 06.11. 14:43 (`switch_prod_v6b_glm_2026-11-06.sh`: Eintrag = A/B-T-Eintrag, Baum `1Cat-vLLM-v6b` aus `make_prod_v6b_2026-11-06.sh` mit bytegleichen Bibliotheken, Caches `*-glm-prod-v6b-2026-11-06`, Sicherung `config.yaml.vor-prod-v6b-glm-2026-11-06`; Installer mit `INSTALL_CMD_OLD="--max-num-batched-tokens 512"` → `INSTALL_CMD_NEW="--max-num-batched-tokens 1024 --short-prompt-chunk-tokens 512 --short-prompt-threshold 12288"`), Rücksprung `rollback_prod_v6b_glm_2026-11-06.sh` (→ v6a). Tag `verified-2026-11-06-prod-v6b`. Kontrolllauf `validate_v6b_glm_2026-11-06.log` (14:43–15:07) bestanden: Prefill 3,88 s (2 242 tok/s), Decode kurz 39,40 tok/s, Präfix-Cache 55 296 von 62 372 Token (erstes Token 24,02 → 4,36 s), Robustheit 5/5, GSM8K 29/30, 8 Texte zeichengleich zum A/B-T1, Langkontext 150k 62,2 s, 516k 197,5 s (91,9 ms/Schritt), KV-Pool 550 502, GPU-Spitzen 48 351 / 30 886 / 47 725 / 30 542 / 30 906 MiB; 7 Bildfälle von Hand gelesen, alle richtig, Medikationsplan (`reasoning_effort` max) wie im v6-Kontrolllauf vom 05.11. nach 4 000 Denk-Token ohne Antwort, das Denken liest alle Zeilen richtig. Zwei Werte durch erneute Plattenstörungen (14:52:19–14:52:51, 15:03:01–15:03:33) verlängert: erstes Bild 36,4 s bis zum ersten Token, 250k 129,5 s.

## 06.11.2026: Dieselbe Regel für DeepSeek-V4 (PP5, Budget 1024)

TTFT-Kurve `ab_adachunk_dsv4_2026-11-06a.log` (T = Produktionseintrag v6 + `--short-prompt-chunk-tokens 512 --short-prompt-threshold 16384` aus `1Cat-vLLM-main-v6` a8244aad8, P = Produktion; je ein Boot, Kurzclient + `ttft_curve_probe_2026-11-06.py`; s, weniger ist besser): 1 037 Token 0,66 gegen 0,87 (−24 %), 2 063 Token 0,89 gegen 1,05 (−15 %), 4 115 Token 1,34 gegen 1,43 (−6 %), 8 219 Token 2,25 gegen 2,17 (+3,7 %), 8 921 Token (Client) 2,41 gegen 2,28 (+5,7 %); 16 427 / 33 059 Token (über der Schwelle, beide 1024er) 3,69 / 6,85 gegen 3,69 / 6,84. Gleichstand ≈ 6,3k Token, früher als bei GLM (DeepSeeks Stücke sind billiger, die Pipeline-Blase wiegt bei kurzen Prompts schwerer). A/B T T P T P mit Schwelle 6 144 ab 15:24 (`ab_adachunk_dsv4_2026-11-06b.log`).

A/B/A/B 06.11. 15:24–16:38 (`ab_adachunk_dsv4_2026-11-06b.log`; T = Produktion v6 + `--short-prompt-chunk-tokens 512 --short-prompt-threshold 6144` aus `1Cat-vLLM-main-v6` a8244aad8, P = Produktion; Seiten-Cache geräumt, Speicherspur, TTFT-Kurve je Arm):

| Messung (s, weniger ist besser) | T2 / T4 | P3 / P5 | Änderung |
|---|---|---|---|
| TTFT 1 037 Token | 0,66 / 0,66 | 0,87 / 0,87 | −24 % |
| TTFT 2 063 Token | 0,89 / 0,89 | 1,05 / 1,05 | −15 % |
| TTFT 4 115 Token | 1,34 / 1,34 | 1,43 / 1,43 | −6 % |
| TTFT 8 219 / 16 427 / 33 059 Token | 2,18 / 3,68 / 6,83 und 2,19 / 3,70 / 6,84 | 2,17 / 3,68 / 6,83 und 2,17 / 3,69 / 6,84 | gleich |
| Prefill 8 921 Token (Median aus drei) | 2,28 / 2,28 | 2,28 / 2,28 | gleich |
| TTFT 486 316 Token; Decode dort (ms/Schritt) | 146,1; 69,1 / 146,2; 69,3 | 146,2; 69,5 / 146,1; 69,1 | gleich |
| Decode kurz (tok/s, mehr ist besser) | 55,89 / 55,88 | 55,88 / 55,90 | gleich |
| GSM8K-30: richtig; Decode (tok/s); Annahme | 29; 69,35; 4,103 (beide) | 29; 69,38; 4,103 / 29; 69,42; 4,103 | gleich |
| Qualitätsfragen (8), T1 gegen P3 | – | – | alle 8 zeichengleich (alle kürzer als ein Stück) |
| KV-Pool; GPU-Spitzen 0/1/2/3/4 (MiB) | 509 292; 39 885 / 30 780–30 820 / 47 091 / 30 820 / 30 820 | gleich | gleich (Budget bleibt 1024) |

Plattenstörungen 16:10:57–16:11:59 (Boot T4, zählt nicht) und 16:37:23–16:37:57 (nach dem 486k-Lauf von P5); Messwerte deckungsgleich. Mittellange Prompts (von den Qualitätsfragen nicht abgedeckt): `mid_prompt_text_probe_2026-11-06.py` (Zusammenfassung eines Doku-Ausschnitts, 2 229 und 4 702 Token, greedy 300 Token) in `ab_adachunk_dsv4_2026-11-06c.log`: Texte T gegen P verschieden formuliert (erste Abweichung nach 27 bzw. 372 Zeichen), beide inhaltlich richtig und gleichwertig (Umgebungsvariablen: Kommunikations-SMs für DBO, DeepEP, CUDA-Graphen, Compile-Caches; Architektur-Doku: Selektoren, Tests/Snapshots, `KV_CODECS`, `MODELS_CONFIG_MAP`, `GDNSpecDecodeStateContract`).

Umstellung DeepSeek und Coding-K7 06.11. 16:51 und 17:05 (`chain_v6b_dsv4_2026-11-06.sh dsv4 k7`: Produktionseintrag mit Baum v6 → v6b, Caches `*-<key>-prod-v6b-2026-11-06` als Kopie der installierten, Schalter `--short-prompt-chunk-tokens 512 --short-prompt-threshold 6144`, Sicherungen `config.yaml.vor-prod-v6b-{dsv4,k7}-2026-11-06`), Rücksprung `rollback_prod_v6b_dsv4_2026-11-06.sh <dsv4|k7>` (→ v6). K7 ist dasselbe Modell auf denselben Karten, deshalb wie am 05.11. nur mit Kontrolllauf. Tag `verified-2026-11-06-prod-v6b-dsv4-k7`. Kontrollläufe bestanden: DeepSeek (`validate_v6b_dsv4_2026-11-06.log`, 16:51–17:05) Prefill 2,28 s (3 916 tok/s), Decode kurz 55,89 tok/s, Präfix-Cache 66 560 von 66 761 Token (14,08 → 0,60 s), Robustheit 5/5, GSM8K 29/30, 8 Texte zeichengleich zum A/B-T1, Langkontext 178 480 / 287 039 / 486 316 Token 40,9 / 73,4 / 146,2 s (62,1 / 68,1 / 69,0 ms/Schritt), KV-Pool 509 292; K7 (`validate_v6b_k7_2026-11-06.log`, 17:05–17:18) Prefill 2,29 s, Decode kurz 52,57 tok/s, Präfix-Cache wie DeepSeek, Robustheit 5/5, GSM8K 29/30 (68,81 tok/s, Annahme 4,449 wie im v6-Kontrolllauf), 8 Texte zeichengleich zum v6-Kontrolllauf, Langkontext bis 302 833 Token 78,1 s, KV-Pool 317 261.

## 06.11.2026: llama-swap MemoryHigh 16 → 20 GiB (Peuqui, 17:47)

Kontrollboot GLM-Produktion v6b (`ab_memhigh_glm_2026-11-06m.log`, Speicherspur `ab_adachunk_glm_2026-11-06m/1-P-memtrace/`) gegen die Boots desselben Eintrags unter 16 GiB (`ab_adachunk_glm_2026-11-06a` T2/T4): Gruppe im RAM Spitze 17,82 gegen 15,5/16,0 GiB, Gruppen-Swap Spitze 0,09 gegen 1,02/1,35 GiB (weniger ist besser), Drosselereignisse im Boot 0 gegen 29 491/31 407, init engine 22,3 gegen 22,7/176 s, Rechner frei bei „bereit“ 7,24 gegen 6,6/8,5 GiB, Rechner-Swap im Boot +0,37 GiB; Prefill 3,87 s und Decode unverändert. Bedarf der Gruppe zur Spitze: anon 13,99, shmem 1,29, Datei 3,65 GiB.

## 06.11.2026: GLM-Entwurf (DFlash2) in Block-FP8 (prod-v6c, Baum `1Cat-vLLM-v6c`, e7e4c7f82)

Hebel 5 der GLM-Liste. Der DFlash2-Entwurf (2,18 GiB BF16; Linear-Gewichte 2,0 GiB: MLP 1,44, Attention 0,40, `fc` 0,16) rechnet je Decode-Runde 8 Zeilen auf S4 und liest dabei alle Linear-Gewichte. `quantize_dflash2_drafter_fp8_2026-11-06.py` schreibt ihn als Block-FP8 (E4M3, Skala je 128×128-Block, Format wie Qwen3.8-FP8) nach `/home/mp/models/GLM-5.3-Flash-DFlash2-Drafter-1.2B-FP8-Block128` (1,21 GiB, relativer Fehler je Tensor 2,64–2,65 %); Faltungs- und Selektor-Projektionen, Normen und Codebücher bleiben BF16. vLLM lädt ihn mit dem Block-FP8-Weg (QPN8 auf SM75, wie das 27B-FP8). Greedy-Verifizieren hält die Ausgabe des Zielmodells.

Erster Boot (`ab_draft8_glm_2026-11-06a.log`) scheiterte im Profil-Lauf: „Engine SM70 policy requires an active runtime owner“. Ursache: `get_parallel_draft_model` baut die Entwurfs-Config per `dataclasses.replace()`; das private `_runtime_resources` geht dabei verloren, die FP8-Schichten binden ihren nativen Laufzeit-Kontext an eine eigene Tabelle, der Entwurf läuft aber im Vorwärtskontext des Zielmodells. Fix e7e4c7f82 (Zweig `draft-shares-runtime-resources`): `share_runtime_resources()` in `vllm/runtime_resources.py`, an allen vier abgeleiteten Entwurfs-Configs (DFlash-Modellbau und -Attention, V1-Proposer, Qwen4Exp-MTP); Test `tests/config/test_runtime_resources_derived.py`, die Spec-Decode-Tests der Stellen scheitern mit und ohne Fix an denselben 11 main-Attrappen.

A/B/A/B 06.11. 18:22–19:40 (`ab_draft8b_glm_2026-11-06b.log`, T = Produktion v6b mit FP8-Entwurf auf e7e4c7f82, P = Produktion v6b; Rundenmessung je Arm):

| Messung | T2 / T4 | P3 / P5 | Änderung |
|---|---|---|---|
| Zeit je Runde, drei Texte (ms, weniger ist besser) | 76,0 / 74,5 / 74,9 und 76,0 / 74,6 / 74,9 | 77,8 / 76,5 / 76,9 (beide) | −2,0 ms (−2,6 %) |
| Runden / angenommen je Runde | 58 / 68 / 63; 2,36 / 1,84 / 2,05 | gleich | gleich |
| Decode kurz (tok/s, mehr ist besser) | 40,48 / 40,46 | 39,42 / 39,42 | +2,7 % |
| GSM8K-30: richtig; Decode (tok/s); Annahme | 29; 64,32; 5,511 / 29; 64,28; 5,511 | 29; 63,10; 5,533 (beide) | +1,9 % |
| Decode bei 516k (ms/Schritt) | 91,2 / 91,2 | 94,2 / 94,1 | −3,1 % |
| Prefill 8 687 Token (s); TTFT 150k / 250k / 516k (s) | 3,88; 62,2 / 105,3 / 197,3 und 3,86; 62,2 / 105,4 / 197,5 | 3,87; 62,2 / 105,3 / 197,5 (beide) | gleich |
| Qualitätsfragen (8), T1 gegen P3 | – | – | alle 8 zeichengleich |
| GPU-Spitze Karte 2 (S4) (MiB); KV S4 (GiB) | 46 347; 4,34 | 47 725; 3,37 | −1,35 GiB belegt, +0,97 GiB KV |
| KV-Pool (Token) | 550 502 | 550 502 | gleich (S0 setzt die Grenze) |

Umstellung 06.11. 19:41 (`switch_prod_v6c_glm_2026-11-06.sh`: Baum `1Cat-vLLM-v6c` aus `make_prod_v6c_2026-11-06.sh`, bytegleiche Bibliotheken, Caches `*-glm-prod-v6c-2026-11-06`, Sicherung `config.yaml.vor-prod-v6c-glm-2026-11-06`, einzige cmd-Änderung der Entwurfspfad), Rücksprung `rollback_prod_v6c_glm_2026-11-06.sh` (→ v6b). Tag `verified-2026-11-06-prod-v6c`. Kontrolllauf `validate_v6c_glm_2026-11-06.log` (19:41–20:04) bestanden: Prefill 3,87 s, Decode kurz 40,46 tok/s, Präfix-Cache 55 296 von 62 372 Token (23,03 → 3,67 s), Robustheit 5/5, GSM8K 29/30, 8 Texte zeichengleich zum A/B-T1, Langkontext 150k / 250k / 516k 62,2 / 105,4 / 197,4 s (87,3 / 86,9 / 92,5 ms/Schritt), KV-Pool 550 502, GPU-Spitzen 48 351 / 30 886 / 46 347 / 30 542 / 30 906 MiB; Bildfälle mit allen Kernfakten (Medikationsplan wie seit v6 im Denken vollständig gelesen, Abbruch an der 4 000-Token-Grenze). Plattenstörung 19:41–19:42 im Boot, ohne Wirkung auf die Werte. DeepSeek und K7 bleiben auf v6b.

Hebel 2 (eine Schicht von S0 nach S4) mit dem FP8-Entwurf geprüft: Boot mit `VLLM_PP_LAYER_PARTITION=13,7,7,7,11` (`ab_part13_glm_2026-11-06a.log`, Eintrag `part13_entry_glm_2026-10-31.yaml`). PP0 lud 39,59 statt 43,4 GiB; PP4 belegte beim Laden 46,16 von 47,27 GiB und scheiterte um 20:09:53 mit „CUDA out of memory. Tried to allocate 1.18 GiB … 1.10 GiB is free“, noch vor dem KV-Cache. Es fehlen also über 1 GiB Gewichtsplatz plus ≈ 1,4 GiB KV für 524k Token auf S4; erreichbar nur verlustbehaftet → **Hebel 2 verworfen**. Nebenbefund: Nach dem Worker-Absturz blieb die EngineCore schlafend am Leben, der API-Server mit ihr, llama-swap meldete „starting“ (der Client wartete 10 min, bis ich per `/unload` beendet habe; ohne Eingriff bis zum Health-Timeout 2 400 s). Beim Fehlschlag im Profil-Lauf (18:01) kam der Fehler dagegen sofort an.

## 06.11.2026: Fehlboot hängt nicht mehr (prod-v6e, Baum `1Cat-vLLM-v6e`, 5f1c557fb)

prod-v6c + Port vllm#60472 (`MessageQueue` schließt ihre ZMQ-Ressourcen per Finalizer; vorher hing ein Fehlboot bis zum Timeout). Stufe 1, keine Tempo-Absicht. A/B DeepSeek `ab_v6e_dsv4_2026-11-06a.log` (T = v6e, P = v6b, T T P T P): Prefill 8 921 Token 2,28/2,29 gegen 2,28/2,29 s, Decode kurz 55,91/55,89 gegen 55,85/55,84 tok/s (17,9 ms/Token), GSM8K 29 / Annahme 4,103 überall, erstes Token 486k 145,84/145,94 gegen 145,79/145,97 s, Decode 486k 69,4/69,2 gegen 69,0/69,1 ms/Schritt, Texte 8/8 zeichengleich, GPU-Spitzen gleich → **gleich**. Umstellung DeepSeek / K7 / GLM 22:04 / 22:18 / 22:33, Kontrollen `validate_v6e_{dsv4,k7,glm}_2026-11-06.log`, Tag `verified-2026-11-06-prod-v6e`, Rücksprung `rollback_prod_v6e_2026-11-06.sh <key>` (STAND Nachtrag 06.11. 22:58).

## 07.11.2026: 31 Upstream-Backports (prod-v6f, Baum `1Cat-vLLM-v6f`, 0b342e7b5)

Bündel aus der Durchsicht vom 06.11. (Liste `upstream-contrib/20-upstream-backport-scan-2026-11-06/PLAN.md`), Stufe 1 mit verkürzter A/B je Modell. GLM T T P T P (`ab_v6f_glm_2026-11-07a.log`): Prefill 8 687 Token 3,86 s beidseits, Decode kurz 40,38/40,41 gegen 40,47/40,45 tok/s (24,7 ms/Token), GSM8K 29 / 5,511 überall, erstes Token 516k 197,21 gegen 197,46 s, Texte 8/8 gleich, KV-Pool 550 502. DeepSeek T P T P (`ab_v6f_dsv4_2026-11-07a.log`): Prefill 2,28 s, Decode kurz 55,88 gegen 55,87 tok/s, GSM8K 29 / 4,103, 486k 145,88 gegen 145,90 s, 69,0 ms/Schritt beidseits, Texte 8/8, KV-Pool 509 292 → **Tempo gleich**. Neu: GLM nimmt 4K-Bildschirmfotos und 3840×2880-Fotos an (vorher 400 „exceeds the pre-allocated encoder cache size 7921“), ein 20×200 000-Bildstreifen bringt die Engine nicht mehr zum Absturz. Umstellung 01:54 / 02:09 / 02:23, Kontrollen `validate_v6f_{dsv4,k7,glm}_2026-11-07.log`, Tag `verified-2026-11-07-prod-v6f`, Rücksprung `rollback_prod_v6f_2026-11-07.sh <key>` (STAND Nachträge 07.11. 00:20 und 02:50).

## 07.11.2026: Feinere Decode-Graph-Buckets (DeepSeek 08:00, K7 10:12; Baum bleibt v6f)

Anlass: Decode bei langem Kontext folgt dem Graph-Bucket, nicht der Promptlänge (DeepSeek-Profile v6f: 279k/314k/473k Token im Bucket 500 000 je ≈ 71 ms, 247k im Bucket 262 144 64 ms). Nur `--compilation-config`-Liste geändert. DeepSeek `dsv4_context_buckets` 2048,4096,16384,32768,49152,65536,98304,131072,163840,196608,229376,262144,327680,393216,458752,500000; K7 dieselbe Folge bis 262144 plus 307200.

| DeepSeek, ms je Decode-Schritt (weniger ist besser) | T2 / T4 | P3 / P5 | Änderung |
|---|---|---|---|
| 91 790 Token | 58,8 / 58,6 | 58,9 / 58,6 | gleich |
| 178 480 | 62,1 / 62,4 | 63,1 / 62,1 | gleich |
| 287 039 | 65,7 / 65,3 | 68,3 / 68,2 | −4,0 % |
| 323 199 | 65,4 / 65,5 | 68,6 / 68,9 | −4,8 % |
| 456 810 | 67,8 / 67,9 | 69,1 | −1,7 % |
| 486 316 | 68,9 / 69,1 | 69,5 | gleich |

| K7, ms je Decode-Schritt (weniger ist besser) | T2 / T4 | P3 / P5 | Änderung |
|---|---|---|---|
| 178 480 Token | 68,1 / 68,3 | 69,9 / 69,5 | −2,2 % |
| 248 418 | 67,8 / 68,1 | 69,6 / 69,4 | −2,2 % |
| 251 371 | 68,4 / 67,9 | 70,4 / 70,0 | −2,9 % |
| 287 039 und 302 833 | – | – | gleich |

Beide: Prefill 2,28 s, Decode kurz 55,8–55,9 tok/s (DeepSeek), GSM8K 29, erstes Token und Texte (8/8 tokengleich) gleich; Boot +3–5 s, GPU +32 bis +84 MiB je Karte. K7 unter der 3-%-Schwelle als belegte billige Verbesserung übernommen (Peuqui 07.11.). Logs `ab_fbuckets_{dsv4,k7}_2026-11-07a.log` (+ Fortsetzungen), Kontrollen `validate_v6f_fb_{dsv4,k7}_2026-11-07.log`, Tags `verified-2026-11-07-prod-v6f-{dsv4,k7}-buckets`, Rücksprünge `rollback_prod_v6f_fb_{dsv4,k7}_2026-11-07.sh` (STAND Nachtrag 07.11. 07:00).

## 07.11.2026: Decode-Kachel des DSv4-Index-Scorers (prod-v6g, Baum `1Cat-vLLM-v6g`, 31d5473d0)

Der fused Decode-Scorer nutzte die Prefill-Kachel. Neue Kachel nach Sweep über 288 Kacheln (`dsv4_indexer_decode_tile_sweep_2026-11-07.py`): RTX 256/512 Schlüssel je Programm (bitgleich), V100 zwei Token je Programm. Einzelaufruf fused alt → neu (ms, weniger ist besser): V100 16k 0,095 → 0,044, 132k 0,387 → 0,297; RTX 16k 0,114 → 0,039, 132k 0,307 → 0,264. Dazu der qwen3_coder-Nachbau af0072096 (Stufe 0). Nur Python, Bibliotheken bytegleich zu v6f.

| DeepSeek, ms je Decode-Schritt (weniger ist besser) | T2 / T4 | P3 / P5 | Änderung |
|---|---|---|---|
| nach 8 921 Token (ms/Token) | 17,2 / 17,1 | 18,5 / 18,7 | −7,5 % |
| 32 668 Token | 56,0 / 55,9 | 57,6 / 57,5 | −2,8 % |
| 91 790 | 57,6 / 57,4 | 59,0 / 58,7 | −2,3 % |
| 178 480 | 60,8 / 60,7 | 62,7 / 62,1 | −2,6 % |
| 248 418 / 323 199 / 456 810 | – | – | −1,4 / −1,4 / −1,3 % |
| 287 039 | – | – | gleich |
| 486 316 | 67,5 / 67,1 | 68,9 / 69,5 | −2,7 % |

Decode kurz, Prefill, erstes Token, GSM8K 29, Speicher und Texte (8/8 tokengleich) gleich. A/B `ab_tile_dsv4_2026-11-07a.log` + `…-fortsetzung.log` (Absturz der Systemplatte 11:11 in T#2, Fortsetzung ab Arm 2). Umstellung DeepSeek / K7 14:17 / 14:34, feinere Buckets bleiben; Kontrollen `validate_v6g_{dsv4,k7}_2026-11-07.log`, Tag `verified-2026-11-07-prod-v6g`, Rücksprung `rollback_prod_v6g_2026-11-07.sh <dsv4|k7>` (STAND Nachtrag 07.11. 14:50).

## 07.11.2026: 1Cat main c98a8d664 nachgezogen (prod-v7, Baum `1Cat-vLLM-v7`, 525327866)

prod-v6g + Merge 1Cat main c98a8d664 (43 Commits seit b2b6b3bb9, doppelte Fixes vorher verglichen) + clang-format + Aufwärm-Fix 525327866. Stufe 1. DeepSeek T T P T P (`ab_v7_dsv4_2026-11-07a.log`): Prefill 2,28 s, Decode kurz 55,87–55,92 tok/s, GSM8K 29 / 4,103, Texte 8/8, erstes Token 486k 145,8 gegen 146,0 s, Decode 486k 68,0 gegen 67,9 ms/Schritt. GLM (`ab_v7_glm_2026-11-07a.log` + `…-fortsetzung.log`): Prefill 3,86 s überall, Decode kurz 40,38/40,36 gegen 40,39/40,40 tok/s, GSM8K 29 / 5,511, 516k 197,3 gegen 196,99 s, Texte 8/8, Bilder 3/3, KV-Pool 550 502 → **Tempo gleich**. Speicher: GLM-Karte 2 (PP4) belegte mit dem Merge dauerhaft 47 433–47 445 statt 45 505–45 975 MiB (1Cats #1402 wärmt ein volles 1024er-Prefill-Stück mit Prompt-Logprobs auf, FP32-Logits über alle Prompt-Token); der Aufwärm-Fix holt das zurück (Kontrolle 46 445 MiB). Umstellung DeepSeek / K7 / GLM 21:16 / 21:30 / 21:56, Kontrollen `validate_v7_{dsv4,k7,glm}_2026-11-07.log`, Tag `verified-2026-11-07-prod-v7`, Rücksprung `rollback_prod_v7_2026-11-07.sh <key>` (STAND Nachträge 07.11. 15:55, 21:05, 22:00).

Das 27B-FP8-RTX hat die v7-A/B ebenfalls bestanden (`ab_v7_fp8rtx_2026-11-07a.log`, Prefill 8 490 Token 5,55/5,57 gegen 5,56/5,55 s, Decode kurz 54,22/54,20 gegen 54,68/54,67 tok/s, GSM8K 27 gegen 26, erstes Token 184k/250k/260k gleich), bleibt aber bis zur Langzeitprobe auf v5d (der v6-Prefill-Ausreißer kam nur nach 36–47 h Laufzeit). Verworfen: 8192er-Prefill-Stücke für das 27B (`ab_chunk8k_fp8rtx_2026-11-07a.log`: Prefill 8 490 Token 6,87 gegen 5,55 s, +24 %; erstes Token 260k 310,43 gegen 286,53 s).

## 08.11.2026: 27B mit eingeschränktem Entwurfsvokabular (weiter prod-v5d, ae0d76216)

Der FP16-LM-Kopf des 27B (124 160 × 5120 je Rang) läuft ≈ 4× je Runde (Verifikation + 3 MTP-Entwurfsschritte). Mit `draft_token_map` (98 304 Ids, `v100-skinny/tools/draft_vocab/qwen38-flash-next-de-en-code-98304.json`, gleicher Tokenizer) lesen die Entwurfsschritte 40 % der Zeilen; das Ziel prüft voll, verlustfrei. Am 20.10. scheiterte der Hebel nur am NVFP4-Kopf des damaligen 27B.

Volle A/B 08.11. 01:14–02:09 (`ab_dv98kv5d_fp8rtx_2026-11-08a.log`, T = v5d + `draft_token_map`, P = Produktion v5d, T T P T P, Langkontext in T2 und P3):

| Messung | T2 / T4 | P3 / P5 | Änderung |
|---|---|---|---|
| Zeit je Runde, drei Texte, Temperatur 0,7 (ms, weniger ist besser) | 40,7 / 40,7 / 40,7 (beide) | 42,5 / 42,3 / 42,5 (beide) | −1,7 ms (−4,1 %) |
| Runden / angenommen je Runde | 80 / 82 / 87; 1,39 / 1,33 / 1,20 | gleich | gleich |
| Decode kurz, Median (tok/s, mehr ist besser) | 57,19 / 57,18 (17,5 ms/Token) | 54,69 / 54,67 (18,3 ms/Token) | +4,6 % |
| Decode nach 8 490 Token (tok/s) | 64,27 / 64,23 | 61,89 / 61,88 | +3,8 % |
| GSM8K-30: richtig; Decode (tok/s); Annahme | 27; 77,24; 3,286 / 27; 77,21; 3,286 | 26; 74,46; 3,296 / 26; 74,44; 3,296 | +3,7 % |
| Decode 184k / 250k / 260k (ms/Schritt) | 59,0 / 65,7 / 66,7 (43,7 / 38,7 / 39,6 tok/s) | 60,7 / 67,4 / 68,6 (43,0 / 37,7 / 38,5 tok/s) | −2,5 bis −2,8 % |
| Erstes Token 184k / 250k / 260k (s) | 175,36 / 270,85 / 286,32 | 175,86 / 271,28 / 286,56 | gleich |
| Prefill 8 490 Token (s) | 5,55 / 5,55 (1 529–1 531 tok/s) | 5,55 / 5,54 (1 529–1 533 tok/s) | gleich |
| Qualitätsfragen (8), T1 gegen P3 | – | – | alle 8 tokengleich |
| GPU-Spitze Karten 0 / 2 (MiB) | 46 921 / 46 919 | 46 925 / 46 925 | gleich |
| KV-Pool (Token) | 851 394 | 876 615 | −2,9 % (Entwurfskopf ≈ 0,5 GB je Rang) |

Umstellung 02:11 (`chain_prod_dv98k_q27_2026-11-08.sh`, einzige cmd-Änderung `draft_token_map`, Caches `*-fp8rtx-prod-v5d-dv98k-2026-11-08`, Sicherung `config.yaml.vor-prod-v5d-dv98k-fp8rtx-2026-11-08`), Rücksprung `rollback_prod_dv98k_q27_2026-11-08.sh fp8rtx`. Kontrolle `validate_v5d_dv98k_fp8rtx_2026-11-08.log` (02:11–02:31) bestanden: Prefill 5,53 s, Decode kurz 57,18 tok/s, Präfix-Cache 68 000 von 68 040 Token (49,95 → 0,25 s), Robustheit 5/5, GSM8K 27/30 (77,27 tok/s), Langkontext 59,0 / 65,7 / 66,7 ms/Schritt, 8 Texte tokengleich zum A/B-T1. Tag `verified-2026-11-08-prod-v5d-q27-draftvocab` (STAND Nachtrag 08.11. 02:45).

## 23.11.2026: Bündel v14 (prod-v14, Baum `1Cat-vLLM-v14`, 6b1cd5c2c)

Merge 1Cat main 2d218ab03, KV-Block-Zeroer-Fix für den virtuell geteilten GLM-Index-Cache, GLM-Router einmal je MoE-Schicht, SM70-Routing-Gruppenkern als Sortierung, KDA-Decode-Kleber, Warmup-Fix für den kpool-Tail. Prüfstufe 1, A/B T T P gegen prod-v13 (`ab_v14_{dsv4,glm,fp8rtx}_2026-11-22a.log`, 27B-P#3 in `…-fortsetzung.log`).

| Messgröße | DeepSeek T / P | GLM (k = 7) T / P | 27B-FP8 T / P |
|---|---|---|---|
| Decode kurz (tok/s, mehr ist besser) | 61,3 (16,3 ms/Token) / 59,7 (16,8 ms/Token), +2,7 % | 44,5 (22,5 ms/Token) / 42,0 (23,8 ms/Token), +6,0 % | 57,0 / 57,0 (17,5 ms/Token), gleich |
| GSM8K-30-Decode (tok/s); richtig | 72,0 / 70,5 (+2,2 %); 28 / 28 | 67,7 / 64,7 (+4,6 %); 29 / 29 | 77,4 / 77,2; 26–27 / 27 |
| Langer Kontext je Schritt (ms, weniger ist besser) | −1,4 bis −3 % (150k–486k) | −4 bis −6 % (170k–516k) | gleich |
| Erstes Token 150k / 250k (s) | 42,2 / 75,1 gegen 41,1 / 73,7 (je eine Messung) | gleich | gleich |
| Prefill kurz (s) | 2,28 gleich | 3,85 gegen 3,89 | 5,55 gleich |
| Qualitätsfragen (8) | tokengleich | tokengleich | 7 tokengleich, zug anders formuliert, richtig |
| GPU-Spitze, KV-Pool | gleich | gleich; Boot-Gruppen-Swap 2,0–3,1 statt 5,0 GiB | gleich |

Umstellung 01:08–02:29 (`chain_prod_v14_2026-11-23.sh`, frische Caches `*-<key>-prod-v14-2026-11-23`), Kontrollen `validate_v14_<key>_2026-11-23.log` je 5/5, GSM8K-30 gleich (Decode DeepSeek 71,7 gegen 69,9, K7 72,9 gegen 71,3, GLM 68,2 gegen 64,9, 27B 77,3 gleich tok/s). Tag `verified-2026-11-23-prod-v14`, Rücksprung `rollback_prod_v14_2026-11-23.sh <key>`.

## 24.11.2026: prod-v15 (variable Prüflänge GLM, gepackte PP-Übergaben, MoE-Kernpaket; Baum `1Cat-vLLM-v15`, 0991b16567)

Prüfstufe 2. Einzel-A/Bs 23.11. (STAND Nachtrag 24.11. 01:45): variable Prüflänge `ab_avad_glm_2026-11-23a.log` (AIfred-Sampling +6,9 %),
PP-Pack `ab_ppk_{glm,dsv4}_2026-11-23a.log` (GLM +0,6–0,9 %, DeepSeek neutral), MoE-Kernpaket `ab_mpk_glm_2026-11-23{a,b}.log`,
`ab_mpk2_dsv4_2026-11-23a.log` (GLM +3 %, DeepSeek neutral; Mikrobenchmark und ncu in `upstream-contrib/29-glm-profile-v14k4-2026-11-23/MOE_MESSUNG.md`).
Bündel-A/B `ab_v15_glm_2026-11-23a.log` (T T P T P, T1 kompiliert) und `ab_v15_dsv4_2026-11-23a.log` (T P T P):

| Messgröße | GLM v15 (T2 / T4) | GLM v14 k = 4 (P3 / P5) | Unterschied |
|---|---|---|---|
| AIfred-Sampling alle (tok/s, mehr ist besser) | 45,61 / 45,58 | 40,91 / 41,17 | +11,1 % |
| Prosa / Erklärung / Code / Rechnen (tok/s) | 37,4 / 45,6 / 61,1 / 63,8 (T4) | 34,4 / 41,0 / 58,3 / 58,1 | +8,6 / +11,1 / +4,8 / +9,8 % |
| Decode kurz (tok/s) | 51,11 (19,6 ms/Token) / 50,67 | 47,07 (21,2 ms/Token) / 47,37 | +7,9 % |
| GSM8K-30-Decode (tok/s); richtig | 70,75 / –; 29 | 64,38 / –; 29 | +9,8 % |
| Greedy-Sonde alle (tok/s) | – / 50,89 | 50,30 / 50,70 | +0,6 % |
| Prefill 8687 Token (s, weniger ist besser) | 3,86 / 3,87 | 3,95 / 3,86 | gleich |
| Langkontext 150k / 250k / 516k (tok/s, je eine Messung) | 48,1 / 63,4 / 58,1 | 58,9 / 54,7 / 57,1 | Summe −2 %, mit Adaptiv-A/B +4 %: Rauschen |
| GPU-Spitze Karte 2 (MiB, weniger ist besser) | 46 513 / 45 865 | 46 593 / 46 025 | gleich oder weniger |

DeepSeek: Decode kurz 61,16 / 61,14 gegen 61,10 / 61,15 tok/s, GSM8K-Decode 72,11 / 72,12 gegen 72,07 / 72,08, Langkontext je Schritt gleich,
Texte 8/8 tokengleich, GSM8K 28. GLM-Texte: 6/8 tokengleich, motor und kuanda anders formuliert, richtig (händisch gelesen).

Umstellung 24.11. 00:26–01:43 (`chain_prod_v15_2026-11-24.sh glm dsv4 k7 fp8rtx`, frische Caches `*-<key>-prod-v15-2026-11-24`), Kontrollen
`validate_v15_<key>_2026-11-24.log` je 5/5: GLM Decode kurz 51,16 tok/s (v14 47,30), GSM8K-Decode 70,73 (v14 64,34), 29; DeepSeek GSM8K-Decode
73,36 (v14 71,75), Langkontext je Schritt gleich, Decode kurz 55,61 (v14 61,19: andere Texte nach Neukompilierung, Annahme je Prompt anders);
K7 und 27B gleich. Abweichende Kontrolltexte (DeepSeek motor/zug/code_bug, K7 zug/logik) gelesen, richtig. Tag `verified-2026-11-24-prod-v15`,
Rücksprung `rollback_prod_v15_2026-11-24.sh <key>`.

## 24.11.2026 (Nachmittag): Entwicklungszweig nach v15, keine Produktionsänderung

Übernommen in `merge-1cat-2d218ab03` (fährt mit v16), je T P T P, gleicher Compile-Hash:

| Hebel | Log | Ergebnis (GLM; DeepSeek) | Texte |
|---|---|---|---|
| Host-Bereinigung 3b06bda1a/508ac9f8f | `ab_hpo_{glm,dsv4}_2026-11-24a.log` | Runde 53,6 gegen 53,6–53,7 ms (weniger ist besser), AIfred-Sampling +0,15 %, erstes Token 150k–516k −0,4 bis −0,7 %; DeepSeek gleich | tokengleich |
| kv_b-Skinny-Kern 48a92aa11 | `ab_kvb_glm_2026-11-24a.log` | Runde greedy 53,4/53,5 gegen 53,7/54,1 ms, AIfred-Sampling +0,5 %, GSM8K-Decode +0,5 %, Prefill und Langkontext gleich | 8/8 tokengleich |

Verworfen (Belege in `upstream-contrib/29-glm-profile-v14k4-2026-11-23/{KLEINE_GEMMS,MOE_MESSUNG}.md`,
`28-glm-adaptive-verify-2026-11-23/ERGEBNIS.md`): QPN8-Skalen vorladen (+0,5 bis +3,6 % µs je Aufruf, langsamer), entrollte Ring-Schleifen,
MoE-Fixkosten-Epiloge, variable Prüflänge für DeepSeek (Obergrenze unter 1 %), Shared-Experte auf dem Aux-Stream (Decode +1,1 %, Prefill −2 %).

In Arbeit: DeepSeek wo_a auf den RTX-Stufen aus FP8 (Zweig `dsv4-wo-a-turing-fp8`) (die fp32-Reduktion im QPN8-Prefill-Op bd9fdf7ae ist für die Produktion wirkungslos: der Worker schaltet die fp16-Teilreduktion ohnehin ab).
Erste A/B `ab_woa_dsv4_2026-11-24a.log` (T3 gegen P4): Prefill 8921 Token 2,41 gegen 2,29 s (3704 gegen 3897 tok/s, schlechter),
AIfred-Sampling alle 49,4 gegen 50,5 ms je Runde und 56,94 gegen 57,94 tok/s (Annahme je Runde 1,87 gegen 1,93), greedy 48,7 gegen 50,2 ms
je Runde und 67,36 gegen 64,75 tok/s, GSM8K-Decode 75,49 gegen 72,14 tok/s (30 gegen 28 richtig). Prefill-Pfad wird umgebaut, dann neue A/B.

## 25.11.2026: prod-v16 (Host-Bereinigung, kv_b-Kern GLM, wo_a aus FP8 DeepSeek; Baum `1Cat-vLLM-v16`, e336f616e)

Prüfstufe 2, Bündel-A/Bs siehe 24.11. (Nachmittag) und `upstream-contrib/31-dsv4-profile-v15-2026-11-24/WOA_TURING.md`; 27B `ab_v16_fp8rtx_2026-11-24a.log`
(T P): Prefill 5,52 gegen 5,54 s, AIfred-Sampling 65,19 gegen 65,12 tok/s, erstes Token 150k/250k/260k 177,0/275,8/291,7 gegen 177,8/276,8/292,4 s, Pool 851 394
beide, Texte 8/8 tokengleich. Umstellung 24.11. 23:56 bis 25.11. 01:16, Kontrollen `validate_v16_<key>_2026-11-24.log` gegen `validate_v15_<key>_2026-11-24.log`
(erster Boot mit frischen Caches, zählt nicht als Tempomessung):

| Eintrag | Decode kurz v15 → v16 (tok/s, mehr ist besser) | GSM8K-Decode v15 → v16 (tok/s) | Prefill 8,7–8,9k v15 → v16 (s, weniger ist besser) | KV-Pool v16 (Token) |
|---|---|---|---|---|
| GLM | 51,16 → 50,55 | 70,73 → 67,29 (Annahme gleich 4,95; Nebenlast durch Hilfsagent; Wiederholung ohne Nebenlast 70,41, `validate_v16b_glm_2026-11-25.log`) | 3,86 → 3,85 | 583 555 |
| DeepSeek | 55,61 → 64,56 | 73,36 → 74,91 | 2,28 → 2,29 | 509 292 |
| K7 | 55,00 → 56,20 | 72,93 → 73,66 | 2,28 → 2,29 | 317 261 |
| 27B | 57,12 → 57,17 | 77,30 → 77,39 | 5,54 → 5,52 | 851 394 |

Tag `verified-2026-11-25-prod-v16`, Rücksprung `rollback_prod_v16_2026-11-24.sh <key>`.

## 20.12.2026: V2 gegen V1 v18, GLM-5.3-Flash NVFP4 auf PP5 (fork-v2 `b8f0a81f9e`, `v2-prod`)

Erster Vergleich des V2-Integrationsstands mit der V1-Produktion (v18, Triton-Release-Wheel) für dasselbe Modell, dieselben fünf Karten (Reihenfolge 1,3,4,0,2) und
dieselben Werkzeuge (`glm_ab_client.py`, `spec_length_probe`, `gsm8k_api_client.py`, `longctx_decode_probe.py`, `quality_run.py`, `gpu_log.sh`). Ein Lauf je Arm unter
`gpu_lock.sh all`, kein A/B/A/B (V2 läuft neben V1, nichts umgestellt). V2-Logs unter `v2-build/review/v2-vs-v1/` (`arm-v2-spec.log`, `arm-v2-spec-b.log`,
`arm-v2-nospec.log`, `arm-v2-d.log`, Rohdaten in `v2-spec/`, `v2-spec-b/`, `v2-nospec/`, `v2-v1text/`); V1-Werte aus `ab_trel_glm_2026-12-15a.log`,
`validate_rel_glm_2026-12-15.log`, `v2-build/review/p0_glm_v1_nospec_2026-12-19.log` (V1 ohne Entwurf) und `ab_v15_glm_2026-11-23a.log` (Spec-Probe).
V2-Zähler: `/v1/1cat/status` (`accepted_tokens` enthält den Bonus-Token, „angenommen je Runde" = `accepted_tokens − rounds`, damit gleich der vLLM-Zählung). Der V2-Zähler `draft_accepted` blieb in diesen Läufen null (Fehler im PP-Zählpfad, behoben in `16d9f2f9ca`); deshalb diese Rechnung.
Entwurf V2: INT8-Drafter (`drafter-pack-int8`), adaptive Prüflänge (Vorgabe), Sampling über den gemeinsamen Rejection-Schritt.

| Größe | Einheit, Richtung | V1 v18 | V2 | Log |
|---|---|---|---|---|
| Boot bis erste Antwort | s, weniger ist besser | — | 207 (3:27 min) | `arm-v2-spec.log` |
| Prefill 8687 Token | s, weniger ist besser | 3,75–3,79 (2310 tok/s) | 2,94 mit Entwurf (2959 tok/s), 2,78 ohne (3122 tok/s) | `arm-v2-spec.log`, `arm-v2-nospec.log` |
| Decode kurz greedy, 192 Token | tok/s, mehr ist besser | 48,4–49,3 (v18, 14. und 15.12.; v17c bis 50,8) (Historie 51,16) | 74,66 (63,4/74,7/74,8) | `arm-v2-spec.log` |
| Decode lang nach 8687 Token Prompt | tok/s, mehr ist besser | 57,5–66,4 (v18, Läufe vom 14. und 15.12.) | 71,9 | `arm-v2-spec.log` |
| Decode kurz ohne Spekulation | tok/s, mehr ist besser | 28,12 (35,6 ms/Token) | 34,01 (29,4 ms/Token), +21 % | `arm-v2-nospec.log` |
| Spec-Probe greedy (16 Anfragen): angenommen je Runde | Token je Runde, mehr ist besser | 1,80 | 2,03 | `v2-spec/spec_probe.json` |
| Spec-Probe greedy: Rundenzeit | ms, weniger ist besser | 53,7 | 50,4 | dto. |
| Spec-Probe greedy: Decode | tok/s, mehr ist besser | 51,05 | 61,50 | dto. |
| AIfred-Sampling (T 1,0, top_p 1,0, min_p 0,1; V2 zusätzlich top_k 40): angenommen je Runde | Token je Runde, mehr ist besser | 1,35 | 1,36 | dto. |
| AIfred-Sampling: Rundenzeit | ms, weniger ist besser | 48,6 | 43,8 | dto. |
| AIfred-Sampling: Decode | tok/s, mehr ist besser | 45,6 | 50,06 | dto. |
| GSM8K, 30 Fragen: richtig | von 30, mehr ist besser | 29 | 29 (0 ungültig, 0 abgeschnitten) | `arm-v2-spec-b.log` |
| GSM8K-Decode | tok/s, mehr ist besser | 69,0–70,7 (Historie 70,73) | 81,17 | dto. |
| GSM8K-Annahmelänge | Token je Runde, mehr ist besser | 4,887 | 5,19 | dto. |
| Erstes Token, Prompt 31k | s, weniger ist besser | 11,6 | 8,5–10,1 | `arm-v2-spec.log`, `arm-v2-spec-b.log` |
| Erstes Token, Prompt 170k | s, weniger ist besser | 60,3–60,6 | 39,1–39,2 | dto. |
| Erstes Token, Prompt 283k | s, weniger ist besser | 102,7–103,2 | 68,6 | dto. |
| Erstes Token, Prompt 516 196 (derselbe Text wie V1) | s, weniger ist besser | 193,3–194,2 | 138,6 | `arm-v2-d.log` |
| Decode je Runde bei 516 196 Token | ms, weniger ist besser | 63,1–74,1 (v18, Läufe vom 14. und 15.12.) | 66,1 (56,4 tok/s gegen 43,3–59,6) | dto. |
| Erstes Token, Prompt 573k / 1,03 Mio | s, weniger ist besser | (über V1-Maximalkontext) | 164,2 / 365,4 | `arm-v2-spec-b.log`, `arm-v2-spec.log` |
| KV-Kapazität | Token, mehr ist besser | 578 996 | 1 051 712 (INT8 je Token und Kopf), `max_context` 1 048 576 | Stage-Logs `~/.cache/1cat/logs/glm53-pp5/` |
| `memory.used` Spitze Karte 0/1/2/3/4 (Boot + Messung) | MiB, weniger ist besser | 47 775–47 895 / 30 028–30 410 / 45 853–46 525 / 30 084 / 30 050–30 450 | 47 803 / 31 824 / 46 361 / 31 124 / 31 156 (ohne Entwurf 47 537 / 31 776 / 43 763 / 30 992 / 30 992) | `arm-v2-spec.log`, `arm-v2-nospec.log` |

Kontrolllauf V2 (Qualitätsfragen von Hand gelesen): motor, zug (84 km/h), logik (David, Ben), code_bug, summary (zwei Sätze), english richtig; kuanda weist die Person
zurück (bestanden); prime endet wie in V1 bei 1500 Token (Länge), Code bis dahin richtig. Texte weichen im Wortlaut von V1 ab (greedy-Numerik), inhaltlich gleichwertig.
Wiederholbarkeit: Schrittzahlen im Langkontext in beiden Läufen gleich (112/92/102), Erstes-Token-Zeiten 39,17/39,12 und 68,6/68,6 s.

Hinweise zur Lesart: (1) Decode kurz hängt vom Text ab (Eisenbahn-Prompts), maßgeblich sind die Spec-Probe und GSM8K. (2) Die V1-Werte der Spec-Probe stammen aus
dem letzten V1-Lauf mit genau dieser Probe (v15, ohne top_k); ein V1-v18-Arm mit top_k 40 kommt mit der A/B zur Produktionsumstellung. (3) Ein erster V2-Langkontextlauf
nannte 573k statt 516k Token: kein Tokenizer-Unterschied, sondern ein anderer Text (die Probe `LONGCTX_EXTRA` schneidet nicht auf ein Limit, V1s Maximalprompt wird von
`fitted()` auf `max_model_len − 400 = 523 888` gekürzt). Prüfung: Token-IDs von V2-`/tokenize` und HF-Tokenizer der V1-venv sind auf zehn Texten (Markdown, Python,
Deutsch, Ziffern, Unicode, Whitespace, Sondertoken, Wiederholungen), roh und mit Chat-Template, identisch; mit Limit 523 888 zählt V2 genau 516 196 Token wie V1.
(4) Übergaben zwischen den Stufen kosten im Serve-Pfad 0,25–0,27 ms je Hop (Profil, `v2-vs-v1/v2-prof/logs`), die 0,56 ms des Rigs sind eine Obergrenze.

### GLM-5.3-Flash V2 in C1 (PP3, TP 1/2/2, mit Bildteil), Abnahme 23.12.2026

Kopf a3ddb4bffa, Stück 1024, Entwurf an; volle Tabelle und Einschränkungen: `v2-build/c1-r15/ERGEBNIS.md`, Rohdaten `v2-build/c1-r15/abnahme/1223-0810/`.
Kein A/B gegen PP5: anderer Codestand, PP5 mit Stück 2048, je ein Boot.

| Größe | Einheit, Richtung | V2 PP5 (20.12.) | V2 C1 |
|---|---|---|---|
| Prefill 8687 Token | s, weniger ist besser | 2,94 (2959 tok/s) | 5,81 (1494 tok/s) |
| Erstes Token 170k / 283k / 516 196 | s, weniger ist besser | 39,2 / 68,6 / 138,6 | 107,9 / 191,1 / 378,2 |
| Spec-Probe greedy | tok/s, mehr ist besser | 61,50 (50,4 ms je Runde) | 67,55 (44,4 ms je Runde) |
| Spec-Probe AIfred-Sampling | tok/s, mehr ist besser | 50,06 (43,8 ms je Runde) | 58,79 (39,1 ms je Runde) |
| Decode kurz greedy | tok/s, mehr ist besser | 74,66 (13,4 ms/Token) | 67,08 (14,9 ms/Token) |
| GSM8K, 30 Fragen | richtig; tok/s, mehr ist besser | 29; 81,17 | 29; 89,43 |
| KV-Kapazität | Token, mehr ist besser | 1 051 712 | 985 552 |

Offen: Prefill über der Grenze von 3,75 s; Profil läuft (`v2-build/c1-prof/`), Prefill-Überlappung für GLM noch nicht gebaut.

**Nachtrag 23.12., A/B nur #2082 (Tensorkerne für die INT8-Latent-Attention) in C1**, Reihenfolge P T P T, `v2-build/c1-tc/ab/1223-0927`:

| Größe | Einheit, Richtung | ohne | mit #2082 |
|---|---|---|---|
| Prefill 8687 Token | s, weniger ist besser | 5,78–5,85 (1485–1503 tok/s) | 4,61–4,68 (1856–1884 tok/s) |
| Prefill 67 698 Token | s, weniger ist besser | 40,68–40,69 (1664 tok/s) | 31,30–31,31 (2163 tok/s) |
| Decode kurz greedy | tok/s, mehr ist besser | 65,6–70,3 | 66,1–69,2 |
| Erstes Token 170k / 283k / 962k (kein A/B, Vergleich mit dem Abnahmelauf) | s, weniger ist besser | 107,9 / 191,1 / 807,96 | 83,84 / 147,45 / 659,61 |

Speicher je Karte gleich. Einzelheiten: `v2-build/c1-r15/ERGEBNIS.md`.

**Nachtrag 23.12., A/B Kopierweg des All-Reduce (`--comm-copy-path`, Zeilenstücke der KDA-Attention) in C1**, Kopf b0b0961ef5 samt #2082, Reihenfolge G K G K, `v2-build/c1-gesamt/ab/1223-1130`:

| Größe | Einheit, Richtung | ohne (G1 / G2) | mit (K1 / K2) |
|---|---|---|---|
| Prefill 8687 Token | s, weniger ist besser | 4,582 / 4,573 (1896 / 1900 tok/s) | 4,572 / 4,571 (1900 / 1901 tok/s) |
| Prefill 67 698 Token | s, weniger ist besser | 30,425 / 30,413 (2225 / 2226 tok/s) | 30,665 / 30,706 (2208 / 2205 tok/s) |
| Decode kurz greedy | tok/s, mehr ist besser | 68,51 / 68,19 (14,60 / 14,67 ms) | 68,59 / 68,61 (14,58 / 14,58 ms) |
| Erstes Token 170k / 283k / 962k (nur K2) | s, weniger ist besser | nicht gemessen | 79,0 / 133,2 / 485,7 |

Kein Gewinn im ganzen Modell, bei 64k 0,8 bis 1,0 % langsamer; der Schalter bleibt aus. Ursache wird profiliert (`v2-build/c1-prof2`).

**Nachtrag 23.12., A/B Stückgröße des Prefills in C1**, Kopf b0b0961ef5, Reihenfolge A B C A B C, `v2-build/c1-gesamt/ab/1223-1231`:

| Größe | Einheit, Richtung | 1024 ohne Kopierweg (A1 / A2) | 2048 mit (B1 / B2) | 2048 ohne (C1 / C2) |
|---|---|---|---|---|
| Prefill 8687 Token | s, weniger ist besser | 4,578 / 4,582 (1898 / 1896 tok/s) | 4,600 / 4,601 (1888 tok/s) | 4,826 / 4,826 (1800 tok/s) |
| Prefill 67 698 Token | s, weniger ist besser | 30,50 / 30,50 (2220 tok/s) | 27,48 / 27,52 (2463 / 2460 tok/s) | 29,31 / 29,31 (2310 tok/s) |
| Decode kurz greedy | tok/s, mehr ist besser | 68,54 / 68,20 (14,59 / 14,66 ms) | 68,29 / 68,26 (14,64 / 14,65 ms) | 69,04 / 69,25 (14,48 / 14,44 ms) |
| KV-Kapazität | Token, mehr ist besser | 987 856 | 913 936 | 913 936 |
| Erstes Token 170k / 283k / 888k (nur B2) | s, weniger ist besser | nicht gemessen | 70,2 / 118,6 / 397,4 | nicht gemessen |

Stück 2048 mit Kopierweg ist bei 64k 9,8 % schneller, bei kurzen Prompts gleich, kostet aber 7,5 % Kontext. Nicht übernommen (Peuqui: Kontext geht vor ein paar Sekunden Prefill); neue Bewertung nach dem Arbeitsbereich nach Bedarf.

### V2-Einzelkerne, 24.12.2026 (Mikrobenchmarks, kein Modelllauf)

**PR #2167, MoE-Router und W2 auf der V100**, main 3d6db352c4 gegen den PR, Zeit je Aufruf (Quelle: PR-Text, 120 Formen, 5 Prozesse je Karte auf drei V100):

| Form | Einheit, Richtung | main | PR #2167 |
|---|---|---|---|
| Router, I 128, 1 Zeile | µs, weniger ist besser | 6,81 | 6,39 |
| Router, I 128, 8 Zeilen | µs, weniger ist besser | 8,21 | 7,79 |
| FP8-W2, I 128, 1 Zeile | µs, weniger ist besser | 8,28 | 8,28 |
| NVFP4 gruppiert, H 2048, 8 Zeilen | µs, weniger ist besser | 31,95 | 31,96 |

**Aufmerksamkeit im Prefill mit Kopfbreite 256 (v37), PR #2169**, Basis Stand #1972, Verhältnis der Zeiten (weniger ist besser; `v2-build/turing-v37/pr-nativ/PR.md`):
RTX 8000, nativer Turing-Kern samt neuer Aufteilung gegen den Volta-Kern: 444 Formen, Median 0,691, bestes 0,392, schlechtestes 0,785.
V100, Volta-Kern nur mit neuer Aufteilung: 448 Formen, davon 68 um mehr als 1 % schneller (Median 0,924, bestes 0,594), der Rest innerhalb von 1 %.

**Nativer Turing-Router, PR #2171**, RTX 8000, Volta-Kern gegen nativen Turing-Kern, Verhältnis der Zeiten (weniger ist besser; `v2-build/turing-router/pr-nativ/PR.md`):
2306 Formen, Median 0,790, bestes 0,626, schlechtestes 0,9999. Falsche Expertenauswahl bei fast gleichen Logits (Zeilen, weniger ist besser): gepackt 12085 gegen 9931, generisch 16596 gegen 13575.

**Nachtrag 24.12., kurzer Zwischentest von glm-neu in C1** (Kopf cf36e975d9, Paket `v2-build/glm-neu/bin-B`, Stück 2048, Prefill-Überlappung ab 1024, Kopierweg an, Entwurf mit 6 Schritten;
ein Boot, KEIN A/B; Rohdaten `v2-build/glm-neu/zwischentest/laeufe/1224-1757/`). Spalte 23.12.: Arm K2 aus `c1-gesamt`, für „erstes Token“ Prompts gleicher Art, am Ende verschieden lang.

| Größe | Einheit, Richtung | 23.12. (b0b0961ef5) | 24.12. (cf36e975d9) |
|---|---|---|---|
| Prefill 8687 Token, Median | s, weniger ist besser | 4,57 (1901 tok/s) | 3,88 (2239 tok/s) |
| Prefill rund 64k Token | tok/s, mehr ist besser | 2205 (67 698 Token) | 2976 (63 698 Token) |
| Decode kurz greedy, Median | tok/s, mehr ist besser | 68,61 (14,58 ms) | 67,94 (14,72 ms) |
| Erstes Token 170k / 283k | s, weniger ist besser | 79,0 / 133,2 | 57,25 / 95,31 |
| Erstes Token nahe Maximum | s, weniger ist besser | 485,7 (962k) | 339,86 (924 714 Token) |
| Decode nahe Maximum | tok/s, mehr ist besser | nicht notiert | 56,91 (17,6 ms/Token) |
| Kontext nach dem Laden | Token, mehr ist besser | 985 552 (Abnahmestand) | 929 616 |
| Speicherspitze Karte 0 bis 4 | MiB, weniger ist besser | 46927 / 31278 / 46679 / 31314 / 30830 (Abnahmestand) | 47079 / 31468 / 46667 / 31570 / 30778 |

Qualitätsfragen 8 von 8 und Bilder 7 von 7 händisch gelesen, in Ordnung (prime und die Frage mit zwei Bildern enden am Tokenlimit im Denkblock, bis dahin richtig; kuanda zurückgewiesen). Keine Fehler in den Logs.
Noch 0,13 s über der Grenze von 3,75 s für 8,7k Token; es fehlen die nativen Kerne MX32, MXFP8-Kopf, wq_b, D4, G-1, G-2.

**Nachtrag 26.12., große Abnahme von GLM-5.3-Flash V2 in C1** (Kopf e04b4fdbb5, je ein Boot, KEIN A/B; Vergleich: Paket f27db29e15 vom 25.12.; Rohdaten `v2-build/glm-abnahme/final/laeufe/`,
Übersicht `GESAMT-abnahme-1226-0257.md`). Die parallelen Werte vom 25.12. waren Warteschlange (eine Anfrage erlaubt), kein Parallelbetrieb.

| Größe | Einheit, Richtung | 25.12. (1 Anfrage) | 26.12. (1 Anfrage) | 26.12. (3 Anfragen, hicache 2 GB) |
|---|---|---|---|---|
| Kontext nach dem Laden | Token, mehr ist besser | 929 616 | 1 048 576 | 1 012 576 |
| Prefill 8687 Token | s, weniger ist besser | 3,87 (2245 tok/s) | 3,87 (2245 tok/s) | 3,89 (2236 tok/s) |
| Prefill 63 698 Token | s, weniger ist besser | 21,39 (2978 tok/s) | 21,43 (2972 tok/s) | 21,46 (2969 tok/s) |
| Decode kurz, Median | tok/s, mehr ist besser | 74,96 (13,3 ms) | 77,31 (12,9 ms) | 77,42 (12,9 ms) |
| Decode nach 8,7k Token, Median | tok/s, mehr ist besser | 88,79 (11,3 ms) | 91,17 (11,0 ms) | 91,19 (11,0 ms) |
| Kurze Fragen, 1 / 2 / 3 gleichzeitig, alle Antworten | tok/s, mehr ist besser | 67,54 / 68,09 / 68,60 | nicht gemessen | 70,13 / 113,18 / 126,32 |
| Prompts 8,7k, 1 / 2 / 3 gleichzeitig, alle Antworten | tok/s, mehr ist besser | 35,67 / 35,07 / 35,93 | nicht gemessen | 36,04 / 43,60 / 45,25 |
| Eine laufende Antwort neben fremdem Prompt (59 877 Token) | tok/s, mehr ist besser | nicht gemessen | nicht gemessen | 1,81 (4 Runden), 5,72 (16 Runden) |
| Fremder Prompt dabei, allein 20,45 / 20,62 s | s, weniger ist besser | nicht gemessen | nicht gemessen | 25,40 (4 Runden), 27,03 (16 Runden) |

**Nachtrag 26.12., laufende Antworten neben einem fremden Prompt (59 877 Token), Einstellungen der Schalter** (GLM-5.3-Flash V2 in C1, Kopf e04b4fdbb5, höchstens 3 Anfragen, je ein Boot mit zwei
Durchgängen, KEIN A/B; Rohdaten `v2-build/glm-abnahme/final/laeufe/misch-*/`, je `TABELLE.md`). Kontext in allen drei Läufen 1 012 576 Token. Angaben für 1 / 2 laufende Antworten.

| Einstellung | Decode je Antwort währenddessen, tok/s (mehr ist besser) | längste Lücke, s (weniger ist besser) | fremder Prefill, s (weniger ist besser) | derselbe Prompt allein, s (weniger ist besser) |
|---|---|---|---|---|
| `--decode-yield-rounds 16` | 5,77 (173,4 ms) / 6,37 (156,9 ms) | 5,71 / 5,63 | 26,85 (2219 tok/s) / 27,67 (2157 tok/s) | 20,26 (2956 tok/s) |
| `--prefill-burst-chunks 4 --decode-yield-rounds 16` | 8,18 (122,3 ms) / 9,47 (105,6 ms) | 3,78 / 3,79 | 31,67 (1881 tok/s) / 32,99 (1808 tok/s) | 20,29 (2951 tok/s) |
| `--prefill-burst-chunks 4 --decode-yield-rounds 32` | 14,07 (71,1 ms) / 16,02 (62,4 ms) | 3,77 / 3,80 | 35,50 (1679 tok/s) / 37,94 (1573 tok/s) | 20,27 (2955 tok/s) |

Ohne fremden Prompt laufen dieselben Antworten mit 82,00 bis 82,37 (eine) und 72,50 tok/s (zwei, je Antwort). Die beiden Durchgänge je Boot unterscheiden sich um höchstens 0,2 tok/s;
die zweite Hälfte der Kette (Boots in umgekehrter Reihenfolge) ist deshalb entfallen.

**Nachtrag 27.12., GLM-5.3-Flash V2 in C1: native Turing-MoE-Kerne** (neu 003a45b010 gegen alt e04b4fdbb5, A/B/A/B, je Boot höchstens 3 Anfragen, `--hicache-gb 2`, 4 Stücke je Schub, 32 Runden;
Rohdaten `v2-build/glm-abnahme/final/laeufe/`, Übersicht `GESAMT-kerne-1227-0700.md`)

| Größe | Einheit, Richtung | neu 04:21 | alt 05:15 | neu 05:59 | alt 06:38 |
| --- | --- | --- | --- | --- | --- |
| Decode kurz, Median | tok/s, mehr ist besser | 77,98 (12,8 ms) | 76,82 (13,0 ms) | 77,73 (12,9 ms) | 76,64 (13,0 ms) |
| Decode nach 8,7k Token | tok/s, mehr ist besser | 91,74 (10,9 ms) | 91,38 (10,9 ms) | 91,56 (10,9 ms) | 91,12 (11,0 ms) |
| Prefill 8 687 Token | s, weniger ist besser | 3,87 (2 243 tok/s) | 3,88 (2 237 tok/s) | 3,87 (2 243 tok/s) | 3,88 (2 238 tok/s) |
| Prefill 63 698 Token | s, weniger ist besser | 21,50 (2 963 tok/s) | 21,44 (2 971 tok/s) | 21,37 (2 981 tok/s) | 21,40 (2 977 tok/s) |
| Erstes Token bei 1 007 708 Token | min, weniger ist besser | 6:16 (2 679 tok/s) | 6:17 (2 669 tok/s) | 6:16 (2 679 tok/s) | 6:17 (2 669 tok/s) |
| Decode nahe dem Maximum | tok/s, mehr ist besser | 78,12 (12,8 ms) | 78,19 (12,8 ms) | 78,55 (12,7 ms) | 78,26 (12,8 ms) |
| Kurze Fragen, 2 gleichzeitig, gesamt | tok/s, mehr ist besser | 113,16 | 112,49 | 112,94 | 112,60 |
| Kurze Fragen, 3 gleichzeitig, gesamt | tok/s, mehr ist besser | 123,12 | 126,49 | 122,98 | 126,52 |

Die letzte Zeile hängt am Scheduler, nicht am Kern: Eine kurze Frage wartete 1,47 s statt 0,61 s auf ihr erstes Token, weil ein kleiner Prompt nach einem fremden Prefill fest 1,5 s abwartet.

**Nachtrag 02.01.2027, GLM-5.3-Flash V2 in C1: Produktionspaket** (`v2-prod`, ff03bfefd7d, je ein Boot, kein A/B/A/B; höchstens 3 Anfragen, `--hicache-gb 2`, 4 Stücke je Schub, 32 Runden;
Rohdaten `v2-build/glm-m-boot/prod-umstellung/kontrolle/0102-1126`, `v2-build/glm-m-boot/n0101-abnahme/abnahme-x3/0102-1004`, Vergleich `v2-build/glm-neu-main/abnahme/laeufe/`)

| Größe | Einheit, Richtung | Paket 02.01. | Abnahme x3 02.01. | 25.12. (f27db29e15) |
| --- | --- | --- | --- | --- |
| Kontext | Token, mehr ist besser | 1 035 792 | 1 035 792 | 882 304 |
| Prefill 8 687 Token | s, weniger ist besser | 3,36 (2 587 tok/s) | 3,36 (2 584 tok/s) | 3,87 (2 245 tok/s) |
| Prefill 63 698 Token | s, weniger ist besser | 18,54 (3 435 tok/s) | 18,50 (3 444 tok/s) | 21,39 (2 978 tok/s) |
| Decode kurz, Median | tok/s, mehr ist besser | 82,18 (12,2 ms) | 81,77 (12,2 ms) | 74,96 (13,3 ms) |
| Decode nach 8,7k Token | tok/s, mehr ist besser | 98,08 (10,2 ms) | 98,04 (10,2 ms) | 88,79 (11,3 ms) |

Langkontext bei 1 043 166 Token mit einer Anfrage (Arm x1): 45,6 ms je Runde, 110 Runden, 79,5 tok/s; am 26.12. 44,3 ms, 146 Runden, 61,7 tok/s. Das Tempo nahe dem Maximum schwankt also mit der Annahme, nicht mit der Rundenzeit.
