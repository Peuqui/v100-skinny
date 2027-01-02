# Betriebsstand v100-skinny

**Arbeitsplan Oktober 2026 (Recherche 02.10.) vor „Offene Punkte“. Stand 2026-09-11 abends, Punkt 6 aktualisiert 2026-09-15 spät, Flash-Next-Betriebspunkt 2026-09-23 spät (PP4, Punkt 40).** Dieses Dokument beschreibt, WIE der Stack heute
läuft. Warum er so läuft, steht in `docs/journal/` — jede Zeile hier trägt einen
Verweis. Übergabeaufträge stehen in `HANDOVER.md`, Upstream-Beiträge in
`upstream-contrib/`.

Reihenfolge für eine neue Instanz: dieses Dokument, dann `HANDOVER.md`. Die
Logbücher im Journal sind chronologisch und groß — sie beantworten „warum ist es
so", nicht „wie ist es".

---

## Nachtrag 02.01.2027: GLM läuft im Betrieb auf V2 (Paket `v2-prod`, ff03bfefd7d, Tag `verified-2027-01-02-v2-glm-prod`)
Eintrag `GLM-5.3-Flash-320B-A18B-NVFP4-DFlash2-v2` in llama-swap: C1, höchstens drei Anfragen, `--hicache-gb 2`, 4 Stücke je Schub, 32 Runden. Der V1-Eintrag bleibt, bis AIfred V2-Einträge lesen kann. Seit dem dauerhaften Eintragen nicht erneut gebootet.
Abnahme (vier Arme an 706e3bad4a2) und Kontrolllauf des Pakets ohne Abbruchkriterium, `quality.json` beider Läufe bytegleich. Kontrolllauf: Kontext 1 035 792 Token, Prefill 8,7k 3,36 s (2 587 tok/s), 64k 18,54 s (3 435 tok/s), Decode kurz 82,18 tok/s (12,2 ms), nach 8,7k Token 98,08 tok/s (10,2 ms).
Bekannt: `prime` endet am Längenlimit von 3000 Token. Der Messwert „Decode nahe dem Maximum“ (58,47 tok/s) ist eine Stichprobe von 128 Token und hängt an der Zahl der Entwurfsrunden; die Langkontext-Messung des Arms x1 bei 1 043 166 Token hat 45,6 ms je Runde und 79,5 tok/s (26.12.: 44,3 ms und 61,7 tok/s).
Rücksprung: `~/.cache/prod-switch-2026-09-29/config.yaml.vor-glm-v2-2027-01-02` und `v2-prod-vor-2027-01-02` daneben. Rohdaten `v2-build/glm-m-boot/prod-umstellung/kontrolle/0102-1126` und `v2-build/glm-m-boot/n0101-abnahme/abnahme-*`.

## Nachtrag 01.01.2027: andere Texte bei gleichzeitigen GLM-Anfragen sind Rundung, kein Fehler
Ohne Präfix-Cache belegt: Die Abweichung entsteht nur im gemeinsamen Prefill mehrerer Prompts (andere Zeilenzahl, 27 von 46 Messpunkten rechnen zeilenabhängig). Decode und Prüfschritt rechnen in C1 bei bis zu drei Anfragen je Schritt genau eine (`pp_worker/radix_sync.rs`, `plan_micro_batches`). Alle 10 beobachteten Textfassungen Token für Token
nachgestellt; andere Inhalte der Nachbaranfragen ändern 0 Zeilen. Ein Prompt je Prefill-Schritt würde ohne Präfix-Cache gleiche Texte geben, Kosten bei drei kurzen Prompts einmalig rund 83 ms (Summe der Stufen); nicht umgesetzt. Nicht gemessen: gemeinsamer Prefill über 2048 Token und der Fall mit Präfix-Cache. Einzelheiten `v2-build/review/parallel-abweichung/STAND.md`.

## Nachtrag 01.01.2027: GLM aus der PR-Serie mit Präfix-Wiederverwendung (S37, #2524, 1d8aafa39c7), noch NICHT Produktion
Vier Boots in C1 (mit und ohne Entwerfer, mit und ohne Präfix-Cache), je ein Boot, kein A/B/A/B; Modelllauf an bd229e404db (außerhalb der Tests nur Kommentare und der Wortlaut einer Meldung anders). Zeit bis zum ersten Token mit Entwerfer, mit gegen ohne Cache (weniger ist besser):
rund 29 800 Token wiederholt 0,10 bis 0,12 gegen 11,77 bis 11,84 s, andere Frage am Ende desselben Dokuments 3,91 bis 3,95 gegen 11,78 bis 11,84 s; 62 372 Token wiederholt 0,07 gegen 23,48 s. Ein Treffer gibt denselben Text wie die erste Rechnung (3 von 3 je Boot).
Kontext 1 035 792 Token mit und 973 568 ohne Entwerfer (Testpaket enthält den Bildteil, den erst #2430 einplant). Kartentests 98 von 98 je Kartenart. Rohdaten `v2-build/glm-m-boot/n0101-s37/`, Quellenliste `v2-build/glm-serie/schnitt3/S37/ENDPRUEFUNG.md`.

## Nachtrag 01.01.2027: GLM aus der PR-Serie spekuliert mit DFlash2 (S36, a982ce057e8), noch NICHT Produktion
Drei Boots in C1 (ohne, mit, ohne Entwerfer), je ein Boot, kein A/B/A/B; alle Schritte rc=0, Texte gelesen (5 von 8 Qualitätsfragen fehlerfrei; prime endet im Denkteil, zug mit falscher Zwischenzahl, kuanda mit falschem Parteigründer, in allen Boots gleich). Einzelanfragen und Qualitätsfragen in allen drei Boots zeichengleich; gleichzeitige Anfragen: 4 von 6 Texten
anders mit gegen ohne, 1 von 6 ohne gegen ohne (Ursache offen). Mit gegen ohne Entwerfer, Decode in tok/s (mehr ist besser): kurz 79,5 gegen 46,5, nach 8,7k Token 96,7 gegen 45,6, bei 1 041 602 Token 59,6 gegen 40,9.
Erstes Token (weniger ist besser): 8,7k 4,18 gegen 4,05 s, 64k 23,9 gegen 23,1 s, 1 041 602 Token 7:02 gegen 6:48 min. Gegen den alten Zielbaum vom 25.12. noch langsamer: Prefill 64k +11,5 %; Prefill-Überlappung (S41) fehlt noch.
Rohdaten `v2-build/glm-m-boot/n0101-s36/abnahme-{nospec,spec,nospec2}`.

## Nachtrag 30.12.2026: GLM aus der PR-Serie (S35, 722b282684a) läuft erstmals als ganze Pipeline, noch NICHT Produktion
Ein Boot in C1, drei Anfragen, ohne Spekulation, Präfix-Cache, Bilder und Überlappung (kommen mit S36 bis S41), kein A/B; die RTX-Bibliothek enthält die noch nicht gemergten S19-Kerne. Alle Schritte rc=0, Texte gelesen.
Decode 43,2 tok/s bei 170k, 39,8 tok/s bei 1 043 166 Token; dort erstes Token nach 6:51 min (2 538 tok/s). KV für 1 146 512 Token. Auf den V100 knapp: Karte 1 486 MiB und Karte 3 316 MiB frei.
Einzelheiten `v2-build/glm-serie/schnitt3/S35/STAND.md`, Rohdaten `v2-build/glm-m-boot/s35/abnahme/1230-0016`.

## Nachtrag 28.12.2026: GLM-Zielbaum auf main 008994d2ff2 (58e2dfb4cc) läuft voll durch, Hänger behoben, noch NICHT Produktion
Ein Boot in C1 mit der Einstellung des GLM-Eintrags (kein A/B), alle 13 Schritte rc=0, Rohdaten `v2-build/glm-abnahme/final/laeufe/ziel2/1228-0659`. Der Hänger bei Prefill-Schritten um 53 bis 63 Token (Sendeschranke
zählte die Zusatzspuren nur beim Empfänger) ist mit 58e2dfb4cca weg: chatprefix 29 Anfragen und die Probe mit 50 bis 66 Token ohne Hänger, der Fünf-Karten-Test scheitert ohne den Fix. Kontext 1 003 120 Token,
Prefill 64k 18,46 s (3 450 tok/s), Maximum 5:25 min (3 073 tok/s), Entwurfsrunde greedy 37,5 ms (77,21 tok/s). Alle acht Qualitätsantworten gelesen: Ergebnisse richtig, prime endet wie früher an 3000 Token, zug schreibt im
Zwischenschritt 3,46 periodisch statt 3,416 periodisch (Endergebnis 84 km/h stimmt; die Stände vom 25. bis 27.12. schrieben 3,4167). Vor der Produktion: GSM8K gegen den alten Stand und ein Abschlusslauf mit den eingereichten PR-Fassungen.
Die PR-Serie (41 Pakete) steht in `v2-build/glm-serie/schnitt3/PLAN.md`.

## Nachtrag 27.12.2026: GLM-5.3-Flash V2 in C1 mit nativen Turing-MoE-Kernen (003a45b010) abgenommen, noch NICHT Produktion

Vier Boots neu/alt/neu/alt gegen e04b4fdbb5 mit der Einstellung des Eintrags (drei Anfragen, `--hicache-gb 2`, 4 Stücke je Schub, 32 Runden), kein Abbruchkriterium, Texte und Bilder händisch gelesen.
Tempo praktisch gleich: Decode kurz 77,98/77,73 gegen 76,82/76,64 tok/s, Prefill 8,7k Token 3,87/3,87 gegen 3,88/3,88 s, Kontext 1 012 576 Token. Der Verdacht, die Bit-Ebenen der Expertenskalen
rechneten auf der RTX falsch, ist widerlegt (Fehler im Messprogramm; Bench 6/6 bytegleich, CPU-Referenz stimmt). 1Cat hat am 27.12. ein eigenes Turing-Backend gemergt (#2286, `csrc/sm75`):
Vor der GLM-PR-Serie wird je Baustein entschieden, welcher Kern bleibt (`v2-build/turing-main/LAGE.md`). Zahlen: `docs/journal/LEISTUNGSHISTORIE.md`, Rohdaten `v2-build/glm-abnahme/final/laeufe/GESAMT-kerne-1227-0700.md`.

## Nachtrag 26.12.2026: GLM-5.3-Flash V2 in C1, große Abnahme (e04b4fdbb5), noch NICHT Produktion

Drei Boots ohne Abbruchkriterium: 1 Anfrage, 3 Anfragen mit `--hicache-gb 2`, 3 Anfragen mit 16 Decode-Runden. Texte und Bilder händisch gelesen, in Ordnung. Kontext 1 048 576 Token bei
einer und 1 012 576 bei drei Anfragen. Offen: Prefill 8,7k Token 3,87 s, Peuquis Grenze ist 3,75 s; während eines fremden langen Prompts laufen Antworten fast nicht weiter (1,8 tok/s,
Lücken bis 5,7 s). Kette `glm-misch`: mit 4 Prefill-Stücken je Schub und 32 Decode-Runden
14 bis 16 tok/s je Antwort und Lücken bis 3,8 s, der fremde Prompt braucht dafür 36 bis 38 s statt 20 s allein (mit 16 Runden 8,2 bis 9,5 tok/s und 32 bis 33 s). Peuqui hat am 26.12. diese Einstellung mit
höchstens drei Anfragen für den GLM-Eintrag festgelegt (Vorlage `v2-build/glm-abnahme/final/eintraege/misch-b4-r32.yaml`); AIfred wird danach auf bis zu drei parallele Anfragen umgebaut. Zahlen: `docs/journal/LEISTUNGSHISTORIE.md` (letzter Abschnitt), Rohdaten `v2-build/glm-abnahme/final/laeufe/`.

## Nachtrag 24.12.2026: Qwen4-35B V2 liest die PLE-Tabelle von der NVMe

Alle vier Einträge `Qwen4-35B-A3B-FP8-RTX-v2`, `-hostmem`, `-split` und `-V100-v2` zeigen auf `~/.cache/1cat/packs/qwen4-tp2-nvme` (Tabelle `ple_ngram_fp8.bin`
als Kopie, 20 GB, bytegleich geprüft; der Rest sind Links auf `/mnt/speicher/1cat-packs/qwen4-tp2`). Grund: von der HDD nur 7,9 tok/s. Freigabe Peuqui, solange der
Platz reicht. Rücksprung: Pfad in den vier Einträgen zurückstellen (Sicherung `~/.cache/prod-switch-2026-09-29/config.yaml.vor-ple-nvme-prod`), dann die Kopie wegräumen.

## Nachtrag 24.12.2026: DFlash2-Zähler bei 1Cat gemergt (#2070 über #2174, main 517c8ed7c8), keine Änderung am Betrieb

1Cat hat unseren Commit 55818a58d0 aus #2070 zeilengleich über das Sammel-PR #2174 übernommen (Peuqui als Co-Autor, C-ABI 20400). Der Aufmerksamkeits-Kern des DFlash2-Drafters
führt seine Split-K-Zähler jetzt im Speicher des Aufrufers; zwei Sitzungen auf einer Karte können sich nicht mehr verzählen. Der Turing-Unterbau von #2070 ist nicht enthalten.

## Nachtrag 24.12.2026: Router-Korrektur bei 1Cat gemergt (#2167, main dc25bd30a7), keine Änderung am Betrieb

PR #2167 (Kopf 39888b1bb8, auf main 3d6db352c4) behebt falsche Ergebnisse, wenn zwei Streams einer V100 zugleich den MoE-Router oder das schmale W2 benutzen: Der Speicher dafür
gehört jetzt dem Aufrufer statt neun Variablen je Karte. Zahlen: `docs/journal/LEISTUNGSHISTORIE.md` (letzter Abschnitt). `v2-prod` läuft unverändert, ohne diese Korrektur.

## Nachtrag 23.12.2026: GLM-5.3-Flash V2 in C1 abgenommen, noch NICHT Produktion

C1 (PP3, TP 1/2/2, alle fünf Karten, Bildteil, Entwurf) läuft stabil, Qualität und Bilder händisch in Ordnung, Decode überwiegend schneller als V2-PP5. Der Prefill ist
zwei- bis 2,8-mal langsamer und verfehlt Peuquis Grenze (8,7k Token in 3,75 s, gemessen 5,81 s). Keine Umstellung, bevor das behoben ist. Zahlen: `docs/journal/LEISTUNGSHISTORIE.md`
(letzter Abschnitt), Einzelheiten `v2-build/c1-r15/ERGEBNIS.md`. Der Testeintrag ist aus llama-swap entfernt, die Packs liegen in `~/.cache/1cat/packs/glm53-c1/`.

## Laufzeitumgebung (seit 10.09. abends; Nachträge 13.09. und 14.09.)

**Nachtrag 20.12. nachmittags: Integrationsstand `fork-v2` b8f0a81f9e läuft aus `v2-prod`, zwei neue llama-swap-Einträge, erster Vergleich gegen V1 v18 (nichts an V1 umgestellt, kein Push).**
- **Release:** `onecat` und `lib1cat_sm70.so` aus b8f0a81f9e (Bibliothek aus `v2-build/cpp-glm-g2`, Thin-Tarball `v2-build/dist-g2/onecat-v2-2.3.0-linux-x86_64-sm70-thin.tar.gz`, per `install.sh` nach `v2-prod`; BUILD_INFO `verified-2026-12-19-v2-glm-pp5-ada-41-gb8f0a81f9eda`, RUNPATH `$ORIGIN/../lib`, `libnccl.so.2` unverändert). Alter Stand gesichert in `v2-build/v2-prod-backup-2026-12-20/`. Die PP5-Stufenpacks (`~/.cache/1cat/packs/glm53-pp5-s6`, Format unverändert) passen, kein Neupacken. Der Drafter liegt als Kopie von `drafter-pack-int8` unter `~/.cache/1cat/packs/glm53-dflash2-int8` (2,9 GB), `glm53-pp5-spec/` enthält nur Symlinks (`stage0`–`stage4` → s6, `dflash2` → Drafter).
- **llama-swap** (Sicherungen `~/.cache/prod-switch-2026-09-29/config.yaml.vor-glm-v2-integration-2026-12-20`, `…vor-v2-groups-prof-2026-12-20`, `…vor-prof-entry-weg-2026-12-20`): `GLM-5.3-Flash-NVFP4-PP5-v2` (v2-prod, `--mtp-steps 6`, adaptive Prüflänge ist Vorgabe, Sampling ohne Flag, `--max-concurrency 1 --gpu-memory-util 0.97 --embed-on-host`, Prefill-Chunk 2048, kurz 1024 bis 16384, Master 29571) und `GLM-5.3-Flash-NVFP4-PP5-v2-nospec` (`--mtp-steps 0`, Port 29572, Packs ohne Drafter). Beide jetzt Mitglied der exklusiven Gruppe `main` (die alten V2-Einträge fehlten dort). Karten 1,3,4,0,2. Die Einträge laufen neben V1 (Gruppenwechsel entlädt sich gegenseitig).
- **Vergleich gegen V1 v18** (Tabelle mit Einheit und Richtung in `docs/journal/LEISTUNGSHISTORIE.md`, Abschnitt 20.12.2026; Logs `v2-build/review/v2-vs-v1/`): Prefill 8,7k 2,94 gegen 3,75 s, Decode ohne Spekulation 34,0 gegen 28,1 tok/s, AIfred-Sampling 50,1 gegen 45,6 tok/s (Rundenzeit 43,8 gegen 48,6 ms), GSM8K-Decode 81,2 gegen 70,7 tok/s (gleich viele richtig), erstes Token bei 516 196 Token 138,6 gegen 193,3 s, KV 1,05 Mio gegen 0,58 Mio Token; Speicher auf den drei V100 etwa 1,0 bis 1,4 GiB mehr. Boot 3:27 min.
- **Tokenizer geprüft:** Eine scheinbare Abweichung (573k statt 516k Token für „denselben" Text) war ein Probe-Artefakt (anderer Text, kein Zuschnitt auf das Limit); V2-`/tokenize` und HF-Tokenizer der V1-venv liefern auf zehn Texten identische Token-IDs, mit Limit 523 888 zählt V2 genau 516 196.
- **Übergaben:** im Serve-Pfad 0,25–0,27 ms je Hop (Profil `ONECAT_PP_PROFILE`), die erhoffte Überlappung von 0,5–1,0 ms gibt es nicht; kein Commit.
- **Statuszähler behoben (Commit `16d9f2f9ca` auf dem Zweig `glm-g2c`, nicht gepusht; `v2-prod` läuft noch ohne den Fix):** Der PP-Scheduler wird mit `mtp_steps = 0` gebaut (der Spekulator sitzt in den Stufen), `commit_pp_spec_step` nahm aber diese Zahl als Entwurfslänge: `draft_proposed`/`draft_accepted`/`draft_delivered` blieben bei jeder PP-Spekulation null, `rounds_by_k` zeigte die feste `--mtp-steps`. Jetzt melden die Stufen die Prüflänge je Folge (`PpStepResult::verify_len_per_seq`), gezählt wird je Folge mit `k = Prüflänge − 1`. Live auf GLM PP5 (greedy, 174 Runden): vorgeschlagen 872 (= Summe k · `rounds_by_k`), angenommen 504, geliefert 493, geprüft 678 (= angenommen + Runden). Einzelknoten-MTP zählte schon richtig. Tests ohne Karte grün (`cargo test --release --workspace`), clippy, fmt, Hygiene ohne Befund.
- **Offen:** frischer V1-v18-Arm mit top_k 40 für die A/B zur Produktionsumstellung; Release-Paket mit dem Zähler-Fix neu bauen, wenn `v2-prod` ohnehin erneuert wird.

**Nachtrag 19.12. nachts: V2-GLM-5.3 nach dem Port-Paket (fork-v2 8a7f92d, S6-Pack, INT8-KV) im Kontrolllauf bestanden, ohne Spekulation.**
- **Port-Paket:** Integrationsbaum aus den Port-Zweigen, Prüfrunde und drei Fix-Zweigen (Kernel, Rust-Kern, Modelle/Tests).
  - Abnahme 4: Bau, ctest, fmt, clippy, audit-ptx, Hygiene grün. Rust auf V100 und RTX je 1047 bestanden, rot nur die acht Tests ohne Daten. 5-Karten-Tap-Test 4/4.
  - `fork-v2` vorgespult. Release nach `v2-prod` installiert (BUILD_INFO 8a7f92d83f9d; alter Stand `~/.cache/prod-switch-2026-09-29/v2-prod-vor-2026-12-19/`). Lokaler Tag `verified-2026-12-19-v2-glm-pp5-s6`, nicht gepusht.
- **Eintrag `GLM-5.3-Flash-NVFP4-PP5-v2`:** `ONECAT_PP_PACK_DIR` zeigt auf `/mnt/speicher/1cat-packs/glm53-pp5-s6/stage%s` (Sicherung `config.yaml.vor-glm-v2-s6-2026-12-19`). Planer: INT8-KV, Engpass Stufe 0 mit 34 484 Blöcken = **551 728 Token** bei 4 Plätzen (17.12.: 252k), Prefill-Stück 4096, Präfix-Cache an.
- **Laden:** 41:03 min, weil das Pack auf der HDD liegt (WD30EFRX, 5 Leser zusammen ~100 MB/s; am 17.12. lud V2 noch von der NVMe in 197 s).
  - Boot 1 brach am globalen `healthCheckTimeout` 900 s ab. llama-swap v269 kennt den Schlüssel nur global, die Werte je Eintrag sind wirkungslos.
  - Zwischenlösung: global 3600 (Sicherung `config.yaml.vor-healthcheck-3600-2026-12-19`).
  - Richtige Lösung: Pack auf die NVMe (165 G; Peuqui entscheidet).
- **Kontrolllauf:** `v2-build/validate_glm_v2_2026-12-19.sh`, Log `v2-build/review/validate_glm_v2_2026-12-19.log`.

  | Größe | V2 19.12. | V2 17.12. | V1 v18 (DFlash2) |
  |---|---|---|---|
  | Prefill 8 687 Token (s, weniger ist besser) | 4,21 s = 2 065 tok/s | 4,58 s | 3,76 s = 2 310 tok/s |
  | Decode kurz (tok/s, mehr ist besser) | 33,16 tok/s = 30,2 ms/Token | 32,4 tok/s | 48,45 tok/s |
  | Decode lang nach 8 687 Token (tok/s, mehr ist besser) | 32,55 tok/s = 30,7 ms/Token | 32,0 tok/s | 60,72 tok/s |

  Langkontext, erstes Token (s, weniger ist besser) / Decode (tok/s, mehr ist besser):

  | Prompt | V2 19.12. | V1 v18 |
  |---|---|---|
  | 31k | 8,72 s / 32,4 tok/s | 11,62 s |
  | 170k | 36,55 s / 30,7 tok/s | 60,34 s; 17.12.: 82,1 s |
  | 283k | 63,30 s / 29,1 tok/s | 102,92 s |
  | 543k | 137,93 s / 26,7 tok/s = 37,5 ms | 516k: 193,70 s / 43,3 tok/s |

  - **GSM8K** 29/30, wie V1.
  - **Robustheit 5/5**, auch Denkmodus abschaltbar.
  - **Qualitätsfragen händisch gelesen:** Motor, Zug (84 km/h), Logik, Code-Fehler, Zusammenfassung (zwei Sätze) und Englisch (drei Sätze) richtig. Kuanda ohne Erfindung zurückgewiesen (bestanden). Prime endet wie V1 nach 1500 Token im Denken.
  - **Reasoning-Probe** zeichengleich zu V1.
  - **Speicherspitzen** (MiB): 0=47 969 1=32 020 2=43 739 3=31 572 4=31 572.
- **P0: V1 v18 ohne Spekulation**, dieselben Sonden.
  - Eintrag `GLM-5.3-Flash-V1-P0-nospec-vllm` mit eigenen Caches `*-glm-p0nospec-2026-12-19`. Sicherung `config.yaml.vor-glm-v1-p0-nospec-2026-12-19`. Log `v2-build/review/p0_glm_v1_nospec_2026-12-19.log`.
  - **Ergebnisse V1 ohne Spekulation:**
    - Prefill 8 687 Token 3,75 s = 2 316 tok/s, V2 also +12 % langsamer.
    - Decode kurz 28,12 tok/s = 35,6 ms/Token, V2 +18 % schneller.
    - Decode lang nach 8 687 Token 27,94 tok/s = 35,8 ms, V2 +16,5 %.
  - **Langkontext V1** (erstes Token in s, weniger ist besser / Decode in tok/s, mehr ist besser): 31k 11,99 s / 27,8; 170k 60,34 / 27,3; 283k 102,71 / 27,2; 516k 193,5 / 26,9.
    - Gegen V2: Decode 30,7 / 29,1 / 26,7 (bei 543k).
  - GSM8K 29/30, Robustheit 5/5. Speicherspitzen (MiB) 0=47 853 1=30 352 2=43 653 3=30 084 4=30 552.
  - **Laden:** V1 lädt ebenfalls von der HDD, 1244–1456 s je Stufe. Der Checkpoint liegt seit 17.12. nur noch auf /mnt/speicher; am 15.12. war der V1-Boot nach 443 s bereit. Das betrifft auch die Startzeit der Produktion.
- **Etappe-1-A/B Prefill-Stück:** Kette `v2-build/chain_glm_v2_chunk_2026-12-19.sh`, Log `v2-build/review/chain_glm_v2_chunk_2026-12-19.log`. Je ein Arm; der 4096-Arm ist der Kontrolllauf.

  | `--prefill-chunk` | Prefill 8 687 Token (s, weniger ist besser) | erstes Token 31k / 170k / 283k (s, weniger ist besser) | größter Prompt: erstes Token (s, weniger ist besser) / Decode (tok/s, mehr ist besser) | max. Kontext bei 4 Plätzen |
  |---|---|---|---|---|
  | 1024 | 2,84 s = 3 054 tok/s | 8,76 / 43,15 / 76,28 | 1 031 293 Token: 391,3 s / 22,7 | 1 048 576 (67 285 Blöcke) |
  | 2048 | 3,20 s = 2 713 tok/s | 8,23 / 38,08 / 67,05 | 1 031 293 Token: 354,8 s / 22,7 | 1 048 576 (66 367 Blöcke) |
  | 4096 | 4,21 s = 2 065 tok/s | 8,72 / 36,55 / 63,30 | 543 308 Token: 137,9 s / 26,7 | 551 728 (34 484 Blöcke) |

  - Decode in allen Armen gleich: 33,2 tok/s kurz, 32,8 lang. GSM8K je 29/30.
  - **Kurzer Prompt:** Kleine Stücke laufen über die fünf Stufen gestaffelt; mit 1024 ist V2 24 % schneller als V1 (3,75 s).
  - **Speicher:** Die Puffer für 4096 kosten die Hälfte des KV-Pools. Mit 1024 oder 2048 erreicht GLM den vollen Kontext von 1 048 576 Token.
  - **Folgerung:** Stückwahl nach Promptlänge (B5) wieder aufgenommen, Zweig `glm-adaptive-chunk`.
- **B5 abgenommen, Haupteintrag umgestellt (07:42).** fork-v2 8ea9bf1 (`--short-prompt-chunk`/`--short-prompt-threshold`), Tag `verified-2026-12-19-v2-glm-pp5-ada` (lokal).
  - Eintrag `GLM-5.3-Flash-NVFP4-PP5-v2`: `--prefill-chunk 2048 --short-prompt-chunk 1024 --short-prompt-threshold 16384`.
  - Pack auf der NVMe `~/.cache/1cat/packs/glm53-pp5-s6`. Das HDD-Original bleibt als Sicherung.
  - **Boot:** 195 s statt ~41 min.
  - **Kontrolllauf** `v2-build/review/validate_glm_v2_ada_2026-12-19/`: Prefill 8 687 Token 2,81 s = 3 095 tok/s (V1 v18 ohne Spekulation 3,75 s); Decode kurz 33,00 tok/s (30,3 ms), lang 32,80 tok/s. GSM8K 29/30, Robustheit 5/5. Die Qualitätstexte sind von Hand gelesen und in Ordnung (Kuanda: keine erfundene Person; die Primzahl-Aufgabe läuft wie bei V1 im Denken an die Längengrenze).
  - **Langkontext** (erstes Token in s / Decode in tok/s): 31k 7,74 / 32,6; 170k 38,08 / 31,0; 283k 67,0 / 29,5; 1 031 293 Token 355,0 / 22,7. Kontext 1 048 576.
  - **GPU-Spitzen** in MiB: 0 = 47 489, 1 = 31 772, 2 = 43 783, 3 = 31 060, 4 = 31 060.
  - **Arm „kurz 512“** (`review/chain_glm_v2_ada_nvme_2026-12-19.log`): Prefill 2,92 s, sonst gleich. Kein Gewinn, deshalb kurz 1024.
  - **Entschieden (Peuqui):** 4096 nicht. Es bringt 2 bis 4 s bei langen Prompts und kostet 500k Token Kontext. Den Engpass zeigt Portliste B5b: Stufe 0, die Schichtaufteilung ist schon optimal, der Hebel ist der Zwischenspeicher.
  - **Testeinträge entfernt** (P0-nospec, c1024/c2048, ad*). Sicherungen `config.yaml.vor-testeintraege-raus-2026-12-19` u. a.
  - **Platz:** Aufgeräumt wurden ~93 G (Bauordner gemergter Bäume, Testausgaben, Papierkörbe, `manual/glm5-test`). Mit dem Pack sind auf `/` noch 44 G frei.
  - **healthCheckTimeout:** bleibt global 3600, weil der V1-GLM-Checkpoint auf der HDD liegt (Laden 21 bis 24 min).
- **Nächste Schritte:** P7 (DFlash2 im V2-Runner; V1 v18 Decode kurz ~51 tok/s mit DFlash2 gegen V2 33 ohne), B5b (Zwischenspeicher Stufe 0), nsys-Profil des kurzen Prefills. Bestandsaufnahme Mistral 5 Nano: `v2-build/nano-inventur/BESTANDSAUFNAHME.md`.

**Nachtrag 17.12. spätabends: V2-GLM-5.3 PP5 bootet, Ausgangsmessung (Kontrolllauf wie V1), zwei Korrekturen; Peuqui: V1-Verfahren gesammelt portieren, Abnahme erst am Schluss.** Eintrag `GLM-5.3-Flash-NVFP4-PP5-v2` (fork-v2 cad78e2 aus `v2-prod`, Karten 1,3,4,0,2, Aufteilung 10/7/7/11/10, `--max-concurrency 4 --gpu-memory-util 0.97 --mtp-steps 0 --embed-on-host`, FP16-KV, FP8-Expertenskalen), Engpass Stufe 0 mit 15 953 Blöcken = 255 232 Token (V1: 524 288), Laden 197 s (pread). Kontrolllauf `v2-build/validate_v2_glm_2026-12-17.sh` (Sonden wie `validate_prod_wheel_2026-12-15_run.sh`, ohne Bildteil), Ergebnisse `v2-build/results/validate_v2_glm_2026-12-17/`; Vergleich mit V1 v18 (`validate_rel_glm_2026-12-15.log`, DFlash2 k6): Prefill 8 687 Token 4,58 s = 1 897 tok/s (V1 3,76 s = 2 310 tok/s, −18 %); Decode kurz 32,4 tok/s = 30,8 ms/Token ohne Spekulation (V1 48,5 tok/s mit DFlash2); Decode lang nach 8 687 Token 32,0 tok/s = 31,3 ms (V1 60,7); Langkontext erstes Token / Decode: 31k 14,2 s / 31,9 tok/s (V1 11,6 s), 170k 82,1 s / 29,7 tok/s = 33,7 ms (V1 60,3 s), 247k 132,1 s / 28,4 tok/s (V1 bei 283k 102,9 s), 252k (Maximum) 137,9 s / 28,3 tok/s = 35,3 ms; GSM8K 29/30 (V1 29/30), 31,4 tok/s. Qualität händisch gelesen: Motor, Zug (84 km/h), Logik, Code-Fehler, Zusammenfassung, Englisch richtig; Kuanda zurückgewiesen (bestanden); Prime endet wie V1 nach 1500 Token im Denken; die doppelte Motor-Antwort mit Zwischentext hat V1 genauso. Robustheit 4/5: Denkfeld, Werkzeugaufruf, zwei gleichzeitige Anfragen, nach Abbruch weiter; FEHL „Denkmodus abschaltbar“: GLMs Template endet immer auf `<think>`, V2 trennte bei `enable_thinking: false` nicht mehr → behoben in `eb214ed` (eine gemeinsame Regel `resolve_reasoning_parse` für Chat, Anthropic und Responses statt drei Kopien; Prompt öffnet `<think>` → trennen). Präfix-Cache bei GLM aus (Runner stellt den rekurrenten Zustand noch nicht wieder her). `139c752`: Planer-Fehler „insufficient VRAM for KV cache“ nennt bei PP die Engpass-Stufe und ihre Karte. Tests onecat-plan 101/0, onecat-serve 238/0, fmt/clippy grün; nicht installiert (nächste `v2-prod`-Installation). Speicherspitzen MiB: 0=47 521 1=31 630 2=43 593 3=30 720 4=30 720. Nebenbei `llama-stats` (MiniPCLinux 0f6e6ba): V2-Einträge zeigen wieder Kontext in Token, Prompt/Decode-Zähler und den richtigen Status. Peuqui 17.12. abends: alle bewährten V1-Verfahren nach V2 portieren (freigegeben auch Skalen-Bit-Ebenen und FP8-MLA-KV), je Port ein Commit und Kernprüfung auf der Zielkarte, Kontrolllauf und A/B erst am Schluss; Packformat-Änderungen bündeln und die Packs einmal komplett neu erzeugen (17.12. gemessen etwa 47 min für fünf Stufen).
**Nachtrag 16.12. nachts (2): Roofline-Bilanz V2 (Qwen4-35B-A3B-FP8, TP2) — wie nah an der Hardwaregrenze?** Datenblattspitzen: V100-PCIe 900 GB/s, ~112 TFLOPS fp16-Tensor; RTX 8000 672 GB/s, 130 TFLOPS fp16-Tensor (Korrektur: die Angabe „65 TFLOPS mit fp32-Akkumulator“ im Nachtrag davor war ungeprüft und für die Quadro falsch; cuBLAS erreicht dort schon 59). Gemessen mit den [PERF]-Zeilen von `test_gemm_moe_norm` (Logs `~/.cache/ctest_perf_gpu{0,3}.log`, gpu0 = V100, gpu3 = RTX, 4096×4096): fp16-GEMM M=1: V100 781 GB/s (87 % der Spitze) / RTX 571 GB/s (85 %); FP8-Block M=1: 630 / 527 GB/s (70 % / 78 %); NVFP4 M=1: 611 / 517 GB/s; M=512 fp16 (cuBLAS): 70,0 / 59,3 TFLOPS (62 % / 46 %), FP8-Block 54,9 / 50,1 TFLOPS. Aktive Gewichte je Token aus `config.json` gerechnet (40 Schichten, 8 von 256 Experten + 1 gemeinsamer, inter 512, 10 volle + 30 lineare Aufmerksamkeitsschichten, lm_head int4): ≈ 2,7 GB, je Karte bei TP2 ≈ 1,35 GB. DECODE (Batch 1, wenn jedes Token die aktiven Gewichte liest): untere Zeit je Token V100 1,5 ms (Spitze) bis 1,7 ms (erreichbar, 781 GB/s) → 580 bis 670 tok/s; gemessen 269 tok/s (3,7 ms) = 40 bis 47 %. RTX 2,0 bis 2,4 ms → 420 bis 500 tok/s; gemessen 185 tok/s (5,4 ms) = 37 bis 44 %. PREFILL (8,5k Token, ≈ 2 × 2,7 G × 8500 = 46 TFLOP, je Karte 23 TFLOP, ohne Aufmerksamkeit): bei erreichbaren 70 / 59 TFLOPS 0,33 / 0,39 s; gemessen 2,14 s (3969 tok/s V100) / 2,18 s (3895 tok/s RTX) = 15 % / 18 % der erreichbaren Rechenleistung. Schluss: Die dichten Kerne (cuBLAS, QPN-GEMM) liegen nahe an der Grenze; im Gesamtlauf liegen wir im Decode bei etwa 40 %, im Prefill bei etwa 15 bis 18 %: Der Rest sind Kerne unter ihrer Grenze (MoE-Prefill 18 TFLOPS, QSA, hc_*), sehr viele kleine latenzgebundene Kerne (Decode: tausende Aufrufe von 10 bis 50 µs) und Kommunikation (Allreduce plus local_reduce rund 12 % des Prefills). Annahmen: Gewichtslesen gleichmäßig auf beide Karten, KV-Cache, Aufmerksamkeit und Aktivierungen nicht eingerechnet (macht die Grenze etwas schlechter, nicht besser).

**Nachtrag 16.12. nachts (CET): erster eigener SM75-Kern (MoE-Prefill, `mma.m16n8k8`), Bibliothek jetzt wirklich mit sm_75-SASS.** Korrektur: Bis `7c572b6` enthielt `lib1cat_sm70.so` NUR sm_70-Cubins und compute_70-PTX (`csrc/sm70/CMakeLists.txt` setzte `CUDA_ARCHITECTURES "70"` am Ziel und überschrieb das globale `70;75`); die RTX liefen per Treiber-JIT aus PTX. Jetzt: Kernel-Quellen `kernels/*_sm75.cu` bilden eine OBJECT-Bibliothek nur für Arch 75, `1cat_sm70` selbst `70;75` (94 sm_70- und 95 sm_75-Cubins, `cuobjdump -lelf`). SSOT für Geräteabfragen: `kernels/common/device_caps.hpp` (`device_caps(dev)` gecacht: sm, `max_smem_optin`; `kernel_arch()` → `kSm70`/`kSm75`), die drei Inline-Abfragen der Attention-/GDN-Kerne nutzen sie; Fragment-Bausteine `kernels/common/mma_sm75.cuh`. Kern `kernels/moe/skinny_moe_fp8_prefill_sm75.{h,cu}` (W13+SwiGLU, W2; FP8-Block128, QPN8-Vorpackung wie Volta, 64-Zeilen-Kachel, 30 KB Shared Memory, 103/110 Register, lmem 0); Auswahl in `onecat_moe_skinny_fp8_prefill` je Gerät. Neuer CTest `tests/test_moe_fp8_prefill.cu` (acht Formen: M 1 bis 517, leere Experten, Top-k 2/4/8, inter 32/96/128/512, hidden 256/384; double-Referenz; Skalen müssen über `onecat_moe_fp8_prescale_f32_to_f16` laufen, die Produktions-Skalen sind ×256): grün auf V100 (Volta-Pfad) und RTX 8000 (sm75-Pfad), cos 0,9999999, max. Abweichung 0,03 bis 0,27 bei Toleranz 0,6 bis 6. nsys-Profil RTX (Prefill 8,5k, Mittel je Aufruf, weniger ist besser): W13 2,087 → 1,878 ms (−10 %), W2 1,154 → 1,033 ms (−10,5 %); Qwen4 RTX 0+2: Prefill 3895 tok/s (2,18 s; vorher 3852), Decode kurz 184,9 tok/s (5,4 ms/Token), Decode lang 172,8 tok/s (5,8 ms; vorher 159,3), Qualität acht Texte gelesen richtig (einmal „Linealbewegung“ statt „Linearbewegung“, ein Wortfehler bei Standard-Sampling), Nadel bei 22k, 64k, 147k Token richtig (`v2-build/logs/ab_sm75moe.json`, `quality_sm75moe.json`, Profile `~/.cache/nsys-runs/v2_rtx_{prefill,decode}.nsys-rep`, Stand davor `*_vor_sm75moe`). Der Kern erreicht nur rund 18 TFLOPS (RTX 8000: 65 mit fp32-Akkumulator): Der Engpass ist vermutlich das Entpacken von FP8 nach Half, nicht der Tensorkern; tiefer gehen wäre das nächste Rabbit Hole (Peuqui entscheiden lassen). `onecat audit-ptx --strict` erlaubt jetzt sm_75-Cubins (`ALLOWED_ELF_SMS`, sm_70 bleibt Pflicht); es meldet 7 Kerne mit Stack-Spill (8 bis 40 B): `mla_dcp_int8_fused64_hmma_kernel` schon im sm_70-Anteil (vermutlich auch in unserem Bau mit dieser nvcc-Fassung, bei Upstream nicht geprüft), die übrigen sechs nur im sm_75-Anteil von Volta-Kernen (`flash_v100_v37_fa2_d256_128x128` zweimal, `gemm_int4_qpn4_direct`, `nvfp4_pf_w13_all_n` zweimal) — OFFEN, vor einem Upstream-PR beheben oder Sm-75-Anteil dieser Volta-Kerne ausklammern. Hygiene `check_v2_hygiene.sh --all`: alle bestanden. Einmalig stürzte ein Serve beim Start unter nsys mit `malloc(): unaligned tcache chunk detected` ab (Log `serve_nsys_rtx.log` überschrieben); der Wiederholungslauf und alle Läufe ohne nsys liefen sauber, nicht reproduziert, im Blick behalten. llama-swap: zwei V2-Einträge in der Gruppe `main` (`Qwen4-35B-A3B-FP8-RTX-v2` auf PCI 0,2 mit Host-Mesh, `Qwen4-35B-A3B-FP8-V100-v2` auf PCI 3,4; Start über `serve_probe.sh`, Stopp `vllm-swap-stop`; Sicherung `config.yaml.vor-v2-eintraege-2026-12-16`); RTX-Eintrag per Anfrage über llama-swap gestartet (17×23=391) und sauber entladen, V100-Eintrag braucht ebenfalls `V2_HOST_MESH=1` (sonst scheitert die Graph-Erfassung im Allreduce, `cudaErrorStreamCaptureMerge`), danach gestartet (391) und entladen; Sicherung `config.yaml.vor-v100-mesh-2026-12-16`. Commit `75f101f` auf `fork-v2` (nicht gepusht). Nächste Kerne nach Profil: QSA-Prefill (12,5 %), `hc_up_all4_gate_mix` (9,4 %), GDN, MoE-Decode, Allreduce/local_reduce (~12 %).

**Nachtrag 17.12. (CET) später: GLM-5.3-Flash nach V2, MoE-Schicht (P3, `b917244`) und KDA-Schicht (P4a, `89da7fa`) auf `fork-v2`, nicht gepusht.** MoE: FP32-Router (Sigmoid + Bias, Top-8, Faktor 2,5), geteilter Experte FP8, NVFP4-Experten roh, SwiGLU-Klemme 10; GPU-Test gegen eigene CPU-Rechnung rel. RMS-Fehler 3e-4. KDA: Kern `csrc/sm70/kernels/ssm/kda_recurrent.cu` (Delta-Regel mit Zerfall je Schlüsselkanal, Zustand `[Slot, 64, V 128, K 128]` FP32, Prefill token-sequenziell; gated RMSNorm), ABI-Eintrag in allen drei Schichten, `glm5/kda.rs` (Projektion, Kurzfaltung über `sconv_forward`, Rekurrenz, Norm, o_proj); Packer legt q|k|v zu `in_proj_qkv` (MXFP8, Skalen `[N, K/32]`), b|f_a|g_a zu `in_proj_bfg_a`, die drei Faltungen zu `qkv_conv1d` [24576, 4]; `ModelConfig` liest `linear_attn_config` (+ `kda_gate_lower_bound`). GPU-Test (zwei Sequenzen, Slots 0/2, drei Schritte mit Zustandsübernahme, Prefill- und Decode-Pfad der Faltung): rel. RMS-Fehler 5,5 bis 6,0e-4, damit ist auch der MXFP8-Kern (`block_k = 32`) belegt. `audit-ptx`: kein KDA-Kern unter den 7 bekannten Spill-Kernen; Hygiene: `EngineConfig` 26 Felder und zwei Dateien über 800 Zeilen (alt, offen). Nächster Schritt: P5 mHC + Schichten 0–2.
**Nachtrag 17.12. morgens: 1Cat main 9c1e46a in `fork-v2` gemergt (`7d1274d`), Überlappung vorläufig aus (`d38f83a`), A/B alt gegen Merge.** Mit Upstreams Host-Mapped-Kollektiven (#1904) hängt Qwen4 FP8 TP2 auf RTX 0+2 bei jedem Prompt ab 2048 Token: meine Prefill-Mikro-Batch-Überlappung lässt beide Hälften über dasselbe `Comm` reduzieren, dessen Kanäle nur eine Kollektive tragen. Default `DEFAULT_PREFILL_OVERLAP_MIN_TOKENS` = 0 (aus); saubere Lösung offen: eigenes `Comm` für Hälfte B (Vorbild `engine/lane_boot.rs`). A/B `v2-build/ab_premerge_2026-12-17.log` (Qwen4-FP8 RTX 0+2, 8500 Token, je Boot Runde 0 Prefill, Runden 1 und 2 Decode; zwei Paare alt/neu): Prefill alt 3706/3701 tok/s (2,29/2,30 s), neu 3607/3608 tok/s (2,36 s) = −2,7 %; Decode kurz alt 248 tok/s (4,0 ms/Token) in beiden Paaren, neu 228 tok/s (4,4 ms/Token) = −8 % (reproduzierbar); Decode lang nach 8500 Token alt 208/224/193/192, neu 213/217/201/210 tok/s = Rauschen. Mit Überlappung (alt, `oldsplit`): Prefill 1,47 s (5770 tok/s), also +56 % gegen aus. Ursache des Decode-Rückgangs offen: Verdacht Kommunikation (Probe-Raster gegen Upstream-Host-Mapped-LL #1904); #1893 (`v41_markov_5step`) ist DSpark/PP-Pfad und trifft den Lauf ohne Spec-Decode nicht.
**Nachtrag 17.12. vormittags: Geschwindigkeit nach dem Merge wiederhergestellt (Commit `14738a8` auf `fork-v2`, nicht gepusht).** Zwei Ursachen. (1) Hänger der Überlappung: Hälfte B bekommt jetzt ein eigenes `Comm` (`PrefillPartner` = Session + Comm je Rang, zentral in `engine/prefill_partner.rs` für alle Ränge gemeinsam erzeugt, über `build_model_runner` an Qwen4/Qwen35-GDN gereicht, `ModelRunner::release_prefill_partner` gibt sie vor Sleep zurück); Default `DEFAULT_PREFILL_OVERLAP_MIN_TOKENS` wieder 2048; Familien ohne Überlappung bekommen keinen Partner (`uses_prefill_partner`). (2) Decode −8 % und Prefill ohne Überlappungsgewinn: beim Merge hatte ich Upstreams Host-Mapped-Fassung (#1904) genommen und zwei Probe-Pfade verloren; in `nvlink_allreduce.cu` wieder eingesetzt, jetzt an `g.host_mapped` statt Env: kleine Allreduces/Allgathers (Decode, Graph) im LL-Verfahren mit auf die Nutzlast gekürztem Gitter (`ll_grid_blocks`/`ag_grid_blocks`), große Allreduces außerhalb der Graph-Aufnahme (Prefill) über den Kopierweg auf den Copy-Engines (`bytes > kLlArMaxBytes && !capturing`), damit die SMs der anderen Hälfte frei bleiben. Messung über llama-swap (Einträge `Qwen4-35B-A3B-FP8-RTX-v2` = Überlappung aus, `…-RTX-v2-split` = an; Qwen4-FP8 TP2 auf RTX 0+2, 8500 Token, ABAB, `v2-build/ab_split_commrestore_2026-12-17.log`): Prefill aus 2,30 s (3699/3692 tok/s), an 1,47/1,48 s (5795/5755 tok/s, +56 %); Decode kurz beide Arme 254 tok/s (3,9 ms/Token) gegen alt 248 (4,0) und Merge 228 (4,4). Decode lang nach 8500 Token: Läufe schwanken ±10 % mit dem GPU-Takt, beide Arme im selben Band (`ab_longdecode_2026-12-17.log`: auto 211/201, split 185/204 tok/s Median). Qualität (`v2-build/logs/texts_{auto,split}.json`): kurze Fragen wortgleich, Zusammenfassungen bei 2,2k/4,4k/11,6k Token sinngleich aber nicht wortgleich (geteilte Zeilenblöcke), Nadel bei 22 582 und 67 001 Token in beiden Armen gefunden. Tests: Workspace 782 grün, clippy/fmt grün, `test_runtime_comm` mit und ohne `ONECAT_DISABLE_NVLINK`, Hygiene nur die zwei alten Verstöße; NVLink-Paar V100 3+4: Leiter bis 36 720 Token ohne Hänger. Lehre: Test-Boots, auch für Leiter und Messungen, nur über llama-swap-Einträge (Peuqui rügte einen Direktstart).
**Nachtrag 17.12. abends: P5 fertig (Commit `f6ef413` auf `fork-v2`).** mHC (`glm5/hc.rs`), dichte MLP/geteilter Experte (`mlp.rs`), KDA-Schicht auf vier Streams (`layer.rs`), ein Arbeitsbereich je Stufe (`Glm5Workspace`, `Glm5Exec`). GPU-Tests gegen CPU-Referenz: Schicht 0 über drei Schritte mit Zustand Fehler-rms < 5e-6, mHC mit vier verschiedenen Streams (Collapse rel. 2e-4, Expand exakt), KDA 6e-4 und MoE 3,6e-4 nach dem Umbau unverändert; Workspace-Tests, clippy, fmt grün, Hygiene nur die zwei alten Verstöße. Lehre: Die erste Referenz endete das Sinkhorn auf der Zeile (V2-Kern: Spalte, dann 19× Zeile+Spalte, endet auf der Spalte); sichtbar wurde es nur, weil der Schichttest mit vier gleichen Streams die Mischgewichte empfindlich macht. Nächster Schritt P6 (MLA, 64 Köpfe).
**Nachtrag 17.12. nachts: P6 fertig (Commits `75e7972`, `d00a591`, `1bb3fdf` auf `fork-v2`, nicht gepusht).** (a) Latent-Attention: `v41_mla_attn_kernel` nimmt einen fehlenden Sink (Softmax beginnt leer), der Start für beliebige Kopfzahlen steckt in `v41_mla_attn_8head_launch`, neuer Eintrag `onecat_attn_mla_latent_fp16` (dieselbe `OnecatMlaAttnDesc`, prüft streng: `win_cache`, Sink, `cos_sin_cache` null, `window_size` 0, `ratio` 1, `head_dim` 512; Latent-Cache als `comp_cache`, Top-k-Einträge kleiner 0 oder hinter der Position werden übersprungen). GPU-Test (V100) 64 und 12 Köpfe, Decode (Split-K) und Prefill, gemischte Blöcke: rel. RMS-Fehler 2,1e-4 / 1,8e-4. (b) `onecat_gemm_fp16_head_batched` (neue Datei `kernels/gemm/fp16_head_batched.cu`, cuBLAS `GemmStridedBatchedEx`, FP32-Akkumulation; ABI in Header, FFI, `abi_layout` + Rust-Test, Wrapper `linear::gemm_fp16_head_batched`): `out[t,h,:n] = x[t,h,:k] @ w[h]`; Test 64/12 Köpfe, k/n 256/512 und 512/256, 1/7/90 Zeilen: 2,1e-4. Der Zähler in `test_abi_layout.cu` stand seit dem KDA-Commit falsch (129 statt 130) und steht jetzt auf 131. (c) Packer: `kv_b_proj` wird in `kv_b_proj_uk` [64, 256, 512] (nope-Zeilen unverändert) und `kv_b_proj_uv` [64, 512, 256] (v-Zeilen transponiert) geteilt (Ableitung gegen V1 `mla_attention.py:852-940` geprüft; Unit-Test mit synthetischen Daten prüft jede Stelle); `Glm5Spec` und `ModelConfig` tragen Kopfzahl, nope, v, q_lora, kv_lora. `glm5/mla.rs`: q_a + Norm, kv_a + Norm (= Cache-Zeile), q_b, absorbierte Query, paged Latent-Write, Latent-Attention, Value-Projektion je Kopf, o_proj; NoPE-Skalierung nope^-0,5 = 1/16; die Top-k-Listen sind Eingabe (Indexer = P7). Abnahme mit echten Gewichten (Schicht 3, V100, zwei Sequenzen, drei Schritte, Cache über Aufrufe, gemischte Blöcke) gegen unabhängige CPU-Rechnung (statt V1-Lauf, wie beim KDA-Test): rel. RMS-Fehler 8,6e-4 / 6,7e-4 / 6,7e-4. Die gecachten Test-Packs unter `~/.cache/1cat/manual/glm5-test/` müssen nach einer Änderung des Packers neu entstehen (`ensure_pack` prüft nur, ob die Datei da ist); `stage1-3-1-41` mit dem alten `kv_b_proj.weight` liegt im Papierkorb. Workspace 786 Tests (mit allen GLM-Echtdaten-Tests), clippy, fmt grün, Hygiene nur die zwei alten Verstöße. Nächster Schritt P7 (Indexer + Kpool).
**Nachtrag 17.12. nachts (2): P7 fertig (Commits `2ba6e4f`, `3a9a94a` auf `fork-v2`, nicht gepusht).** Indexer mit gepoolten Schlüsseln (`glm5/indexer.rs`, Vorlage V1 `attention.py`/`kpool_compress.py`): q = wq_b(q_a) → Hadamard-128 (1/√128); k = LayerNorm(wk(x)) (eps 1e-6, mit Bias); Gate = compress_gate(x); Kopfgewichte = weights_proj(x)/√(128·32) in FP32 (Skalierung als `alpha` des GEMM). Neue Kerne in `kernels/attention/glm_indexer_kpool.cu` (Header `ops_attention_indexer.h`, ABI 134 Structs): `onecat_hadamard128_fp16`, `onecat_glm_kpool_update_fp16` (je Pool-Ende Softmax über Gate + ape, gewichtete Summe, FP16, Hadamard, FP16; fehlende Vorgänger-Token aus dem Ring je Sequenzslot, danach schreibt jeder Token der letzten `ring_size` einer Sequenz im Batch seinen Ringplatz, ein Schreiber je Platz), `onecat_glm_kpool_expand_topk` (Pool-IDs → 4 Token je Pool, danach die Token nach dem letzten vollständigen Pool; Breite 2048+3 = 2051, Lücken −1, nicht kompaktiert). Wiederverwendet: `attn_paged_latent_write_fp16` (Verhältnis 4, schreibt die Pool-Zeilen), `attn_mla_index_score_partial` (32 Köpfe) und `attn_mla_index_topk_causal`; deren Verhältnis-Prüfung erlaubt jetzt 4. **Pool-Cache FP16 statt FP8+Skala wie in V1** (genauer, einfacher; bei Peuqui erwähnen). Alle Indexer-Tensoren sind im Checkpoint BF16 (die Inventur-Angabe „Indexer MXFP8“ trifft für diesen Checkpoint nicht zu, am Schichtkopf 3 belegt) und liegen im Pack als FP16 (BF16→FP16 ohne Verlust; V1 hält `ape` in FP32). `ModelConfig` liest `index_topk/-head_dim/-n_heads/-kpool`; `Glm5MlaLayer` führt den Indexer vor der Attention aus (Batch hat `state_slots`, keine Top-k-Listen mehr). Tests (V100, gegen unabhängige CPU-Rechnung): Hadamard 2,0e-4; Pool-Kompression 25 Pools über sechs Chunks (Chunk beginnt mitten im Pool, Chunk länger als der Ring, Slots vertauscht) exakt im Rahmen 1e-3; Indexer-Schicht 3 mit echten Gewichten, Kontexte bis 2604 Token (650 Pools > 512, Auswahl greift), Top-k-Menge bis auf Gleichstände (5e-3 des Höchstwerts) und Tail exakt, Gegenprobe (ReLU → Betrag) lässt den Test fehlschlagen; Latent-Attention mit Breite 2051 und Kontexten 2615/2301: 2,1e-4; MLA-Schicht mit echtem Indexer 8,6e-4. Speicher: die Score-Matrix ist `[Token im Schritt, max_context/4]` FP32 (bei 1800 Token und 3000 Kontext 5,4 MB, bei 500k Kontext und 1024er Chunk 512 MB): Chunk-Größe in P8 danach wählen. Workspace clippy/fmt/Tests grün, Hygiene nur die zwei alten Verstöße (neuer Verstoß `ops_attention.h` 815 Zeilen durch eigenen Header behoben). Nächster Schritt P8 (Pipeline/Planer: GLM-Stufen, CLI/`auto_pack`).
**Nachtrag 18.12.: P8 Schritt a fertig (Commits `36fd9f3`, `c9baf75` auf `fork-v2`, nicht gepusht).** `glm5/layer.rs` trägt beide Aufmerksamkeiten: `Glm5Batch` (block_table, state_slots, query_start_loc, token_to_seq, positions, Zähler; Methoden `kda()`/`mla()`), `Glm5Attention::{Kda, Mla}` und `Glm5LayerState::{Kda, Mla(Glm5MlaCache)}` nach `layer_types`, `Glm5LayerScratch::new(sess, spec, max_tokens, max_context)`; `forward` ist in `forward_attention` und `forward_mlp` geteilt. Neuer Test `layer_mla_tests.rs`: Schicht 3 (MLA + mHC + MoE, echte Gewichte, V100) über drei Schritte (20, 1, 3 Token, gemischte Cache-Blöcke) gegen unabhängige CPU-Rechnung (MLA-, MoE- und mHC-Referenzen der Einzeltests, jetzt als gemeinsame Helfer `pub(super)`): FFN-Eingang rel. 1,5e-4, Strom-Fehler-rms 1,1e-4 bei MoE-Block-rms 0,22, alle Expertenmengen gleich. Fehlersuche unterwegs: die erste Fassung des Tests rechnete die Latent-Zeilen aus dem Embedding statt aus dem MLA-Eingang (Testfehler, nicht Kern). Workspace clippy/fmt grün, 13 GLM-Tests grün, Hygiene nur die zwei alten Verstöße. Nächster Schritt P8 Schritt b: Stufen-/Modellläufer (Embedding, LM-Kopf, Sampling, Stufenübergabe, `supports_pipeline_parallel`, Planer ohne `selected_hw[0]`).
**Nachtrag 18.12. (2): P8 Schritt b1 fertig (Commit siehe `git log` auf `fork-v2`, nicht gepusht).** `glm5/stage.rs`: `Glm5Stage` (Schichtbereich, erste Stufe Embedding + mHC-Init, letzte Stufe Norm + LM-Kopf), `Glm5StageScratch` (die Ströme `[T,4,hidden]` FP32 sind die Nachricht an die nächste Stufe), `Glm5StageState` (KDA-Zustand oder MLA-Cache je Schicht), `Glm5StageCapacity`, `Glm5StageInput` (Token-IDs, Logit-Zeilen). Kopf: Mittel der vier Ströme = `hc_collapse_norm_fp16` mit pre = 1/4 (kein neuer Kern; `hc_stream_mean_fp16` erwartet FP16-Ströme und lieferte mit FP32 Müll), Zeilenauswahl mit `qpn_gather_rows_fp16` (absolute Zeilen; `gather_rows_fp16` rechnet `b*stride + idx`), LM-Kopf MXFP8 über `LinearWeight`. Tests (V100): zwei Stufen (Schichten 0–2, 2–4, Ströme per D2D-Kopie) gegen eine Stufe 0–4 über drei Schritte (20, 1, 3 Token): Unterschied 0 (exakt); letzte Stufe (Schicht 44 + Norm + Kopf, vier verschiedene Ströme) gegen CPU-Logits zweier Zeilen: rel. Fehler 3,4e-4 / 3,7e-4, gleiches Argmax. Befund: die echten Embeddings sind klein (Strom-rms 0,05–0,07), Test-Schwellen nicht absolut 0,1 setzen. Ein ganzes Modell läuft auf den drei V100 nicht (166 GB NVFP4 gegen 96 GB): der Text-Test über fünf Stufen braucht die RTX-Karten und damit P9 (Turing-Kerne). Nächster Schritt: Anbindung an die Engine (Entscheidung mit Peuqui, siehe Bericht), Planer ohne `selected_hw[0]`.

**Nachtrag 17.12. (CET): GLM-5.3-Flash nach V2, Gewichte-Packer fertig (Commits `c91cbe2`, `7bdd342`, `b4b3d4e` auf `fork-v2`, nicht gepusht).** Familie `Glm5Next` (Planer parst die echte Config), Entkodierer für `csf_32x2_v1` (`csf32.rs`, byteweise gleich zur V1-Referenz an 5 Tensoren) und der Stufen-Packer `pack_glm5_stage` (`pack_glm5.rs`, `pack_glm5_layers.rs`; TP1, je PP-Stufe, alle Nicht-Experten-Tensoren, Experten über den Qwen4-NVFP4-Weg). MXFP8 (E8M0 je 32 Werte) wird als FP8 mit FP32-Skala `[N, K/32]` (Layout `fp8_block32`) gepackt, Block-128-Skalen `[a,1,b,1]` auf `[a,b]`; `LinearWeight::Fp8` leitet die Blockgröße aus der Skalenform ab. Ob die FP8-Kerne `block_n = 1, block_k = 32` richtig rechnen, ist erst beim Hidden-Vergleich belegt. Echtdaten-Tests (`GLM_CHECKPOINT_DIR=/home/mp/models/GLM-5.3-Flash-NVFP4-MTP`): KDA-Dense-Stufe, Sparse-MLA-MoE-Stufe, letzte Stufe mit LM-Kopf, Embedding BF16→FP16 ohne Überlauf; Crate 94 Tests grün, clippy workspace sauber. Nicht verdrahtet: CLI/`auto_pack` (P8). Pakete und Stand: Gedächtnis `project_v2_glm53_port_2026-12-17.md`, Inventur `upstream-contrib/v2-glm53-inventur-2026-12-17.md`. Nächster Schritt: Rank-Gerüst `onecat-models/src/glm5/` und MoE-Schicht (P3).

**Nachtrag 16.12. spätabends (CET): V2-Qwen4 auf RTX 0+2: Prefill +44 % durch Mikro-Batch-Überlappung und gestückelten Host-Kopierweg (Commit `16b1464` auf `fork-v2`, nicht gepusht).** Befund (nsys): je Karte nur 1,08 s Kernelzeit von 2,14 s Prefill, der Rest ist die Allreduce über den Host (PCIe x4, ~3,1 GB/s je Richtung). (1) Prefill wird hinter `ONECAT_PROBE_PREFILL_SPLIT=<min Token>` (aus = Standard) in zwei Hälften geteilt, deren Schichten verschränkt laufen (`qwen4_moe/prefill_split.rs`, Hälfte B mit eigener Session/Strom/Scratch). Allein brachte das +21 % (1,75 s), weil `cudaMemcpyPeerAsync` ohne P2P alle Kopien über einen treiberinternen Strom in Absetzreihenfolge serialisiert (nur 435 ms Überlappung). (2) Der Kopierweg der Allreduce (`p2p_all_reduce_non_p2p_fallback`) geht jetzt über gepinnten Host-Speicher je Strom-Slot, in 16 Stücken auf je einem D2H- und H2D-Strom (Link ist voll duplex; vorher liefen beide Richtungen kaum überlappt, ov(D2H,H2D) 103/445 ms). Messung RTX 8,5k Token (`glm_ab_client.py`, `v2-build/results/ab_stage2.json`, `ab_c16_*.json`): ohne Split vorher 2,12 s = 4008 tok/s; mit Split und Host-Staging 1,47 s = 5793 tok/s (4 Stücke) bzw. 5763 tok/s (16 Stücke). Ohne Split ist der neue Weg langsamer als der Treiberweg (2,30 s bei 16 Stücken, 2,45 s bei 4): Split ist daher nur mit gesetztem Schalter sinnvoll, ein Standard braucht eine Schwelle. Decode unverändert (Pfad nicht berührt; die ersten Anfragen nach dem Boot sind langsam, 131 → 189 tok/s, danach ~248). Korrektheit: Lang-Greedy 2,2k/4,4k/11,7k Token textgleich zur Referenz, acht Qualitätstexte gleich, Nadel 22k/64k/147k gefunden, `cargo clippy -D warnings` sauber, `cargo test -p onecat-models` 78 ok. Nicht geprüft: V100, Split mit mehreren gleichzeitigen Anfragen, Standard-Schalter. Gedächtnis `project_v2_rtx_prefill_comm_bound_2026-12-16.md`. **Korrektur und Folgestand (16.12. nachts):** (1) Die Aussage „Lang-Greedy textgleich“ stützte sich auf `longgreedy.py` mit 220 Token; dort war `content` bei zwei von drei Prompts leer (der Denkblock füllt die Token), der Vergleich also nichtssagend. Neues Skript `~/.cache/bench-scripts/longgreedy2.py` (Denkblock, Antwort und Token-Liste, 500 Token): Split und ohne Split laufen bei allen drei Prompts nach 4 bis 26 Token auseinander (Umformulierung am Anfang des Denkblocks, beide Texte kohärent); in einem Split-Lauf stand ein einzelnes chinesisches Token („ein方向ige“) im Text, in den übrigen elf Läufen keines. Zweite Läufe im selben Boot treffen den Prefix-Cache und sind nicht vergleichbar. (2) Zahlenprüfung (`~/.cache/bench-scripts/logprob_probe.py`, 12 Prompts 1,6k bis 11k Token, Logprob des Top-1-Tokens des ersten Tokens): Split gegen ohne Split mittel 0,044, max 0,31 (Top-1 gleich 12/12); nur andere Chunkgröße ohne Split (2048 statt 4096) mittel 0,15, max 1,56. Der Split liegt damit innerhalb des normalen Chunk-Rauschens; die Greedy-Abweichungen sind Beinahe-Gleichstände. (3) Die Option ist seit Commit `bc11323` ein Feld `prefill_overlap_min_tokens` in `EngineConfig` (Vorgabe 2048, 0 = aus, `--prefill-overlap-min-tokens`), die Env-Variable entfällt, der Kommentar „höchstens 25 Felder“ war nur ein Kommentar (nirgends erzwungen) und ist gestrichen. Messung danach RTX 1,47 s = 5768 tok/s. V100 PCI 3+4 mit Split: 8,5k Prefill 3754 → 5374 tok/s, Decode gleich.
**Nachtrag 16.12. spät (CET): Prefill-Überlappung auch für das dichte 27B (Qwen3.8-27B-Dense-FP8, TP2), gemeinsames Split-Modul (Commit `a6d8645` auf `fork-v2`, nicht gepusht).** Schnitt, Ströme und verschränkte Schichtschleife liegen jetzt modellunabhängig in `crates/onecat-models/src/prefill_split.rs` (`plan_split`, `SplitSync`, `partner_capacity`, `SPLIT_SCRATCH_PCT`); Qwen4 (`qwen4_moe/prefill_split.rs`) und das 27B (`qwen35_dense/prefill_split.rs`, Partner = `Qwen35PrefillLaneRunner`, Hälfte B kopiert ihre `d_hidden`-Zeilen vor dem LM-Kopf/MTP zurück) liefern nur noch die Modell-Seite; GLM kann denselben Weg nehmen. Erster Versuch hing (beide Karten 100 %, Rangthreads laufend, ohne Fortschritt im ersten langen Prefill): der fusionierte Ein-Kern-Allreduce `prefill_push_rs_rms_norm_ag_h5120` (`nvlink_fused_norm.cu`) dimensioniert sein Barriere-Gitter auf die ganze Karte und teilt einen Generationszähler und Stage-Puffer je Comm; zwei gleichzeitige Ströme verklemmen sich. In der Teilung läuft deshalb der normale Allreduce (Kopierweg) plus Norm (`LayerPassCtx.allow_prefill_sp = false`), ohne Teilung bleibt der fusionierte Kern. Messung 8,5k Prompt (`glm_ab_client.py`, `v2-build/results/q27_split_v100_1.json`, `q27_rtx_split.json`, `q27_rtx_nosplit.json`): V100 3+4 Prefill 1118 → 1602 tok/s (5,33 s, +43 %), Decode kurz 92,7 tok/s (10,8 ms) wie vorher; RTX 0+2 1086 → 1669 tok/s (7,86 → 5,11 s, +54 %), Decode kurz 74,5 tok/s (13,4 ms) gleich. Korrektheit: `longgreedy2.py` (2,2k/4,5k/11,7k, je 500 Token) V100 tokengleich zu ohne Teilung (`q27_lg_split.json` gegen `q27_lg_nosplit.json`), RTX zwei Prompts tokengleich, einer weicht bei Token 476 ab; Top-1-Logprobs V100 12 Prompts im Rauschen (`q27_lp_*.json`). Qwen4 RTX nach dem Umbau 1,47 s = 5766 tok/s (vorher 5768), Logprob-Differenz Split gegen ohne 0,084 (Lauf-zu-Lauf ohne Split 0,062). `cargo clippy -D warnings`, `cargo fmt --check`, `cargo test -p onecat-models` (78) grün. Offen: V100-Zahl begrenzt durch den Link (nsys: Allreduce 66 % der Zeit), RTX-Rechnung läuft noch über `m8n8k4`-Kerne.

**Nachtrag 16.12. abends (CET): V2-Qwen4 läuft auf den RTX 8000 (Turing, TP2 auf Karte 0+2, Host-Mesh, `--no-strict`).** Drei Kerne forderten mehr als 64 KB dynamischen Shared Memory (Turing-Grenze) und scheiterten mit `cudaErrorInvalidValue`; Auswahl jetzt je Gerät nach `cudaDevAttrMaxSharedMemoryPerBlockOptin`, V100 unverändert. (1) `paged_attn_prefill_d256.cu`: BM96-Kern (93 KB) wird übersprungen, der allgemeine Prefill-Kern übernimmt. (2) `gdn_chunk_prefill.cu`: Zwei-Scheiben-Plan (Modus 4, 77 KB) nur bei genug Speicher; das fehlgeschlagene `cudaFuncSetAttribute` hinterließ sonst den Fehler beim Start des Rekurrenzkerns (die Fehlermeldung nannte deshalb den falschen Kern). (3) `qsa_prefill.cu`: Kern als Vorlage über `kBn` (Schlüssel je Durchlauf): 64 auf Volta (92,6 KB, wie bisher), 32 auf Turing (63,9 KB). CTests für sm_70+sm_75 übersetzt (`__half_as_ushort` im Host-Test ersetzt), alle neun laufen auf RTX 0 grün (Logs `v2-build/logs/rtx_tests/`), sie decken aber weder den D=256-BM96-Prefill noch den QSA-Prefill-Kern auf der Turing-Grenze ab: gefunden wurden die Fehler erst im Serve-Lauf. Messung RTX 0+2 (`ab_client_v2_q4_rtx_2026-12-16.json`, 8,5k Token, 192 Token, Qwen4-35B-A3B-FP8, Runde 0 zählt nicht): Prefill 2,21 s = 3852 tok/s, Decode kurz 184,2 tok/s (5,4 ms/Token; Runden 5,1–6,3 ms), lang nach 8500 Token 159,3 tok/s (6,3 ms); V1 v18 auf denselben Karten 2882 tok/s / 74,0 / 92,8. Qualität: acht Texte händisch gelesen, alle richtig (`q4_rtx_quality{,2}_2026-12-16.json`; Wortlaut weicht von der V100 ab, andere Kerne); Nadel im Heuhaufen (`needle.py`, Code `7291-KOLIBRI-44`) bei 51 076 und 148 426 Token richtig. V100-Gegenprobe nach dem Umbau (PCI 3+4): Prefill 3969 tok/s, Decode kurz 269,3 tok/s (wie vorher 269,2), Nadel 51k richtig. Commit `7c572b6` auf `fork-v2` (nicht gepusht). Nicht geprüft: Langkontext-Nadel auf V100 mit 64er-Kern über 51k, Tool-Calls, 27B auf RTX, andere Modelle, Tempo je Kern auf Turing (alle Tensorkerne laufen über `mma.m8n8k4`, auf Turing langsamer als `m16n8k8`: der Kern-für-Kern-Port auf `m16n8k8` ist der nächste Hebel; Bausteine in `1Cat-vLLM-v18/csrc/sm70_turbomind/ops/*_sm75.cu`). AIfred ist laut Peuqui 16.12. erstmal sekundär: RTX-Läufe müssen nicht mehr kurz gehalten oder angesagt werden; Karten weiter über GPU-Orc `/work`.
**Nachtrag 16.12. nachmittags (CET): V2 (1Cat main, Rust) läuft TP2 auf den PCIe-V100 (Probe, nichts in Produktion).** Ursache des Hängers: V2 glaubt `cudaDeviceCanAccessPeer` (`device_session.cpp:177-191`, `nvlink_comm_init.cu:278-301`), unser Treiber meldet P2P auf PCIe-V100, Peer-Zugriffe laufen nicht. Probe in der Kopie `v2-build/probe-src/csrc/sm70` (Original `1Cat-V2-main` unverändert, Diff `v2-build/patches/probe_hostmesh_2026-12-16.diff`, Bibliothek `v2-build/cpp-probe/lib1cat_sm70.so`, Bau `build_cpp_probe.sh`): `ONECAT_PROBE_FORCE_NO_P2P=1` (Kopierweg, nicht graph-fähig) und `ONECAT_PROBE_HOST_MESH=1` (alle von Peers beschriebenen Puffer in gepinntem Host-Speicher, P2P-Kerne unverändert, graph-fähig; Allreduce > 256 KiB außerhalb der Graph-Aufnahme über den Kopierweg). Skripte `v2-build/serve_probe.sh` (`V2_HOST_MESH`, `V2_NAME`, `V2_PORT`, `V2_DEVS` Standard 3,4), `run_bench_probe.sh`. Messung (`glm_ab_client.py` mit `AB_CLIENT_BASE_URL`, 8,5k Token, 192 Token, V100 PCI 3+4, CUDA-Graphen, MTP-4 aktiv, Logs `v2-build/ab_client_v2_*`): Qwen4-35B-A3B-FP8 Prefill 2,32 s = 3671 tok/s, Decode kurz 262,5 tok/s (3,8 ms), lang 248,1 tok/s (4,0 ms); Qwen3.8-27B-FP8 Prefill 7,63 s = 1118 tok/s, Decode kurz 93,7 tok/s (10,7 ms), lang 91,4 tok/s (10,9 ms). Vergleich V1 v18 auf 2×RTX (andere Karten): Qwen4 2882 / 74,0 / 92,8, 27B 1527 / 56,8 / 63,9; V1 v5d auf V100 (27B, LEISTUNGSHISTORIE Z. 732) 1280 / 47,4 / 55,3. **Kurzer Qualitätstest 16.12. 14:50** (`quality_run.py`, jetzt mit `QUALITY_BASE_URL`, 8 Texte, Qwen4 auf V2 mit Host-Mesh + Graphen, Ausgabe `v2-build/quality_v2_q4_hostmesh_2026-12-16{,_2000}.json`): alle acht Antworten händisch gelesen und richtig (Zug 84 km/h, Logik David/Ben, Fehler `+ 1` gefunden, Kuanda nicht erfunden, Zusammenfassung zwei Sätze, Himmel mit Rayleigh); V2 denkt standardmäßig (Denkblock auf Englisch, 600 Token reichen für motor/prime/zug nicht, mit 2000 stehen sie in 680/923/790 Token fertig), daher Tokenzahlen nicht mit der V1-Referenz (ohne Denkblock) vergleichbar; Nebenbefund: die optionale Sieb-Variante in „prime“ hat eine unsinnige Obergrenze (`~0,8·n^6`), die Hauptfunktion ist richtig. Das englische „much“ vom Vormittag stand im englischen Denkblock, kein Fehler. Nicht geprüft: Langkontext (V2 fasst nur 346 928 Token), Tool-Calls, GSM8K, MTP-Pfad mit echtem P2P. Entscheidung Peuqui: V1 bleibt Produktion; wenn V2-Prefill nachweislich besser wird, ganz auf V2 umsteigen und SM75-Kern bauen (offen: GLM-5.3/DeepSeek-V4 sind nicht in V2). Kommentar auf #1879 gepostet 16.12. 15:0x (Text `.agent-orc/previews/kommentar_issue_1879_final.txt`, vorher von einem unabhängigen Agenten gegengelesen, Peuqui: nur grobe Richtung, ca. 3,5-fach Decode Qwen4 gegen V1 auf RTX, 1,6-fach 27B). **Probe auf 1Cat main 72fbcb6 (16.12. nachmittags):** Ein Strang in `v2-build/` (`probe-src`, `cpp-probe`, `target`, `build_probe.sh`, `serve_probe.sh`, Diff `patches/probe_hostmesh_main72fbcb6_2026-12-16.diff`; der Stand 9dd6571 liegt unverändert in `v2-build/alt-9dd6571/`, `1Cat-V2-main` ist auf origin/main vorgezogen). Der Allokationsblock in `nvlink_comm_init.cu` war umgebaut (pair_buf jetzt mit Nullung) und musste von Hand übertragen werden. Messung Qwen4 (gleicher Client, `ab_client_v2_q4_main72fbcb6_2026-12-16.log`): Prefill 3984 tok/s (vorher 3671), aber Decode kurz 179,3 tok/s und lang 161,1 tok/s (vorher 262,4 / 248,1): Rückschritt. Verdacht: der neue LL-Allreduce aus #1875 (60ceb1d) lässt alle 80 CTAs bei jedem Aufruf einen Sentinel-Handschlag mit dem Peer machen, auch die nicht gebrauchten; über Host-Speicher (PCIe x4) kostet das je Allreduce einen zusätzlichen Roundtrip. Nicht bewiesen. Qualität auf main gelesen: 8/8 richtig (`quality_v2_q4_main_2026-12-16.json`). **Korrektur 16.12. 16:40: der „Rückschritt“ war zum Teil ein Messfehler** (erste Runde nach dem Boot ist langsam: alter Stand 123 tok/s in Runde 0, 255–270 in Runde 1/2; Aufwärmrunde ist Pflicht, Skript `v2-build/ab_old_new_chain.sh`). Mit Aufwärmen bleibt aber ein echter Rückschritt (Median je 12 Kurz-/8 Lang-Decodes, 2 Boots je Arm, `ab_old_new_2026-12-16.log`): alt 266,5 / 225,2 tok/s, main 250,7 / 176,3 tok/s. Ursache per nsys (`~/.cache/nsys-runs/v2_{old,new}_longdecode.nsys-rep`, Importer `/usr/lib/nsight-systems/host-linux-x64/QdstrmImporter`): `p2p_allgather_ll_kernel` 66 µs → 258 µs (je 1156 Aufrufe); main startet ihn mit 32 statt 9 Blöcken, die ungenutzten machen je Aufruf einen Sentinel-Handschlag mit dem Peer, über Host-Speicher ein PCIe-Roundtrip. Gleiches gilt für den LL-Allreduce (80 Blöcke). Behebung nur im Host-Mesh der Probe: Gitter = `ceil(n/Threads)` statt Maximum (`ll_grid_blocks`, `ag_grid_blocks`, Schalter `ONECAT_PROBE_LL_FULL_GRID=1` für das volle Gitter), Diff `v2-build/patches/probe_hostmesh_main72fbcb6_2026-12-16.diff`. Ergebnis (`ab_fix2_2026-12-16.log`, 2 Boots): Decode kurz 269,2 tok/s, lang 224,3 tok/s (= alter Stand), Prefill 3969 tok/s (alt 3669, +8 %), dazu Prefixcache für Qwen4 in main (wiederholte Prompts 0,02 s); alle 8 Qualitätstexte bytegleich zum Lauf mit vollem Gitter (`quality_v2_q4_fix2_2026-12-16.json`). Nicht bewiesen: Wettlauf-Freiheit des reduzierten Gitters über sehr lange Läufe (Begründung: ein gebrauchter Block je Aufruf bindet den Peer an denselben Aufruf; Gitter ist auf beiden Rängen gleich). Gedächtnis `project_next_v2_tp2_sm75_port_2026-12-16.md`.
**Nachtrag 16.12. vormittags (CET): Installationsskript und Anleitung im Fork.** `1Cat-vLLM-v18/scripts/install_sm70_sm75.sh` und `docs/install-sm70-sm75.md` als Commit afddeecc6 auf `prod-v18` (sonst Diff zu 409ee2cf7 leer), gepusht; Tag `verified-2026-12-16-prod-v18-triton-release` per Force-Push auf afddeecc6 verschoben (niemand hatte ihn geholt, Peuqui 16.12.). Probelauf im leeren PREFIX (Log `logs-installer/install_probe4_2026-12-16.log`): alle Schritte fehlerfrei, 1:43 h, Selbsttest ok, `pip check` sauber, Triton 3.6.0+sm7x.2adbae8bc2, `tl.dot` lowert auf V100 und RTX 8000 mit `mma.sync`. Nicht getestet (so in der Anleitung): kein Modell aus der frischen Installation gebootet; Rust ohne cargo, ARCHS einzeln, `TRITON_FROM_SOURCE`. Prüfbericht eines unabhängigen Agenten (66 Punkte) eingearbeitet. AIfred hat den Link nachgezogen (ac362e7a). Probe-Ordner `~/.cache/install-probe{,2,3,4}-2026-12-16` (52 G) am 16.12. gelöscht, Platte 186 G frei. **Vorfall 16.12. 03:44:** vier Dateien von nvidia-cuda-runtime-cu12 in der Produktions-venv wurden durch Linkziel-Text überschrieben (AIfreds Kette brach ab); aus geprüfter Kopie repariert, alle 2072 RECORD-Summen ok; Ursache offen (Hüter prüfte danach bis 09:35 alle 5 s, nie eine Abweichung). Offen: zwei Textdateien `libnvvm.so.4*` im Toolkit-Wurzelordner `.cuda-nvcc-deb/usr/local/cuda-12.8/`; Doku trägt noch „DRAFT“ im Kopf; V2/TP2 (Hypothese: `nvlink_comm_init.cu:288` prüft nur `cudaDeviceCanAccessPeer`, die V100 hängen per PCIe, Treiber meldet P2P fälschlich) und SM75-Kern-Portierung, erst wenn AIfreds Qualitätskette fertig ist (Peuqui 16.12.).
**Nachtrag 15.12. abends (CET): Eine Programmumgebung erreicht, Triton als Wheel in der venv, Qwen4 auf v18.** sm7x-Triton als Wheel `triton-3.6.0+sm7x.eb244b36d8` gebaut (Docker/manylinux, clang; eb244b36d8 = Prod-Commit cf50c58c44 + C++17-Fix, clang 22 lehnte cf50 ab), Wheel `~/.cache/triton-wheel-2026-11-02-eb244b36d8/dist/`, sha256 da404fcc1faf9d73ed03b2f83a5e83b30b0cfd8ee48e66231b3e7f4c38711531, Bau-Logs `~/.cache/bench-scripts/build_triton_wheel_2026-12-15{,b}.log`; in `/home/mp/vllm/venv` installiert. llama-swap-Config ab 16:01 (Sicherung `~/.cache/prod-switch-2026-09-29/config.yaml.vor-triton-wheel-2026-12-15`): alle fünf Einträge (dsv4, k7, glm, fp8rtx, Qwen4-35B-A3B-FP8-RTX-1M-c38) setzen nur noch `PYTHONPATH=/home/mp/Projekte/vllm-research/1Cat-vLLM-v18`, kein Triton-Pfad mehr, Caches `*-<key>-prod-wheel-2026-12-15` (frisch). Kontrollkette `chain_prod_wheel_2026-12-15.sh` (Logs `chain_prod_wheel_2026-12-15{,.teil1}.log`, `validate_wheel_<key>_2026-12-15.log`), alle fünf bestanden: fp8rtx, glm, dsv4 je 8/8 Qualitätstexte bytegleich zu den Kontrollen vom 14.12., GSM8K gleich, Tempo im Rauschen (Decode nach 486k/516k/260k Token DeepSeek 47,5, GLM 56,6, 27B 38,6 tok/s); K7 7/8 gleich, „zug“ anders formuliert, beide richtig (84 km/h; neues Compile-Artefakt); Qwen4 zum ersten Mal aus v18, bis 1 026 782 Token (erstes Token 471,4 s, Decode 61,1 tok/s), Texte händisch gelesen, Schwächen wie am 12.12. (Qwen4-Qualitätsplan). **Log-Meldung `Failed to import Triton kernels`** kam danach noch aus dem leeren Bauordner `1Cat-vLLM-v18/vllm/third_party/triton_kernels` (`has_triton_kernels()` hielt ihn für ein Paket); Ordner entfernt (19:22), `has_triton_kernels()` = False, Import ohne Meldung. Entfernt: `~/.cache/triton-sm7x-prod-2026-10-23`, Baum `1Cat-vLLM-q4` (Zweig `prod-q4-marlin` f268c6c10 im Fork), Caches `*-{dsv4,k7,fp8rtx}-prod-v18-2026-12-14`, `*-glm-trz-2026-12-15`, `*-q4fp8-RTX1M-c38-2026-12-12`, zwei Host-Reduce-Reste in `/dev/shm` (Fehlstarts 13.12. 18:49 und 15.12. 17:56). Platte 179 G frei. Es bleiben unter `~/Projekte/vllm-research` die Bäume `1Cat-vLLM` (Haupt-Checkout) und `1Cat-vLLM-v18` (Produktion). **Nachtrag 15./16.12. nachts: Triton-Release statt eigenem Wheel.** Befund: eb244b36d8 ist im Quelltext gleich a89775cf52 der Release-Linie von `Peuqui/triton`, also älter als das veröffentlichte Release `v3.6.0-sm7x.2adbae8bc2` (dort zusätzlich 19567626db, ein Puffer je registergestuftem Dot-Operanden vor sm_80, vorher las der KDA-Kern von GLM auf sm_75 bei num_stages 3/4 eine alte Kachel oder ungeschriebenen Shared Memory, und 2adbae8bc2, Pipelining nur, wenn der Puffer passt, vorher Kompilierfehler). Kein neues Release (Peuqui), stattdessen A/B Prüfstufe 1 mit dem Release-Wheel (sha256 7b11b73c51d9cd8c7f494c001785ab0c1d78edb0db994dbfb82224b86d909bf1), T = Eintrag mit dem entpackten Wheel vor v18 im PYTHONPATH und frischen Caches, Kette `chain_ab_trel_2026-12-15.sh`, Logs `ab_trel_{glm,dsv4,fp8rtx}_2026-12-15a.log`: gleich (Prefill 8,9k GLM 3,77/3,76 s, DeepSeek 2,26/2,26 s, 27B 5,56/5,62 s; Decode kurz 49,21/49,27, 61,18/61,20, 56,97/56,96 tok/s; GSM8K 29/29, 29/29, 27/27; Langkontext bis 516k/486k/260k gleich; GPU-Spitzen und KV-Pool gleich; Texte T/P je 8/8 bytegleich). Umgestellt 22:29: Wheel per pip in die venv, Caches aller fünf Einträge `*-<key>-prod-rel-2026-12-15` (Sicherung `~/.cache/prod-switch-2026-09-29/config.yaml.vor-triton-release-2026-12-15`). Kontrollen `chain_prod_rel_2026-12-15.sh`, `validate_rel_<key>_2026-12-15.log`: alle fünf je 8/8 Texte bytegleich zur Kontrolle vom Nachmittag, GSM8K 27B 27, GLM 29, DeepSeek 29, Qwen4 29, Langkontext im Rahmen. Tag `verified-2026-12-16-prod-v18-triton-release` (409ee2cf7, im Fork). Installationsskript `1Cat-vLLM-v18/scripts/install_sm70_sm75.sh` lädt jetzt das Release-Wheel mit Prüfsumme, Selbstbau nur mit `TRITON_FROM_SOURCE=1` (Skript und Doku `docs/install-sm70-sm75.md` noch nicht committet, Probelauf in leerem PREFIX offen; dort prüfen, was vLLM mit den beim frischen Bau geholten `triton_kernels` v3.5.1 macht). Aufgeräumt 16.12. (Peuqui: kein Rücksprung mehr): Caches `*-prod-wheel-2026-12-15` und `*-trel-2026-12-15`, beide älteren Triton-Wheels und das entpackte Release, `~/.cache/vllm`, `~/.triton/cache`, `build-deps-v6-2026-11-05`, `fa2-sm75-{,build-}2026-10-31`, `glm53-mini4-capture-*.pt`, `torch_extensions_moe_rework`, `bench-scripts/verworfen_ursache3_*`, Compile-Caches unter `bench-scripts/triton-sm7x/release_2adbae8bc2/`, 16 Tensor-Dumps (3,8 G) in `upstream-contrib/34-1cat-rebase-2026-12-04`, 37 verwaiste `/dev/shm/psm_*`, Docker-Image manylinux_2_28; Platte 164 → 178 G frei. Offen: 27B-Startfehler kurz nach Ende eines TP-Modells auf RTX 0/2 (13.12. 18:49, 15.12. 17:56): Ursache ist nicht die Barriere, sondern Rang 0 scheitert vorher in `host_reduce_open` an `cudaHostRegister` (`csrc/host_reduce.cu:263`, „CUDA error: invalid argument“, journalctl 15.12. 17:56:51); Rang 1 meldet danach nur `Connection closed by peer` an `dist.barrier`. Kernel meldet beide Male zur selben Sekunde `Cannot map memory with base addr … and size of 0x510a pages` (NVIDIA-Treiber konnte die 81 MiB der Host-Reduce-Datei nicht anheften; seit 01.12. nur diese zwei Fälle). Verdacht: Nachlauf des vorigen Modells (Speicherdruck in der llama-swap-Cgroup, MemoryHigh 20 G). Nachstellung 15.12. 19:35–20:04 (`~/.cache/bench-scripts/repro_27b_hostreg_2026-12-15.{sh,log,log.mem}`): drei Runden Qwen4 (nur „Sag Hallo“) → GPU-Orc /free → sofort 27B, alle drei Boots fehlerfrei, kleinstes MemAvailable 7,1 GiB; seit 01.12. 2 Fehlstarts bei 152 27B-Boots. Abstand Ende des Vorgängers → Fehlstart war in beiden echten Fällen ähnlich (13.12.: 18:47:55 → 18:49:25, 15.12.: 17:55:34 → 17:56:51), der Vorgänger hatte aber schwer gearbeitet (A/B-Arm bzw. Prompts bis 1 M Token). Nächster Versuch (zurückgestellt, Peuqui 15.12.): Nachstellung mit schwerer Vorlast und Speicherprotokoll.

**Nachtrag 15.12. 16:10 (CET): Ein Triton-Bau für alle Einträge.** GLM lud bisher `~/.cache/triton-sm7x-glm-prod-2026-10-25` (libtriton a1d2a11d4b46), die übrigen Einträge `~/.cache/triton-sm7x-prod-2026-10-23` (81d2e8262de7). A/B Prüfstufe 2, Log `~/.cache/bench-scripts/ab_trz_glm_2026-12-15a.log` (Ketten `chain_ab_trz_glm_2026-12-15{,b}.sh`), T = GLM-Eintrag mit prod-10-23-Triton und frischen Caches, P = Produktion; gezählt T2/T4/T6 gegen P3/P5/P7 (Median): Prefill 8,9k 3,77 s (2306 tok/s) gegen 3,77 s (2305 tok/s), Decode kurz 20,30 ms (49,27 tok/s) gegen 20,30 ms (49,30 tok/s), Decode lang nach 8,7k 15,80 ms (63,37 tok/s) gegen 16,80 ms (60,76 tok/s; Streuung der P-Arme 57,5–66,4 tok/s, Rauschen), GSM8K 29/29, acht Qualitätsfragen T/P und T/v18-Kontrolle tokengleich, Speicherspitzen ±2 MiB, KV-Pool gleich. Langkontext nur T6/P7 gültig (Arme 2/3 maßen 38 Token, siehe unten): erstes Token 150k/250k/516k 60,47/103,14/194,37 s gegen 60,31/103,04/194,33 s; Decode-tok/s 65,5/61,7/57,9 gegen 66,0/55,7/44,4, Texte ab Zeichen 300–500 verschieden (GLM-Langkontext), Schrittzahlen 85/92/93 gegen 87/105/137, daher kein Triton-Unterschied ablesbar; T liegt im Bereich der Produktion vom 13.12. (ctxmax 58,1 tok/s). Umgestellt 16:05: GLM-Eintrag = T-Eintrag (PYTHONPATH prod-10-23 + Caches `*-glm-trz-2026-12-15`; Sicherung `~/.cache/prod-switch-2026-09-29/config.yaml.vor-glm-triton-zusammen-2026-12-15`); Kontrolle = die drei gezählten T-Arme mit genau diesem Eintrag. Entfernt: GLM-Triton-Kopie und Caches `*-glm-prod-v18-2026-12-14` (kein GLM-Rücksprung auf den alten Triton-Bau mehr). **Messwerkzeug:** `longctx_decode_probe.py` las seinen Korpus aus dem am 15.12. entfernten `1Cat-vLLM-work` und maß danach still 38 Token; jetzt fester Korpus `~/.cache/bench-scripts/longctx_corpus_prod-fork-main-237e11389` (`git archive 237e11389 docs vllm`, mit GLM-Tokenizer geprüft: 31320/169693/283230 Token wie vorher), bricht bei leerem Korpus ab. **Befund am Rand:** Jeder Produktionsboot loggt `Failed to import Triton kernels … triton_kernels.matmul_ogs`, weil `triton-sm7x-prod-2026-10-23/triton_kernels` als leeres Namespace-Paket im PYTHONPATH liegt; folgenlos, entfällt mit der Installation des Triton-Wheels in die venv (nächster Schritt).

**Nachtrag 15.12. nachmittags (CET): Aufräumen auf eine Programmumgebung (Peuqui; Regel in der Projekt-CLAUDE.md „Eine Programmumgebung, installierbar“).** Befund: Das Editable-Mapping der venv (`/home/mp/vllm/venv` = `v100-skinny/.venv-sm70-main`) zeigte auf `1Cat-vLLM-work`; dadurch luden alle v18-Einträge `flash_attn_v100_cuda` und `paged_kv_utils` (11.10.) aus `-work` statt aus v18. Bytevergleich alte gegen neue FA-V100 auf V100 (PCI 3): 24 dichte Fälle (D 64/128/256, kausal/nicht kausal, bis 9000 Token) und 32 paged-Prefill-Fälle (Seite 16/64, mit/ohne Fenster) alle bytegleich; `paged_kv_utils` unterscheidet sich nur im Thrust-Namensraum (SM_700 gegen SM_700_750). Mapping auf `1Cat-vLLM-v18` umgestellt (Sicherung `~/.cache/prod-switch-2026-09-29/mapping-vor-v18-2026-12-15/`; Namensraum-Einträge für `vllm.third_party.triton_kernels.*_details` und `vllm.vllm_flash_attn.ops.triton` entfallen, in v18 nicht vorhanden), `find_spec` zeigt mit und ohne Eintrags-PYTHONPATH für vllm, `_C`, flash_attn_v100(_cuda), paged_kv_utils, flash_qla auf v18. Entfernt: Bäume `1Cat-vLLM-work` und `-v17c` (Rücksprung-Skripte `rollback_prod_v18_2026-12-14.sh` und `rollback_prod_v17c_2026-11-28.sh` heißen `*.baum-entfernt`; v18 hat keinen direkten Rücksprung mehr), Nebenbäume `triton-sm7x-fork`, `-upstream`, `v100-skinny-moe-rework`, `-pr8`, `-pr-moe`, der Klon `vllm-upstream-pr` (+ `-drafterskip`; offene vLLM-PRs #58016 und #54758 liegen in `Peuqui/vllm`), drei alte Scratchpad-Bäume, 46 Build-Logs im Projektordner, V2-Packs (85 G). Lokale Sicherungszweige (144), Probe-Refs (98 nicht im Fork) und 2 Stashes des 1Cat-Checkouts als ein Sammel-Commit unter Tag `archive-lokale-sicherungen-2026-12-15` im Fork (226 Eltern, Liste in der Tag-Nachricht), dann lokal gelöscht; weitere Archiv-Tags in `Peuqui/triton`, `Peuqui/v100-skinny`, `Peuqui/vllm`. Platte 178 G frei. Offen: Qwen4-Eintrag lädt noch aus `1Cat-vLLM-q4` (Umstellung auf v18 mit Boot- und Qualitätstest, wenn AIfred RTX 0/2 freigibt); Triton liegt als zwei verschiedene Bauten in `~/.cache/triton-sm7x-{prod-2026-10-23,glm-prod-2026-10-25}` (Zusammenlegen braucht A/B); Installierbarkeit aus dem Fork (Anleitung, Skript) fehlt.

**Nachtrag 15.12. 11:00 (CET): 1Cat main ist seit 15.12. 05:56 UTC V2 (Rust-Server, kein Python/PyTorch, nur sm_70, kein GLM-5.3, kein Turing; V1 nur noch auf `release/v1.6` = v1.6.1, archiviert). Produktion bleibt v18 (V1). Entscheidungen Peuqui: nicht auf V2 umsteigen, V2 beobachten und auf den V100 ausprobieren (Qwen4-35B-A3B-FP8, Qwen3.8-27B; Bau außerhalb des Klons in `v2-build/`, Quelle `1Cat-V2-main` nur lesen); PR-Runde 38 gegen main eingefroren (keine Updates, keine Force-Pushes; Texte und Belege unter `upstream-contrib/37-pr-inventur-2026-12-13/`); unsere Zweige im Fork gesichert (23 Kernzweige am 15.12. neu gepusht: cand-r36/r38, int-r36/r38, gp-*, ovl-moe-r38, marlin-logical-meta, prod-v17d, `pr-*-r1213`; `prod-v18` und der Tag `verified-2026-12-14-prod-v18` lagen schon dort); Frage an 1Cat (Turing/GLM-5.3 als Beiträge?) offen, braucht Peuquis Freigabe. Gedächtnis `project_1cat_main_v2_rewrite_2026-12-15.md`.**

**Nachtrag 14.12. 09:15 (CET): PRODUKTION alle vier Einträge aus dem eingefrorenen Baum `1Cat-vLLM-v18`** (Zweig `prod-v18` = 409ee2cf7 = Kandidat cand-r38 (Nachzug auf 1Cat v1.6.1, 9015d624f2) + Triton-Gather nur ohne TP-Prefill-Überlappung 0f4a882674 + `host_reduce.copy_engine_send_delay_cycles` 70fdf47dba + Triton-Skinny-MoE-Gruppen-GEMM für den Prefill 065d7ac68a (1Cats nativer Prefill-Kern war auf V100 30 % langsamer: DeepSeek-Prefill +3 %) + Architektur-Doc 07f724aab2 + Tests 409ee2cf7; Bibliotheken byte-gleich aus `y-r38`, `_C` bfa182dfabdd). Tag `verified-2026-12-14-prod-v18`, Zweig und Tag im Fork. A/B DeepSeek `ab_c41_dsv4_2026-12-14c.log`: Prefill 8,9k 2,26 gegen 2,29 s (−1,3 %), GSM8K 29/30 beide, GSM8K-Decode 74,86 gegen 75,33 tok/s (Annahmelänge 4,114 gegen 4,134), KV-Pool gleich. Kontrollen `validate_v18_<key>_2026-12-14.log` je 5/5: DeepSeek Prefill 2,26 s, Decode lang 61,9 tok/s, GSM8K 29/30; K7 Texte richtig; GLM Prefill 3,76 s, Decode lang 62,5 tok/s, GSM8K 29/30; 27B Prefill 5,53 s (v17c 5,52), Decode kurz 56,91 (57,17), lang 64,53 (64,21) tok/s, GSM8K 27/30, KV-Pool 851 394 Token wie v17c, Texte 8/8 tokengleich zu v17c, Langkontext bis 259 552 Token. Texte von DeepSeek, K7 und GLM händisch gelesen: richtig (Kuanda zurückgewiesen); „gleich: False“ gegen v17c dort erwartet (andere Rundung). 27B-Eintrag zusätzlich `cudagraph_mode FULL_AND_PIECEWISE` und `copy_engine_send_delay_cycles` 20000. Rücksprung `rollback_prod_v18_2026-12-14.sh <dsv4|k7|glm|fp8rtx>` (→ v17c). Inventurlücken v17c gegenüber Kandidat: keine (`upstream-contrib/36-1cat-rebase-2026-12-11/luecken/`). Offen: PR-Runde (Berichte `upstream-contrib/37-pr-inventur-2026-12-13/`), neuer PR Triton-Skinny-MoE, Platte am Rundenende putzen.

**Nachtrag 28.11. 17:30 (CET): PRODUKTION alle vier Einträge aus dem eingefrorenen Baum `1Cat-vLLM-v17c`** (Zweig `prod-v17c` = 02ace9d54 = prod-v17 + KpoolTail-Ring im Teil-Präfix-Cache abe8e02f3 + Ring-Prüfung auch beim Chunk-Schnappschuss und Einträge ohne Ring-Wartezeit bereit 02ace9d54 = Diff von 1Cat-PR #1644; nur Python, Bibliotheken aus v17b kopiert), Prüfstufe 1, Tag `verified-2026-11-28-prod-v17c`. **Zurückgenommen gegenüber v17b:** „Grenze vor dem Generierungsprompt behalten“ (52e9b8414/b2da8acd5; Archiv-Tag `archive-glm-partial-prefix-2026-11-28`): Folgefragen-Proben `prefix_followup/evict/tokcheck_probe_2026-11-28.*` zeigen, dass AIfreds Form (nur sichtbare Antwort, 1Cats `_AssistantReasoningCache` stellt die Denkspur wieder her, Token-IDs wörtlich) am Decode-Checkpoint in der Antwort trifft; der Grenz-Eintrag wird nach langen Antworten vor der nächsten Runde verdrängt (ungetroffene zuerst), der Gewinn der A/B vom 28. früh war ein Probe-Artefakt (Denkspur als Text, 256-Token-Abbruch, wiederholte Runde 1). **Korrektur gegenüber v17b:** `_partial_ready_step` — mit Ring wurde jeder GLM-Eintrag einen Schritt zu spät bereit (Ring-`copy_last` False), eine Folgefrage in diesem Schritt fiel aufs 9088er-Raster (einmal beobachtet, `c1_probe_glm_2026-11-28.log`). A/B GLM T (v17c) gegen P (v17b): Runde a `ab_v17c_glm_2026-11-28a.log` (T1 warm direkt nach Black-Week-Lauf, CPU 84 °C, driftete im Arm: Prefill 3,81 → 3,90 s), Runde b `ab_v17c_glm_2026-11-28b.log`: Prefill 3,81 gegen 3,82 s, Decode kurz 50,47 gegen 50,46 tok/s, GSM8K 29/29, alle 8 Qualitätstexte tokengleich, Langkontext (a) 60,80/103,76/195,21 gegen 60,85/103,84/195,27 s, GPU-Spitzen je Karte gleich; Folgefragen (a) in beiden Armen tief (0,35–0,39 s statt 15,8–18,2 s). Prüfboot genau des PR-Diffs `ring_probe_glm_2026-11-28.log`: 6/6 Folgefragen tief, 0,36–0,42 s. Kontrollen `validate_v17c_<key>_2026-11-28.log` je 5/5, GSM8K GLM 29, DeepSeek 29, 27B 27; abweichende Texte (DeepSeek logik/code_bug, 27B zug) händisch gelesen, richtig. Caches `*-<key>-prod-v17c-2026-11-28` (frisch). Rücksprung `rollback_prod_v17c_2026-11-28.sh <dsv4|k7|glm|fp8rtx>` (→ v17b, dann `rollback_prod_v17b_2026-11-28.sh` → v17). Aufgeräumt (Peuqui, abends): Bäume `1Cat-vLLM-prefix`, `-v15`, `-v16` (Zweige im Fork), Caches mv17/pfx, `*-prod-v16-2026-11-24`, Test-v17c; Rücksprünge v17 → v16 und v16 → v15 heißen `*.sh.baum-entfernt` (163 GiB frei).

**Nachtrag 28.11. 03:10 (CET): PRODUKTION alle vier Einträge aus dem eingefrorenen Baum `1Cat-vLLM-v17b`** (Zweig `prod-v17b` = 52e9b8414 = prod-v17 + Teil-Präfix-Cache für GLMs KpoolTail-Ring 04ce689e0 + Grenze vor dem Generierungsprompt behalten 52e9b8414; nur Python, Bibliotheken wie v17). GLM-Eintrag zusätzlich `--partial-prefix-cache`. A/B GLM `ab_pfx_glm_2026-11-28b.log` (T P, Compile-Hash gleich): Präfix-Treffer 51 392 statt 45 440 von 51 417 Token, erstes Token bei Wiederholung 0,32 statt 3,13 s, bei der Folgefrage 0,78 statt 3,31 s, Antwort aus dem Cache zeichengleich zur frisch gerechneten, Prefill 3,81 gegen 3,78 s (+0,8 %, zusätzlicher Teilungsschritt an der Grenze), Decode kurz/GSM8K/Langkontext gleich. Ursache des vorherigen Fehlschlags (`ab_pfx_glm_2026-11-27a.log`): `coalesce_gen_tail` ließ die Grenze < 80 Token vor Promptende weg (Diagnose `prefix_diag_2026-11-28.txt`). Die anderen drei Einträge nur Baumwechsel (Code ohne Schalter wirkungslos, Stufe 0). Kontrollen `validate_v17b_<key>_2026-11-28.log` je 5/5, Caches `*-<key>-prod-v17b-2026-11-28`, Tag `verified-2026-11-28-prod-v17b`, Rücksprung `rollback_prod_v17b_2026-11-28.sh <key>` (→ v17).

**Nachtrag 28.11. 01:05 (CET): PRODUKTION alle vier Einträge aus dem eingefrorenen Baum `1Cat-vLLM-v17`** (Zweig `prod-v17` = 295d02c1c = `merge-1cat-44708bdb9`: Merge 1Cat main 44708bdb9 (1d524f237, 36 Commits, davon rund 20 unsere gemergten PRs) in `merge-1cat-2d218ab03` effaa83af (PR-Endfassungen seit v16, csf_scales-Fix) + Testattrappen nach dem Merge 295d02c1c; Bibliotheken = gemessener Bau des Baums `1Cat-vLLM-merge-v14`, kopiert, `_C` bc579fa65211). Prüfstufe 1, verkürzte A/B T T P gegen v16 `ab_v17_{dsv4,glm,fp8rtx}_2026-11-27a.log`: alles gleich (GLM Prefill 3,77 gegen 3,87 s, −2,6 %; DeepSeek T1 = P Wert für Wert), Texte 8/8 gleich, Langkontext bis 486k/516k/260k gleich. GLM-Eintrag zusätzlich `"custom_ops":["+fused_rms_norm_gated"]` in `--compilation-config` (der KDA-Gated-Norm-Kern läuft seit #1628 über die CustomOp-Weiche). Kontrollen `validate_v17_<key>_2026-11-28.log` je 5/5 (GLM/K7/27B textgleich zu v16, DeepSeek sechs Texte anders formuliert und richtig), Caches `*-<key>-prod-v17-2026-11-28` (frisch), Tag `verified-2026-11-28-prod-v17`, Rücksprung `rollback_prod_v17_2026-11-28.sh <dsv4|k7|glm|fp8rtx>` (→ v16). Tests (`v17_2026-11-27/tests`): nur in v17 rot war `test_direct_io::test_run_sharing_reads_once_per_group[shm*]` (1Cats #1623; Teardown-Wettlauf im Test, Folger erhält alle Gewichte; 27B lädt mit TP2 und direct normal), übrige rote Dateien in v16 gleich. Präfix-Cache für GLM (`glm-partial-prefix` 6943e7865, `--partial-prefix-cache`): eingeschaltet, aber live ohne Teiltreffer (`ab_pfx_glm_2026-11-27a.log`), nicht in v17; Diagnose läuft.

**Nachtrag 26.11. 12:10 (CET): PR-Runde an 1Cat gesendet, Produktion unverändert v16.** Neu: #1627 CUTLASS-INT8-Build-Abfrage, #1628 KDA-Decode-Kleber (als `FusedRMSNormGated.forward_cuda`), #1629 variable Prüflänge (8bd4a4f2c), #1630 gepackte PP-Übergaben (5b3f76805), #1631 DeepSeek wo_a auf Turing aus FP8 (780f8f535), #1632 schmaler kv_b-Kern (4a26d56d7), #1633 MoE-Kernpaket (50c215daf), #1634 Routing als Sortierung (b42b25b8d). Aktualisiert per Force-Push mit Lease: #1278, #1282, #1347, #1286, #1348, #1221 (alle MERGEABLE). Übersicht #674 neu gesetzt. Jeder PR unabhängig geprüft, Texte live gleich dem Entwurf; rote CI = dieselben Hooks wie 1Cat main seit #1616 (Peuqui: repariert 1Cat selbst). Plan, Texte und Belege `upstream-contrib/32-1cat-prs-2026-11-25/`. Offen: Fork-Nachzug der PR-Fassungen (dort „Fork zieht nach“; der csf_scales-Fix aus #1286 ist in prod-v16 latent), GLM-Präfix-Cache (trifft nur bis zum KDA-Schnappschuss), Aufräumen der Platte.

**Nachtrag 25.11. 01:20 (CET): PRODUKTION alle vier Einträge aus dem eingefrorenen Baum `1Cat-vLLM-v16`** (Zweig `prod-v16` = e336f616e = `merge-1cat-2d218ab03`: v15 + Host-Bereinigung 3b06bda1a/508ac9f8f + schmaler kv_b-Kern GLM 48a92aa11 + DeepSeek wo_a auf Turing aus FP8 6b8d41945/e336f616e; `_C` 8153a06df905), Prüfstufe 2, Tag `verified-2026-11-25-prod-v16`. Bündel-A/Bs: GLM `ab_kvb_glm_2026-11-24a.log` (Baum 48a92aa11; der wo_a-Code wirkt nur auf `is_bmm`-Schichten = DeepSeek wo_a), DeepSeek `ab_woa2_dsv4_2026-11-24d.log` (Decode kurz +5,4 %, GSM8K-Decode +4,4 %, Langkontext je Schritt −1,5 bis −2,6 %, −0,3 bis −0,4 GiB je RTX; Prefill −0,5 %, erstes Token +0,3 bis +0,5 %: Peuqui 24.11. „guter Deal“), 27B `ab_v16_fp8rtx_2026-11-24a.log` (T P, gleich, Texte 8/8 tokengleich). Umstellung `chain_prod_v16_2026-11-24.sh glm dsv4 k7 fp8rtx` 23:56–01:16, frische Caches `*-<key>-prod-v16-2026-11-24`, Kontrollen `validate_v16_<key>_2026-11-24.log` je 5/5 (GSM8K GLM 29, DeepSeek 29, 27B 27; GLM- und 27B-Texte gleich v15, DeepSeek-Texte = A/B-T, K7-Texte neu formuliert, alle gelesen und richtig). GLM-Eintrag neu: `"mla_kv_b_skinny":true` im `--kernel-config`. Rücksprung `rollback_prod_v16_2026-11-24.sh <key>` (→ v15). Offen: GLM-Kontrolle zeigte GSM8K-Decode 67,3 gegen 70,7–71,0 tok/s (Annahme gleich); in dieser Zeit kompilierte ein Hilfsagent 184 Triton-Varianten auf der CPU; zweite Kontrolle ohne Nebenlast `validate_v16b_glm_2026-11-25.log` (01:30–01:51): GSM8K-Decode 70,41 tok/s, 5/5, 29 — die erste Kontrolle war durch die Nebenlast verfälscht, GLM auf v16 in Ordnung. Weiter: wo_a-Entpacken überlappt (`dsv4-wo-a-prefill-overlap` f3ad213eb, Kette `chain_woaov_2026-11-24.sh`), schmaler FP16-Linear-Kern für Gate/Compressor/Indexer (Baum `1Cat-vLLM-router`, `chain_skinny_2026-11-25.sh`); Befunde `upstream-contrib/31-dsv4-profile-v15-2026-11-24/{WOA_TURING,VRAM_FUER_TEMPO,ROUTER_KETTE}.md`.

**Nachtrag 24.11. 19:30 (CET): Entwicklung nach v15, Produktion unverändert v15.** Entwicklungszweig `merge-1cat-2d218ab03` (Baum `1Cat-vLLM-merge-v14`) = v15 + Host-Bereinigung 3b06bda1a/508ac9f8f (A/B `ab_hpo_{glm,dsv4}_2026-11-24a.log`: gleich, Texte tokengleich; `upstream-contrib/29-glm-profile-v14k4-2026-11-23/HOSTLUECKE.md`) + schmaler kv_b-Kern für GLM 48a92aa11 (A/B `ab_kvb_glm_2026-11-24a.log`: Runde −0,3 ms, AIfred-Sampling +0,5 %, Texte 8/8 tokengleich; im Eintrag dann `"mla_kv_b_skinny":true`; `KLEINE_GEMMS.md`). Beides fährt mit dem nächsten Bündel v16. Verworfen: QPN8-Skalen vorladen (+0,5 bis +3,6 % µs, `KLEINE_GEMMS.md`), entrollte MoE-Ring-Schleifen und MoE-Fixkosten-Epiloge (`MOE_MESSUNG.md`), variable Prüflänge für DeepSeek (Obergrenze < 1 %, `28-glm-adaptive-verify-2026-11-23/ERGEBNIS.md`), Shared-Experte auf dem Aux-Stream (Decode +1,1 %, Prefill −2 %; Peuqui: nicht weiterverfolgen). DeepSeek-Profil v15 mit Hebel-Rangliste: `upstream-contrib/31-dsv4-profile-v15-2026-11-24/ANALYSE.md`. **In Arbeit:** wo_a auf den RTX-Stufen direkt aus FP8 (Zweig `dsv4-wo-a-turing-fp8`, Baum `1Cat-vLLM-woa`, 6b8d41945, −0,74 GB) + bd9fdf7ae (fp32-Reduktion im QPN8-Prefill-Op; wird zurückgenommen: der Fehler bei M = 1024 trat nur im Test auf, die Produktion schaltet die fp16-Teilreduktion schon in jedem Worker ab, `gpu_worker.py` → `set_high_precision_cuda_matmul_defaults`, Boot-Log 24.11. 00:01). Erste A/B `ab_woa_dsv4_2026-11-24a.log`: Runde −1,4 ms, GSM8K-Decode +4,4 %, aber Prefill 8,9k +5 % (2,41 gegen 2,29 s), weil M > 8 je Gruppe einzeln läuft; Umbau des Prefill-Pfads (ganzes Gewicht entpacken + ein bmm) läuft, danach erneute Kette `chain_woa_2026-11-24.sh`.

**Nachtrag 24.11. 01:45 (CET): PRODUKTION alle vier Einträge aus dem eingefrorenen Baum `1Cat-vLLM-v15`** (Zweig `prod-v15` = 0991b16567 = `merge-1cat-2d218ab03` (+ Benchmark 2af528531e, Testkorrektur 75fc73769d) + `glm-adaptive-verify` c9edcaa357 (variable Prüflänge für Block-Entwürfe, Regler im Async-Scheduler, KernelConfig `adaptive_verify`) + `pp-pack-handover` df927238c0 (eine NCCL-Nachricht je PP-Übergabe, KernelConfig `pp_pack_handover`) + `moe-kernel-pack` 341d5120c5 (Sechs-Bit-Expertenskalen statt csf-Raster auf GLMs letzter Stufe, drei CTAs je SM im Turing-Decode-MoE, expliziter Vorlade-Ring im Volta-Decode-MoE; bitgleich); `_C` 5397b979d017), Prüfstufe 2, Tag `verified-2026-11-24-prod-v15`, Bündel-A/B `ab_v15_{glm,dsv4}_2026-11-23a.log`: GLM AIfred-Sampling +11,1 % (45,6 gegen 41,0 tok/s), Decode kurz +7,9 %, GSM8K-Decode +9,8 %, GSM8K 29, Langkontext im Rauschen; DeepSeek gleich, Texte gleich. Einzel-A/Bs: `ab_avad_glm_2026-11-23a.log` (+6,9 %), `ab_ppk_{glm,dsv4}_2026-11-23a.log` (+0,6–0,9 % / neutral), `ab_mpk_glm_2026-11-23{a,b}.log` + `ab_mpk2_dsv4_2026-11-23a.log` (+3 % / neutral); Mikrobenchmark und ncu `upstream-contrib/29-glm-profile-v14k4-2026-11-23/MOE_MESSUNG.md`. **GLM-Eintrag neu:** `num_speculative_tokens` 6, Capture-Größe 7, `--kernel-config` mit `pp_pack_handover` und `adaptive_verify` (ρ = 0,119, n ∈ [1, 6], Kalibrierung `upstream-contrib/28-glm-adaptive-verify-2026-11-23/KALIBRIERUNG.md`). Caches `*-<key>-prod-v15-2026-11-24` (frisch), Kontrollen `validate_v15_<key>_2026-11-24.log` je 5/5 (GSM8K GLM 29, DeepSeek 28, 27B 27; Texte gelesen, abweichende Formulierungen richtig), Rücksprung `rollback_prod_v15_2026-11-24.sh <dsv4|k7|glm|fp8rtx>` (→ v14, GLM k = 4). Offen: Kostenmodell des Reglers bei langem Kontext (bei 150k wählt er kürzere Prüflängen), Regler für DeepSeek/27B prüfen, weitere MoE-Posten (feste Kosten je Schicht, leere CTAs, Shared-Experte parallel), Host-Vorbereitung vor Stufe 0. Seit 23.11. keine %-Schwellen mehr, bitgleiche Hebel gebündelt (Projekt-CLAUDE.md).

**Nachtrag 23.11. 02:35 (CET): PRODUKTION alle vier Einträge (DeepSeek, DeepSeek-Coding-K7, GLM, 27B-FP8-RTX) aus dem eingefrorenen Baum `1Cat-vLLM-v14`** (Zweig `prod-v14` = `merge-1cat-2d218ab03` 6b1cd5c2c, Bibliotheken bytegleich aus dem Bau `build_merge_v14_2026-11-22.sh`, `_C` c1612da3ba71; Einfrieren `make_prod_v14_2026-11-23.sh`), Prüfstufe 1, Tag `verified-2026-11-23-prod-v14`, Caches `*-<key>-prod-v14-2026-11-23` (frisch), Kette `chain_prod_v14_2026-11-23.sh`, Kontrollen `validate_v14_<key>_2026-11-23.log` (je 5/5), Rücksprung `rollback_prod_v14_2026-11-23.sh <dsv4|k7|glm|fp8rtx>` (→ v13). GLM bleibt auf k = 7. In v14 wird nicht entwickelt; Entwicklung weiter auf `merge-1cat-2d218ab03` im Baum `1Cat-vLLM-merge-v14`.
- **Bündel-A/B v14 gegen v13** (T T P, langer Kontext in T#2 und P#3; `ab_v14_{dsv4,glm,fp8rtx}_2026-11-22a.log`, 27B-P#3 nachgeholt in `ab_v14_fp8rtx_2026-11-22a-fortsetzung.log`): Decode kurz DeepSeek 61,3 gegen 59,7 tok/s (+2,7 %), GLM 44,5 gegen 42,0 tok/s (+6,0 %), 27B 57,0 gleich; GSM8K-30-Decode +2,2 / +4,6 % / gleich, richtig 28/29/27 wie P. Langer Kontext je Schritt DeepSeek −1,4 bis −3 % (TTFT bei 150k/250k +2,7/+1,9 %, je eine Messung), GLM −4 bis −6 %, 27B gleich. Texte DeepSeek und GLM 8/8 tokengleich, 27B 7/8 (zug anders formuliert, beide 84 km/h). Speicher je Karte und KV-Pool gleich; GLM-Boot Gruppen-Swap-Spitze 2,0–3,1 statt 5,0 GiB.
- **Kontrollläufe:** GSM8K-30 v14 gegen v13 DeepSeek 28/28 (71,7 gegen 69,9 tok/s), K7 30/30 (72,9 gegen 71,3), GLM 29/29 (68,2 gegen 64,9), 27B 27/27 (77,3 gleich); GLM-Texte tokengleich zu v13, DeepSeek/K7 je zwei Texte anders formuliert und richtig (händisch gelesen).
- **k = 4-Absturz behoben (6b1cd5c2c):** `warmup.py` `_reserved_block_count` zählte den GLM-kpool-Tail (`KpoolTailSpec`, Ring 8 Plätze bei k ≤ 4, 16 bei k 5–8) nach Token statt als einen Block → das 1024-Token-Aufwärmen vergab Block-IDs bis 162 bei 130 Blöcken Pool (k = 3: 155/131), Mamba-Zustände hinter dem Tensorende, „illegal memory access“ auf PP3. Fix: Tail = 1 Block wie der Ringpuffer + Assert gegen IDs außerhalb des Pools; Tests `tests/v1/worker/test_gpu_warmup_blocks.py` (fünf neue schlagen am alten Code fehl). Produktion k = 7 lag mit 115/126 knapp im Pool.
- **GLM-Entwurfslänge auf v14 (offen, Entscheidung Peuqui):** k = 5 gegen k = 7 Stufe 2 (`ab_v14k5_glm_2026-11-22a.log` + `-fortsetzung.log`, T P T P, AIfred brach T#3 um 19:01 ab, nachgeholt): AIfred-Sampling alle Textsorten 39,9 gegen 36,4 tok/s (+9,6 %), Decode kurz +7,9 %, GSM8K-Decode −2,4 %, GSM8K 29/29, Qualitätsantworten alle richtig, KV-Pool +12 %; langer Kontext 150k −16 %, 250k −8 %, Maximum +9 % (je eine Messung) → nach der Regel „Tempo und Qualität mindestens gleich“ nicht selbst umgestellt. Sweep k = 4 gegen k = 3 (`ab_v14k4_glm_2026-11-22a.log`, nur Client + `spec_length_probe`): AIfred-Sampling k 7/5/4/3 = 36,4/39,9/41,2/44,9 tok/s, Runde 67,9/60,0/55,8/51,5 ms; greedy 44,2/49,0/50,7/50,2; Decode lang nach 8,7k Token k = 4 62,5–64,3, k = 3 52,0–53,8 tok/s. Annahme je Position bei k ≤ 4 gleich wie bei k = 7 (der Ring mit 8 Plätzen rechnet nicht still falsch). **k = 4 gegen k = 7 Stufe 2 auf v14** (`ab_k4_glm_2026-11-23a.log`, T P T P, langer Kontext in allen vier Armen, P = Produktion v14): AIfred-Sampling alle Textsorten 41,0 gegen 36,4 tok/s (+12,7 %, Runde 56,0 gegen 68,1 ms), greedy 50,6 gegen 44,1 (+14,7 %), Decode kurz 47,3 gegen 44,6 (+6,0 %), Decode lang nach 8,7k Token 61,0/66,2 gegen 54,2/58,8 (+13 %), langer Kontext 150k/250k/Max Mittel aus je zwei Armen 56,4 gegen 46,9 tok/s (+20 %, Streuung der P-Arme 34–54), GSM8K-30 29/29, GSM8K-Decode (greedy) 64,4 gegen 68,3 tok/s (−5,7 %); Qualitätsantworten tokengleich zu k = 5 (alle richtig), KV-Pool 655 360 gegen 550 502 Token, GPU-Spitzen gleich. Einzige schlechtere Größe: greedy GSM8K-Decode; mit AIfreds Sampling ist Rechnen gleich (58,3 gegen 57,6). Peuqui 23.11. 06:15: „Ja, lass uns K4 benutzen.“ → **GLM-Produktion seit 23.11. 06:20 mit k = 4** (`--speculative-config` `num_speculative_tokens` 4, `--compilation-config` `cudagraph_capture_sizes` [5]; Baum v14 unverändert), Kette `chain_prod_v14k4_2026-11-23.sh` (Installationsskript kann seit 23.11. mehrere cmd-Ersatzpaare), Caches `*-glm-prod-v14k4-2026-11-23`, Sicherung `config.yaml.vor-prod-v14k4-glm-2026-11-23`, Kontrolle `validate_v14k4_glm_2026-11-23.log` (5/5, GSM8K 29/30, Decode kurz 47,3 tok/s, langer Kontext 50–58 tok/s), Tag `verified-2026-11-23-prod-v14-glm-k4`, Rücksprung auf k = 7 `rollback_prod_v14k4_2026-11-23.sh glm`. Der Sweep k = 2…7 (`chain_ksweep_glm_2026-11-23.sh`) lief auf Peuquis Wunsch nicht. Nächster Hebel: variable Prüflänge. Aufgeräumt 23.11. (Peuqui): QAD-Checkpoint `~/.cache/quality-ref-2026-11-22` und 75 unbenutzte Compile-Caches gelöscht (29 G), nur die 12 Produktions-Caches bleiben. Danach (Peuqui „sofern nicht mehr benötigt, weg damit“) die Arbeitsbäume merge-v12, v11, v12 und die drei Paketbäume entfernt (Zweige im Fork, 172 G frei); Rücksprünge v13 → v12 und v12 → v11 in `*.sh.baum-entfernt` umbenannt.
- **27B NVFP4-QAD gegen FP8 (Entscheidung Peuqui):** `qref_2026-11-22/report.md`, Tempo `ab_concurrency_27b_2026-11-22/` (Q F Q F): Decode eine Anfrage 77,8 gegen 57,0 tok/s (+36 %), GSM8K eine Anfrage 100,7 gegen 76,4 tok/s, drei gleichzeitige Anfragen gleich (≈ 43 gegen 42 tok/s je Anfrage). GSM8K-1319 QAD 1280 gegen FP8 1289 (nur QAD 3, nur FP8 12, McNemar p = 0,035), KL zum Original 0,0148 gegen 0,0023 Nats (6,4×), MMLU-Pro gleich. Nach „Qualität vor Tempo“ bleibt FP8.
- **GPU-Orc 0.12.x Hold-Ablauf in den Messskripten:** `gpu_log.sh` `gpu_orc_hold_take` (wartet, bis der Hold aktiv ist), `gpu_orc_hold_continues`, `gpu_orc_interruptible` (jeder Messschritt fragt alle 30 s nach; Ende-Anforderung bricht ab, rc 3), `gpu_orc_hold_release`; eingebaut in `ab_variant_2026-11-04.sh`, `qref_chain_2026-11-22.sh`, `ab_concurrency_27b_2026-11-22.sh`; Traps stellen die llama-swap-Config zuerst zurück. Live-Test mit Agent-Orc 22.11. 17:38–17:48 in drei Runden bestanden; AIfred forderte 19:00 die Karten an, Kette sauber beendet.

**Nachtrag 22.11. 15:00 (CET): Recherche und GLM-Hebel (Peuqui: „allem nachgehen, nicht später“). Produktion unverändert v13; Entwicklung jetzt auf `merge-1cat-2d218ab03` im Baum `1Cat-vLLM-merge-v14`.**
- **GLM-Entwurfslänge (Prüfstufe 2, nur Config):** k = 5 statt 7 (dazu `cudagraph_capture_sizes` [6], sonst wird jede Prüfrunde auf 8 Zeilen aufgefüllt) auf v13, A/B T P T P `ab_speclen_glm_2026-11-22c.log` (Probe `spec_length_probe_2026-11-22.py`, Daten `ab_gk5_glm_2026-11-22a/`): Runde 73,7 → 65,2 ms (weniger ist besser), Decode greedy alle 41,8 → 46,0 tok/s (+10 %, mehr ist besser), AIfred-Sampling (T 1,0, min_p 0,1, Denken low) alle 34,3 → 37,4 tok/s (+9 %), Prosa +11 %, Code +7 %, Rechnen AIfred +8 %, Rechnen greedy −5 % (Annahme 4,1 Token je Runde). Annahme je Position bei k = 5 gleich k = 7 (kleinerer Entwurfsblock kostet nichts). Je weggelassene Prüfposition ≈ 4,2 ms (Expertenvereinigung der Prüfrunde). k = 4 stürzt im Aufwärmen ab („illegal memory access“ auf PP3/V100, direkt nach dem ersten fusionierten spekulativen GDN-Metadatenschritt; `ab_gk4_glm_2026-11-22b/`, mit CUDA_LAUNCH_BLOCKING `ab_gk4dbg_glm_2026-11-22a/`), Ursache in Arbeit; k = 3 ungemessen. Probabilistischer Entwurf (k = 7) verworfen: AIfred-Sampling 34,4 → 33,1 tok/s (−3,8 %), `ab_speclen_glm_2026-11-22g.log`.
- **Fehler im Produktions-GLM gefunden und im Fork behoben:** (1) KV-Block-Zeroer nullte beim virtuell geteilten Index-Cache (kpool-Indexer, 64-Zeilen-Seiten) nur Seite b statt der 36 Seiten von Block b, also eine Seite eines fremden, ggf. lebenden Blocks (1Cat-Issue #1330, offen); Fix `kv_cache_view_page_rows` als einzige Quelle der Seitengröße (e5ce9e100 / 04bdbdb87), Test rot am alten Code. (2) Router-GEMM je MoE-Schicht doppelt (Modell und Runner), Fix a50713a62 / 0ef69f4e6, bitgleich.
- **Kernpakete (bitgleich auf V100 und RTX belegt, Mikrobenchmark im CUDA-Graph):** `_group_routing` als Sortierung (ca2c1b65a): GLM M = 8 13,4 → 2,1 µs (V100), 17,8 → 2,6 µs (RTX), DSv4 ebenso; KDA-Klebekerne 15 → 2 Kerne (b817aa185, 381a4eac7): 42,9 µs (V100) bzw. 37,5 µs (RTX) je Schicht weniger bei 8 Zeilen. Zusammen mit dem Router-Fix grob 3 ms je GLM-Runde (Mikromessung, Modell-A/B läuft).
- **Merge 1Cat main 2d218ab03** (23 Commits, 31f2937aa + Testkorrekturen fa0ea010f), Bau `build_merge_v14_2026-11-22.sh` (10:06 min, `_C` c1612da3ba71). Vorab-Quellprüfung: 92 Treffer, 3 neu, keiner sperrt oder ändert unsere Einträge; beobachten: Encoder-Cache bis 256/320 MiB, `mm_encoder_batch_size` 1 bei Bildlimit > 1, umgebautes Aufwärmen.
- **Geprüft und nicht betroffen bzw. verworfen:** 1Cat #1537/#1584/#1586 (nur synchrones Scheduling, wir laufen asynchron, 48/48 Boots), #1573 Strafterme (AIfred sendet keine), Samplerpfad mit min_p exakt und ohne Host-Sync, NVIDIA-Entwürfe fürs 27B (`draft_model`, im V2-Runner nicht vorhanden, rechnerisch höchstens 36 statt 57 tok/s), canada-quant-DFlash2-G fürs GLM (volle Attention, 16 GiB KV bei 524k, nur Englisch, +1,2 %), Fusion des SGLang-Indexer-Vorlaufs (bei uns ≤ 1,3 %).
- **27B NVIDIA NVFP4-QAD** (`/home/mp/.cache/quality-ref-2026-11-22/`, MTP-Kopf um 4 fehlende Tensoren aus dem Original ergänzt, Rest der MTP-Schicht bytegleich), `qref_2026-11-22/report.md`: KL zum Original QAD 0,0148 / FP8 0,0023 / RadixArk 0,0199 Nats, gleiches Top-Token 94,76 / 98,00 / 93,26 %, MMLU-Pro 878 / 879 / 849 von 1 400 (QAD gegen FP8 p = 1,0; 16 statt 5 unauswertbare), Nadeltest gleich. Stackdrift v5d → v13 null (FP8 0,0023 beide). Ohne `draft_token_map` (lm_head des QAD ist NVFP4). GSM8K und Tempo laufen in der Nachtkette.
- **Laufend:** `night_chain_v14_2026-11-22.sh` (Einheit `night-v14-2026-11-22`): A/B v14 gegen v13 (DeepSeek, GLM, 27B, T T P, `ab_v14_<key>_2026-11-22a.log`), dann GLM v14 k5 gegen k7 (T P T P, `ab_v14k5_glm_2026-11-22a.log`), dann QAD GSM8K + Tempo. GPU-Orc verlangt seit heute `owner` in `POST /hold` und `DELETE /hold`.

**Nachtrag 19.11. 17:30 (CET): PRODUKTION seit 19.11. 15:55–17:21: alle vier Einträge aus dem eingefrorenen Baum `1Cat-vLLM-v13` (DeepSeek-Werkzeugabbruch behoben), Tag `verified-2026-11-19-prod-v13`.** Am 19.11. um 12:55:35 brach ein Codine-Zug auf DeepSeek-V4 (v12) mit „Tool arguments at finish do not extend the streamed prefix“ ab (`tool_stream.py:94` über `flush_tool_calls`). Die Ursache liegt im DSML-Parser (`deepseekv32_tool_parser.py`, Basis von `deepseek_v4`), Umlaute spielen keine Rolle. (1) Parameter vom Typ array/object wurden als Rohtext gestreamt. Ist dieser Text kein gültiges JSON (`['a']`, `True`, `[1, 2,]`, Klartext, `[1e999]`), macht der Abschluss daraus einen JSON-String. (2) Ein Wrapper `arguments`/`input` mit Folgeparameter wurde im Stream ausgepackt, beim Abschluss nicht. Fix: Nicht-String-Werte gehen erst vollständig raus und werden wie beim Abschluss umgewandelt; den Wrapper entscheidet erst der nächste Parameter bzw. das Invoke-Ende. Dazu `find_tool_properties` auf `Sequence` und eine mypy-Korrektur in `utils.py`. So macht es auch der neue Upstream-Parser `vllm/parser/deepseek_v4.py` (vllm#45877); diesen Rückport hat Peuqui am 19.11. abgelehnt, der gezielte Fix bleibt. Entwicklung `merge-1cat-4f565bae3` 4db9ef961 + Testattrappen 6c2c1f616 (functiongemma/kimi_k2: `parallel_tool_calls` fehlte im Spec-Mock, auch auf 1Cat main rot). Neuer Test `test_streamed_arguments_match_finish_time_arguments`: am alten Code scheitern 24 von 33 Läufen, mit dem Fix alle grün; `tests/tool_parsers` je Datei: 44/48 grün, die zwei Attrappen-Dateien danach grün; `test_llama3_json` braucht ein gesperrtes HF-Modell (403); `test_qwen3xml::test_malformed_input[True]` ist vorbestehend (v12 und main gleich), der Parser wird in der Produktion nicht genutzt; beide bleiben laut Peuqui (19.11.) liegen, bis ein Eintrag `qwen3_xml` bzw. `llama3_json` braucht. Baum `1Cat-vLLM-v13` angelegt (Zweig `prod-v13` = prod-v12 + a849e3760 + 540d9eaf8, Bibliotheken bytegleich aus v12, `_C` bac291e18fe5; `make_prod_v13_2026-11-19.sh`). Umstellung (Prüfstufe 0, Fenster von Peuqui über AIfred, AIfred-Dienst währenddessen aus): Kette `chain_prod_v13_2026-11-19.sh dsv4 k7 glm fp8rtx` 15:55–17:21 (Log `chain_prod_v13_2026-11-19.log`), Caches `*-<key>-prod-v13-2026-11-19` (frisch), Kontrollen `validate_v13_<key>_2026-11-19.log`: je 5/5, GSM8K wie v12 (DeepSeek 28, 27B 27), Prefill/Decode wie v12; K7, GLM und 27B in allen acht Qualitätsfragen textgleich zu v12, DeepSeek motor/zug/code_bug anders formuliert und richtig (frische Caches). Live-Test `tool_stream_live_2026-11-19.py` an DeepSeek 17:22–17:27: 12/12 gestreamte Werkzeugzüge fehlerfrei (Umbenennen mit Umlaut-Pfad, Objekt/Liste, zwei Werkzeuge je Zug; `tool_stream_live_dsv4_2026-11-19.out`), kein „do not extend the streamed prefix“ im Journal; das Modell schrieb dabei sauberes JSON, den Fehlerfall belegen die Unit-Tests. Rücksprung je Eintrag `rollback_prod_v13_2026-11-19.sh <dsv4|k7|glm|fp8rtx>` (→ v12, Sicherungen `config.yaml.vor-prod-v13-<key>-2026-11-19`). In v13 wird nicht entwickelt; Entwicklung weiter auf `merge-1cat-4f565bae3` im Baum `1Cat-vLLM-merge-v12`. 1Cat-PR #1571 (gesendet 19.11. abends): Baum `1Cat-vLLM-pr-dsml-nonstring`, Zweig `pr-dsml-nonstring-stream` (2afa40e2d) auf main 1fa9c438b, Text `upstream-contrib/26-1cat-pr-dsml-nonstring-2026-11-19/PR.md` (Live = Entwurf); Doppelprüfung per merge-tree gegen alle 72 offenen PR-Köpfe: keiner ändert die sechs Dateien, kein Zusatzkonflikt.

**Nachtrag 18.11. 23:55 (CET): Aufgeräumt (Peuqui, Plattensichtung über AIfred), 198 GB frei (vorher 189 GB).** Gelöscht: `~/.cache/vllm` (Standard-Compile-Cache; die Produktion nutzt `~/.cache/vllm-*-prod-v12-2026-11-16`), alle Profile unter `~/.cache/nsys-runs/` (Ordner bleibt als nsys-Ausgabeort), `~/.cache/quality-ref-2026-11-05` (GLM-Original-Shard 62, bei Bedarf von HF nachladen), `~/.cache/triton-sm7x-wheel-*` (die Produktion nutzt `triton-sm7x-prod-2026-10-23` und `triton-sm7x-glm-prod-2026-10-25`), in `~/.cache/bench-scripts/` die Rohdumps `memdiag_glm_2026-11-16`, `qsa_dump_2026-10-17`, `ple_dump_out*`, `triton-cache-pr-gpu-2026-11-07-*`, dazu `v100-skinny/profiles` und der Arbeitsbaum `1Cat-vLLM-main-check-v12`. Verweise auf diese Pfade in älteren Nachträgen sind Historie. Bewusst behalten: `vllm-upstream-pr/.venv` (Tests der offenen vLLM-PRs #58016/#54758) und `v100-skinny/.venv-sm70-main` (Bau-venv der v12-Bauskripte).

**Nachtrag 17.11. 00:20 (CET): Aufgeräumt (Peuqui), 194 GB frei (vorher 99 GB).** Gelöscht: Test-, Diagnose- und Rücksprung-Caches (v10/v11, `*-mv12*`, `*-md[tp]*`, `*-hr[pf]*`, `*-v12-2026-10-31`), HF-Test-Cache, mypy-Caches, Bauordner von `main-check-v12` und `flash-attention-sm75`; 39 Arbeitsbäume (`remove_worktrees_2026-11-16.sh`, Zweige und Tags bleiben; die 74 offenen Änderungen von `pr-sm70-tests-2` als Commit 24fcd9a4f). Übrig 12 Bäume: `1Cat-vLLM`, `v12` (Produktion), `v11` (einziges Rücksprungziel), `work` (Ziel beider venvs), `merge-v12` (Entwicklung), `main-check-v12`, PR-Bäume der offenen #1535, #1536, #1347, #1286/#1348, #1282. `rollback_prod_v11_2026-11-14.sh` heißt jetzt `*.sh.baum-entfernt`. Ein entfernter Baum kommt per `git worktree add` aus seinem Zweig und einem Bau zurück; ein Rücksprung auf v11 kompiliert beim ersten Boot neu.

**Nachtrag 16.11. 23:00 (CET): PRODUKTION aller vier Einträge aus `1Cat-vLLM-v12` (prod-v12 = 0a694f29f), Tag `verified-2026-11-16-prod-v12`.** Bündel seit prod-v11 (Prüfstufe 1, nativ, `_C` bac291e18fe5): Merge 1Cat main b7baf7771 (37e7797db), Merge 1Cat main 4f565bae3 = Sammel-PR #1527 (c19c50908, Nachtrag 17:05 unten), Qwen4Exp-Testattrappen (ae77c1d10), **Block-FP8-Prefill-Arbeitsbereich nur bei aufgenommenem Prefill (0a694f29f)**. Befund dazu: 1Cats 280b02436 hielt den FP16-Entpackpuffer des QPN8-Block-Prefills (größte K×N-Schicht) dauerhaft, angelegt für jede Engine; GLM (Aufnahme nur Größe 8) verlor 128 MiB je Stufe, PP4 288 MiB, KV-Pool 511 180 statt 550 502 Token, die 516k-Anfrage lief nicht mehr durch. Belegt per Speicherhistorie (`memdiag_site/sitecustomize.py`, `memdiag_boot_2026-11-16.sh`, `memdiag_compare_2026-11-16.py`, Daten `memdiag_glm_2026-11-16/`): der ganze Unterschied je Stufe ist `fp8_block.py _ensure_block_qpn8_prefill_workspace`. Korrektur: Arbeitsbereich nur, wenn CUDA-Graphen mehr Zeilen aufnehmen, als die Schicht ohne FP16-Prefill bedient (8 auf SM70, 512 auf dem SM75-Tensorkern-Weg), sonst Puffer je Aufruf wie vorher; Fork 6597ec462 (nach der Umstellung, keine Produktionswirkung) hält ihn zusätzlich bei festem KV-Budget resident (wie 1Cats #1320 für QPN4). PR **#1535** (Zweig `pr-sm70-block-qpn8-prefill-workspace` e104e831a auf main 4f565bae3, Text `upstream-contrib/25-1cat-prs-2026-11-16/`). A/B (`ab_v12_<key>_2026-11-16a.log`, GLM Runde b `ab_v12_glm_2026-11-16b.log`, T = v12, P = v11): DeepSeek Prefill 2,28/2,29 s, Decode kurz 59,5/58,5 tok/s (16,8/17,1 ms, +1,7 %), Langkontext 150k–486k gleich, GSM8K 28/29 (Aufgabe 8 in beiden Armen im Längenlimit); GLM (Runde b) Prefill 3,87/3,87 s, Decode kurz 42,36/41,24 tok/s (23,6/24,2 ms, +2,7 %), Langkontext 84,7–91,2/84,9–90,3 ms je Schritt (Rauschen), Pool 550 502, ctxmax 516k TTFT 197,76/198,02 s, GSM8K 29/29; 27B alles gleich, Texte 7/8 tokengleich. DeepSeek- und GLM-Texte weichen seit #1527 von v11 ab (gestern auf b7baf7771 noch tokengleich), alle gelesen und richtig. Umstellung `chain_prod_v12_2026-11-16.sh` 21:11–22:46, Caches `*-<key>-prod-v12-2026-11-16` frisch, Sicherungen `config.yaml.vor-prod-v12-<key>-2026-11-16`, Kontrollen `validate_v12_<key>_2026-11-16.log` je 5/5 (DeepSeek 2,28 s, Decode kurz Median 54,1 bei Einzelwerten 54,1/59,4/54,0, v11-Kontrolle 54,2/58,5/60,2; K7 2,29 s; GLM 3,86 s, 42,37 tok/s, Pool 550 502; 27B 5,54 s, 57,09 tok/s, Texte 8/8 gleich), alle abweichenden Texte gelesen. Rücksprung `rollback_prod_v12_2026-11-16.sh <key>` (→ v11). In v12 wird nicht entwickelt; Entwicklung auf `merge-1cat-4f565bae3` im Baum `1Cat-vLLM-merge-v12`. **Offen: stiller GLM-Hänger bei knappem Pool** (T#2 der A/B, 18:07): ctxmax blieb in einem einzigen Engine-Schritt stehen, KV-Auslastung zuletzt 53 %, keine Preemption, PP0/PP3 warteten im KDA-Prefill (`prepare_chunk_indices` → `.tolist()`), PP4 startete die Sparse-Attention, alle Karten 100 % (Stapel `hang_glm_mv12_2026-11-16/`); 1Cats Startprüfung `_kv_cache_memory_needed` hielt 1,61 GiB Bedarf gegen 1,68 GiB verfügbar für ausreichend, vLLM meldete selbst „Maximum concurrency … 0.97x“. **Geklärt 23:45:** Ursache ist die Lücke zwischen Startprüfung und fertigem Pool: die Prüfung vergleicht je Rang den Gesamtspeicher mit einer Anfrage, der Pool nimmt danach die kleinste Blockzahl aller Ränge und teilt sie bei GLM in Zustands- und Verlaufsblöcke (`get_max_concurrency_for_kv_cache_config` mit `device_state_blocks`); unter 1,0x wird eine Anfrage nahe `max_model_len` angenommen und nie fertig. Versuch `hangrepro_glm_2026-11-16.sh` mit v12 und 0.968 (Pool 493 704, 0.94x, Ledger 1,61/1,61 GiB): Aufwärmen bricht mit „illegal memory access“ im DFlash2-Entwurfsgraphen auf PP4 ab (`dflash/speculator.py` propose → `run_fullgraph`, mit `CUDA_LAUNCH_BLOCKING=1`; `speculative_config.enforce_eager` schaltet den SM70-DFlash2-Graphen nicht ab, daher kein Kernname). Korrektur Fork 44021d12d: `check_pool_holds_max_model_len` verweigert den Start unter 1,0x mit klarer Meldung (Beleg-Boot 0.968: „The KV cache pool holds 493,704 tokens, fewer than one request … (0.94x)“); unsere Einträge liegen bei 1,02/1,03/1,05/3,25x. PR **#1536** (Zweig `pr-kv-pool-max-model-len` b2521d866). Nicht geklärt: warum der Entwurf bei zu kleinem Pool ins Leere greift; durch die Prüfung nicht mehr erreichbar. Die Prüfung ist noch nicht in Produktion (v12 = 0a694f29f), gehört ins nächste Bündel (Stufe 0).

**Nachtrag 16.11. 17:05 (CET): 1Cat-Sammel-PR #1527 nachgezogen, A/B v12 gegen v11 läuft.** 1Cat (yangzhuxinyzx) mergte 15:22 mit #1527 34 PRs auf main 4f565bae3, darunter 17 von uns (#1216, #1276, #1362, #1408, #1413, #1502–#1504, #1506–#1508, #1512–#1514, #1516, #1517, #1520; Einzelheiten Gedächtnis `project_pr_round_2026-10-27`). Offen von uns: #1221, #1278, #1282, #1286, #1347, #1348; ohne Merge geschlossen #1279, #1280. Fork: Zweig `merge-1cat-4f565bae3` (gepusht), Baum `1Cat-vLLM-merge-v12`, aufgesetzt auf den Merge von main b7baf7771 vom 15.11. (`merge-1cat-b7baf7771` 37e7797db, jetzt ebenfalls gepusht), Merge c19c50908: 30 Konfliktstellen in 8 Dateien; Host-Reduce-Dateien bleiben unsere (main hat #1216 nur als PR-Fassung = unser 33c79f2b0, wir haben Kanal-Log, Copy-Engine-Modus, Capture-Schutz darauf), `kernel.py` nimmt main's `TopologyAllReduceConfig` und behält `HostReduceConfig`/`tp_prefill_overlap_min_tokens`, Sampler nimmt main's Referenz-Rückfall unter Stream-Capture. Stille Doppelung behoben: `cuda_communicator.py` hätte den `HostReduceCommunicator` zweimal angelegt (der erste mit gepinntem Puffer verwaist); Zählprüfung „Zeile im Ergebnis öfter als in beiden Eltern“ findet sonst nichts. 1Cats doppeltes `register_fake` (BA-masked) gibt es im Fork nicht. Testkorrektur ae77c1d10 (Qwen4Exp-Attrappen, auf main 7 rot, mit Fix 76/76 auf V100 und RTX). Bau `build_merge_v12_2026-11-16.sh` 9:12 min, `_C` bac291e18fe5. GPU-Tests 115 Dateien je Kartentyp (`gputests_merge_v12_{v100,rtx}_2026-11-16/`), 16:09–16:44, kein Hänger; 7 rote Dateien, alle auf reinem main 4f565bae3 (Baum `1Cat-vLLM-main-check-v12`, `gputests_maincheck_v12_2026-11-16/`) mit exakt denselben Fallzahlen rot → 1Cat-Altfehler: `test_gguf_turbomind_model_moe` (PP-Gruppe fehlt im Test), `test_sm70_nvfp4_qpn2_scales` und `test_qwen35_gguf_collective_boundary` (Attrappen auf nicht vorhandene Funktionen), `test_sm70_fp8_group_sizes` (gated-SiLU nur Gruppe 128), `test_sm70_grouped_codecs` (Hash-Fixierung), `test_sm70_nvfp4_prescaled_batch` und `test_sm70_qpn2_m32_packed_input` (M 17–32 nicht bitgleich zur 8-Zeilen-Stückelung, keine NaN; nur V100). Architektur-Sperren auf allen seit v11 geänderten Zeilen (26 Treffer) geprüft: keine blockiert DeepSeek, GLM oder das 27B auf RTX-Stufen. Nachgetragen: Am 15.11. lief bereits eine volle A/B des b7baf7771-Merges gegen v11 (`chain_ab_v12_2026-11-15.sh`, Logs `ab_v12_{glm,dsv4}_2026-11-15a.log`, Werte auf v11-Niveau), das 27B wurde 14:02 von außen beendet. Jetzt: `chain_ab_v12_2026-11-16.sh dsv4 glm fp8rtx` (T T P, Variante `mv12`, weil `*-v12-2026-10-31` die Caches vom 15.11. hält), Logs `ab_v12_<key>_2026-11-16a.log`.

**Nachtrag 15.11. 07:15 (CET): Testrunde nach v11 abgeschlossen, Karten frei, AIfred-Intelligence neu gestartet (07:12, Peuquis Auftrag).** Neu: #1520 (Zweig `pr-sm70-stale-tests-5` auf main 9b349e712, eigener Bau `build_tests5_2026-11-15.sh`): `test_sm70_long_attention_rows.py` Referenzen mit gleicher Chargenform (V100 75/75, main 10 rot), Flash-V100-Paged-Prefill-Skips unter SM70 (anchored_swa, compact_pages), neuer bitgenauer `tests/v1/worker/test_kv_block_copy.py` (6 Tests, Mutanten rot; überlappende Paare erzeugt der Scheduler nicht, Ziele stets frisch aus `get_new_blocks`). #1506 um f36fc56b0 (ein SM70-Gate für alle GGUF-TurboMind-Tests, `tests/kernels/quantization/gguf_turbomind_support.py`), 30dace72d (compressed_tensors: INT8-CUTLASS-Probe als Fixture, SM70-Marlin- und hadacore-Skips) und bba5ff3f6 (test_fp8: Erwartung nach gewähltem Kern, TRITON_ATTN-fp8e4nv-Skip unter sm89), Text aktualisiert. Fork `merge-1cat-119cae740` = 12fb7b9e6 (c36116de9 qwen4exp-Attrappe, 328b015b3 test_fp8, dazu die fünf Testcommits), alle betroffenen Dateien auf V100 und RTX ohne Fehler (`scratchpad/fork_tests_{v100,rtx}/`). vLLM #59804: Hinweis gepostet (07:11), dass 1Cats Host-Rückfall (7faa7f682) die Gleichstandsgruppen oberhalb des Minimums schließt; unser Fork auf RTX und V100 ohne Abweichung bei gesetztem k (22 400 Fuzz-Zeilen, 15 reine Top-p-Zeilen ±2 Token Rundung); kein eigener PR (upstream vermeidet die Host-Synchronisation bewusst). GGUF-Stand bei 1Cat erhoben (Gedächtnis `reference_1cat_gguf_path_status`, Nachtrag 15.11.); Peuqui: vorerst nicht ausbauen. Offen: nichts Dringendes; die lauten Lücken der Liste unten bei Bedarf; PRs #1502–#1508, #1512–#1514, #1516, #1517, #1520 warten auf 1Cat.

**Lückenliste Turing/SM70 (Peuqui 14.11.: laute Lücken erst beheben, wenn ein Modell sie braucht; Tests ehrlich per begründetem Skip; stille sofort).** Stand 15.11. 05:00, Belege `gputests_afternoon_2026-11-14/`, Agentenberichte der Nacht.

| Lücke | Art | Woran erkennbar | Wo | Was zu tun wäre, wenn ein Modell sie braucht |
|---|---|---|---|---|
| Flash-V100-Kerne für anchored SWA und kompakte Sliding-Seiten auf Turing | laut | „Kernel supports only Volta GPUs.“ (TORCH_CHECK) | `test_sm70_flash_v100_anchored_swa.py` (5), `test_sm70_flash_v100_compact_pages.py` (6) auf der RTX | Turing-Fassung der Kerne oder Routing auf FA2-sm75 |
| GGUF-TurboMind (lattice, LUT4, affine, Expert-Bank, DMV, Segment-Prefill) auf Turing | laut | `requires_sm70` (Admission), TORCH_CHECK „requires SM70“; der Lader wählt auf Nicht-SM70 ohnehin den nativen GGUF-Weg | `test_gguf_{device_transcode,dmv,segment_prefill,turbomind_model}.py` (18/2/2/31 auf der RTX) | GGUF läuft bei uns über llama.cpp; vor GGUF in vLLM auf Turing einen Turing-Korrektheitstest des ggml/BLAS-Rückfalls schreiben (Q5_K-HMMA-Gate `runtime_dequant_blas.cu:371` ist Volta) |
| INT8-W8A8 auf Turing | laut | `cutlass_scaled_mm` fehlt im reinen sm_70-Bau | `test_compressed_tensors.py` (5 auf der RTX) | Bau mit sm_75 für die CUTLASS-Ziele oder Triton-Weg |
| act_order auf SM70-Marlin, MXFP8-MoE (E8M0-Skalen) über SM70-Marlin, `hadacore_transform` nicht gebaut | laut | Ablehnung im Marlin-Dispatch bzw. fehlender Op | `test_compressed_tensors.py` (je 1 auf der RTX) | Kernfassungen nach Bedarf |
| Triton-Decode gruppiert D_QK=576 auf Turing | laut | ValueError „No grouped decode attention tile fits“ (seit #1516) | `test_triton_decode_attention.py` (16 übersprungen auf der RTX) | Aufteilung BLOCK_DMODEL 512 + DPE 64 auch ohne MLA (gemessen 51 200 B mit (16,8)) |
| Triton-FP8-KV (fp8e4nv) unter sm89, auch `TRITON_ATTN` (`kernel_unified_attention`) für Modelle ohne eigenes Backend mit `--kv-cache-dtype fp8` auf der RTX | laut | Triton: „type fp8e4nv not supported in this architecture“, beim ersten Forward | `test_decode_attention_fp8`, `test_fp8.py::test_online_quantization[*-fp8]` auf der RTX | Triton-Grenze; unsere Produktion nimmt auf der RTX eigene Backends (GLM5_SM70_SPARSE, DeepSeek sparse, 27B FLASH_ATTN mit auto-KV); bei Bedarf fp8e5- oder fp16-KV auf Turing bzw. E4M3-Umweg wie Flash-V100 |
| TurboMind-MoE mit Expert-Bias (`fp8_sm70_moe.py`, `mxfp4_sm70_moe.py`) | laut | Ablehnung in Python | — | Bias-Epilog wie bei Marlin (#1507) |
| `copy_block_ids` / `_copy_kv_blocks_kernel` (1Cats `partial_prefix_cache`, #1297) ohne Test | still, aber abgeschaltet | — (falsche Kopie gäbe falsche Zustände) | `vllm/v1/worker/utils.py:517` | bitgenauer GPU-Test, vor dem Einschalten Pflicht (in Arbeit) |

Keine Lücke, nur veraltete Tests (werden korrigiert): `test_fp8.py::test_online_quantization` auf der RTX (erwartet Marlin-int32, Turing behält FP8-Gewichte), `test_sm70_long_attention_rows.py` (1 ulp seit 1Cats 4392c5853, Referenz mit gleicher Splitzahl rechnen), `test_qwen4_exp_v2.py` (Attrappe ohne `prefill_overlap`).

**Nachtrag 15.11. 04:30 (CET): PRODUKTION aller vier Einträge aus `1Cat-vLLM-v11` (prod-v11 = f1ece7100), Tag `verified-2026-11-15-prod-v11`.** Bündel seit prod-v10 (Prüfstufe 1, nativ): SM70-Marlin-Bias dense + MoE (150981135, 8a2584b4c, 09efea0f8; `_C` 6d8fb59eb21f, `_moe_C` dedc2eaae4ff; Prüfbau 14.11. 23:07 ohne Arbeit, alle 18 Bibliotheken bytegleich), GDN-Verify-Projektion unter der Engine-FP8-Policy (0bb8af12b), FLA-Shared-Memory und eigene Geräteabfrage ohne CUDA-Kontext (969dfdea0, a1048ae98), Flash-V100-Ratchet-Umbau (38e1c2ec4), gruppierte e4m3-Route für explicit groups (ac8ecc2e7, #1517), Triton-Decode-Kachel nach Shared Memory (f1ece7100, #1516), Testcommits (#1506-Merge 4b995ea8d, Marlin-Helfer 6cb399866 u. a.). A/B `chain_ab_v11_2026-11-14.sh` 23:08–01:51 (T T P, T = merge-v8 f1ece7100, P = v10), Logs `ab_v11_{dsv4,glm,fp8rtx}_2026-11-14a.log`: DeepSeek Prefill T2/P3 2,29/2,28 s, Decode kurz 58,48/58,49 tok/s (17,1 ms), Langkontext je Schritt 54,2–65,9/54,2–66,1 ms, Texte 8/8 tokengleich, GSM8K 29/29; 27B 5,54/5,58 s, 56,48/57,19 tok/s (17,7/17,5 ms), Langkontext 44,0–68,0/44,0–68,4 ms, GSM8K 27/27, `zug` anders formuliert und richtig (84 km/h). GLM Prefill 3,87/3,87 s, Decode kurz 41,24/41,19 tok/s (24,3 ms), Rundenzeiten 77,0/76,8 ms, Texte 8/8, GSM8K 29/29, aber Langkontext T2 an allen 4 Punkten über P3 (+0,5 bis +3,5 %) → Runde b `chain_ab_v11b_2026-11-15.sh` (T P, Langkontext in beiden Armen, Log `ab_v11b_glm_2026-11-15a.log`): 78,8/78,8, 84,4/84,5, 87,6/87,6, 90,4/90,1 ms = Rauschen. Baum per `make_prod_v11_2026-11-14.sh` (Bibliotheksliste = v10), Umstellung `chain_prod_v11_2026-11-14.sh dsv4 k7 glm fp8rtx` 02:37–04:27 mit frischen Caches `*-<key>-prod-v11-2026-11-15`, Sicherungen `config.yaml.vor-prod-v11-<key>-2026-11-15`, Kontrollen `validate_v11_<key>_2026-11-15.log`: DeepSeek 2,28 s, 58,52 tok/s (17,1 ms), GSM8K 29; K7 2,28 s, 52,75 tok/s (19,0 ms); GLM 3,86 s, 41,20 tok/s (24,3 ms); 27B 5,56 s, 57,28 tok/s (17,5 ms), GSM8K 27; Robustheit je 5/5; K7 und GLM tokengleich zur v10-Kontrolle, DeepSeek `zug`/`code_bug` und 27B `zug` anders formuliert und richtig; KV-Pools unverändert (509 292 / 317 261 / 550 502 / 851 394). Rücksprung `rollback_prod_v11_2026-11-14.sh <key>` (→ v10). In v11 wird nicht entwickelt. Abends geöffnet: PRs #1512–#1514, #1516, #1517; vLLM #54758 per Force-Push auf noreply + Signed-off-by (DCO grün, Peuqui). Weiter offen: Testkorrekturen (`long_attention_rows` Referenz gleicher Splitzahl, `test_fp8` Turing-Erwartung, `test_qwen4_exp_v2` Attrappe `prefill_overlap`), Skips + Lückenliste laut/still, Test für `copy_block_ids`.

**Nachtrag 14.11. 17:30 (CET): PRs #1512 (GLM-Tool-Parser) und #1513 (Marlin-Testhelfer) geöffnet, #1506 nachgezogen; langes GPU-Paket wartet auf AIfred.** #1512: Zweig `pr-glm-tool-stream-prefix` auf main d722fab7c (441e7f975 Fix, 6f4a77f94 Test, Signed-off-by per `rebase --signoff`); ohne GPU 116 grün (vier Parser-/Stream-Dateien), neuer Test gegen den main-Parser 8 von 12 rot; Live-Test an Produktion 8 Anfragen (4 Prompts × 2) fehlerfrei. #1513: Fork 6cb399866 (Marlin-Helfer packen über `gptq/awq_marlin_repack`, Generatoren SM70-bewusst), PR-Zweig `pr-sm70-marlin-test-helpers` (Baum `1Cat-vLLM-pr-sm70-marlin-test-helpers`, Bibliotheken aus `pr-sm70-tests-3` = main-Bau 573073e611b1) 6ba0d74a3 auf d722fab7c. Belege `gputests_afternoon_2026-11-14/ev_*` (kurzes Paket 17:06–17:14 mit GPU-Orc-Halt, AIfred-Freigabe): `test_marlin_gemm.py` Zweig 115 grün/60 übersprungen/2 rot auf V100 und RTX, main 561 rot/32 grün; `test_moe.py -k marlin` Zweig 179/7/2, main V100 232 rot, RTX 234 rot; die je 2 roten sind die Bias-Tests (#1507). Fork-Gegenprobe mit #1507 steht als erster Schritt in `long.sh` (Ergebnis als Kommentar an #1513 nachreichen). #1506: bec0f4126 (Triton-Decode-Skip nach `get_max_shared_memory_bytes` < 196608 statt nur SM70): V100 85 grün/32 übersprungen, RTX 16 rot (gruppiert D_V=512, D_QK 128/192: 73 728/81 920 B > 65 536; echte Aufgabe im Kern: Blockwahl nach Shared-Memory-Budget), main RTX 48; Text aktualisiert (zehn Commits). Langes Paket `gputests_afternoon_2026-11-14/long.sh` (jetzt mit `-u 06:15` und Marlin-Fork-Lauf vorn) startet nach AIfreds Fertig-Meldung über `evening_chain.sh`-Muster (Halt, long, Halt lösen); 19:00–19:30 frei halten, falls AIfred läuft.

**Nachtrag 14.11. 16:30 (CET): PRODUKTION aller vier Einträge aus `1Cat-vLLM-v10` (prod-v10 8bb110910), Tag `verified-2026-11-14-prod-v10`.** Anlass: AIfred meldete 14:20:28 einen GLM-Abbruch „Tool arguments at finish do not extend the streamed prefix“ (flush_tool_calls). Ursache: `glm4_moe_tool_parser._build_args_json_so_far` streamte offene Nicht-String-Werte roh, der geschlossene Wert ist `json.dumps(_deserialize(...))`; Längendiff schickte kaputtes JSON (True/true, Klartext ohne Anführungszeichen, "\n5\n" vor einem weiteren Argument, kompaktes Objekt). Seit prod-v8 bricht 1Cats Endprüfung 958205854 den Zug ab, vorher kam das kaputte JSON still an. Fix im Fork 33a951f41 + Test 08025edfb (12 Formen zeichenweise, Präfix nach jedem Zeichen; alter Code 8 rot). v10 = prod-v9 + nur dieser Fix, Bibliotheken byte-gleich aus v9 (`make_prod_v10_2026-11-14.sh`), Prüfstufe 0. Kette `chain_prod_v10_2026-11-14.sh` 14:46–16:29: DeepSeek Prefill 2,30 s, Decode kurz 58,53 tok/s (17,1 ms), GSM8K 29/30; K7 2,29 s, 52,81 tok/s (18,9 ms), 30/30; GLM 3,86 s, 41,02 tok/s (24,4 ms), 29/30; 27B 5,55 s, 56,58 tok/s (17,7 ms), 27/30; alle Robustheit 5/5; K7 und GLM tokengleich zu v9, abweichende Texte (DeepSeek zug/code_bug, 27B zug) gelesen und richtig. Rücksprung `rollback_prod_v10_2026-11-14.sh <key>` (→ v9). Dabei ein Fehler von mir: Ich hatte AIfred `~/.cache/prod-switch-2026-09-29` zum Löschen freigegeben, darin lagen alle Config-Sicherungen; Ordner neu angelegt, Stand gesichert, Rücksprünge v9 → v8 und älter nur per Nachbau. Als Nächstes: Kurztests, Live-Test der gestreamten Werkzeugaufrufe an GLM v10, dann Karten an AIfred (lokaler GLM-Arbeiter); PR an 1Cat (Zweig `pr-glm-tool-stream-prefix`).

**Nachtrag 14.11. 14:30 (CET): Weitere 1Cat-Testfehler ohne GPU behoben, Fork um #1506 ergänzt; GPU-Prüfungen warten (AIfred nutzt die Karten: 11:45 DeepSeek-K7, ab ca. 14:00 GLM).** (1) Marlin-Testhelfer im Fork (uncommittet, `marlin_utils_test.py` packt über `gptq/awq_marlin_repack`, Generatoren und Repack-Vergleiche SM70-bewusst): `test_marlin_gemm.py` auf V100 und RTX 117 grün/60 übersprungen statt 561 rot; `test_moe.py -k marlin` 115 grün, offen nur `test_batched_fused_marlin_moe` (bf16/int8-Aktivierungen; angepasst, GPU-Prüfung offen). (2) Ratchet `test_flash_v100_trace_golden` auf 1Cat main: forward 121 > 113, größte aktive Funktion 250 > 200, private Zugriffe 13 > 11. Zweig `pr-sm70-trace-ratchet` cc2940ce2 (Fork 38e1c2ec4): Konstanten nach `flash_v100/config.py`, Brücke und D256-Zulassung zerlegt, Fehlertext ausgelagert; danach 108/200/4; Trace-Ereignisse byte-gleich (Helfer ohne aufgezeichnete Präfixe); 94 Flash-V100-Testdateien ohne GPU gleich main bis auf die Golden-Datei. PR-Text `24-1cat-prs-2026-11-13/pr-sm70-flash-v100-ratchet.txt`, PR öffnen nach GPU-Prüfung. (3) FP8-Routen-Schnappschuss (`test_sm70_fp8_kernel_selection`): seit 1Cats 495fb442a (Bisect) lehnt NativeBindings die Probe ohne Policy-ABI ab; Probe nutzt jetzt Plan-Attrappe, alle 550 Fälle wieder gleich dem Schnappschuss vom 03.10.; als Commit in #1506. (4) `test_flash_v100_build_architecture`: unser f2674c58c machte 7.5 zum Ziel, Test nicht mitgezogen; als Commit in #1506 (Titel jetzt 76 Dateien). (5) Fork-eigene Fehler: 52bfc180b, GLM-`kda.py`, `kpool_compress.py` fragten `current_device_index()` (legt CUDA-Kontext an, CPU-Tests scheiterten) → a1048ae98; 1Cats neuer KDA-Dispatch-Test traf unser `_project_inputs` (df65c5ab1) → 3186e3161 (beim Rebase von #1286 nötig). (6) #1506 in den Fork zusammengeführt (4b995ea8d, 2 Konflikte zur #1506-Fassung gelöst). Offen mit GPU: Marlin-Batched-Test, Flash-V100-GPU-Tests für den Ratchet, `test_cudagraph_dispatch`, alle #1506-Dateien im Fork; dann Marlin-Helfer committen und PRs öffnen.

**Nachtrag 14.11. 11:10 (CET): MoE-Bias in #1507, maskiertes BA-Op als #1508, FLA-Importfehler im Fork behoben** (Peuqui 10:00: Force-Push ja, MoE-Bias angehen, BA-Op richtige Lösung). Force-Pushes: #1506-Kopf jetzt 13d6dfdc1 (Nachricht berichtigt), Fork `merge-1cat-119cae740` mit berichtigter Nachricht (150981135, da7cd3b63). Fork weiter: 8a2584b4c (gemeinsamer Header `csrc/quantization/marlin/sm70_marlin_metadata.cuh` für Dense- und MoE-Dispatch, vorher zeilengleiche Kopien), 09efea0f8 (MoE-Bias: nach dem GEMM `bias[e]·w` per FMA auf jede gültige Zeile, Regeln wie der Speicherepilog, Expert-Parallel-Zeilen bleiben unberührt; `test_sm70_marlin_bias.py` 52/52 grün auf V100 und RTX, auf main 119cae740 52 rot; vorher/nachher gleiche Zahlen in allen SM70-Marlin-Testdateien), 0bb8af12b (BA-Op: maskiertes Op in `CONFIGURED_OPERATORS` mit Wrapper und Fake, opaker Policy-Op `sm70_gdn_ba_verify_dispatch`, Bindung der FP8-Linear-Policy beim Schichtbau statt des Schalters `enable_sm70_gdn_ba_verify`; Kopplung der GDN-Datei 407 → 404; `test_sm70_native_policy.py` 91/91 statt 1 rot), 969dfdea0 (FLA: unser a6d6d3e82 rief beim Import `torch.cuda.current_device()` und legte einen CUDA-Kontext an; jetzt `current_platform.resolve_device_id(None)`, 1Cats `test_fla_context_free_import.py` wieder grün). Gebaut mit `build_merge_v8_moebias_2026-11-14.sh` (`_C` 6d8fb59eb21f, `_moe_C` neu). PRs: #1507 um Umbau und MoE-Bias ergänzt (Titel „dense and MoE paths“), #1508 neu (Zweig `pr-sm70-gdn-verify-policy`, Bibliotheken aus dem 119cae740-Bau kopiert), #1506 verweist auf #1507/#1508. Belege `gputests_moebias_2026-11-14/`, `gputests_bamasked_2026-11-14/`. Keine Produktionswirkung (kein Produktionsmodell nutzt Marlin mit Bias oder den Verify-Weg); ins nächste Stufe-1-Bündel. Noch offen: `check_shared_mem` bewertet auf 1Cat main Index 0 (gemischte Rechner), PR-Angebot; auf main rot und unverändert: `test_fused_sigmoid_gating_delta_rule.py` (16 auf V100), `test_gdn_full_forward_device_gate.py` (1), `test_qwen3_5_quantization.py` (2), `test_gpu_model_runner_v2_kv_zero.py` (3); `test_marlin_gemm.py`/`test_moe.py` SM70-Testhelfer; TurboMind-MoE (`fp8_sm70_moe.py`, `mxfp4_sm70_moe.py`) lehnt Expert-Bias in Python ab.

**Nachtrag 14.11. 09:55 (CET): RTX-Hänger geklärt und behoben, Marlin-Bias als #1507 eingereicht.** Hänger in `test_compressed_tensors.py`: `test_qwen3_coder_awq4_moe_postload…` macht CPU-Post-Load im pytest-Prozess (startet den libgomp-Pool von torch 2.10), die nächste geforkte EngineCore hängt in ihrer ersten parallelen CPU-Op (`gpu_input_batch.py:164`). Belege `gputests_testpr4_2026-11-14/`: Test 19 + 25 → Timeout 7 min, 25 allein 23 s; ganze Datei mit `OMP_NUM_THREADS=1` oder `spawn` ohne Hänger. main verdeckt es, weil dort der bf16-Logprob-Test per `hf_runner` CUDA im Elternprozess initialisiert und vLLM danach spawn erzwingt (Fork-Warnung main 2×, Zweig 15×). Die frühere Annahme „gescheiterte EngineCore bleibt am Leben“ war falsch; Produktion nicht betroffen (Multiproc-Worker mit `OMP_NUM_THREADS=1`). Fix: Test 19 per `create_new_process_for_each_test()`; RTX 8 rot/13 grün/5 übersprungen ohne Hänger (main 11/12/3), V100 8 grün/18 übersprungen (main 15 rot). Als Commit 13d6dfdc1 in #1506 (jetzt 75 Testdateien, Text aktualisiert). Die 8 RTX-Fälle sind echte Lücken auf Turing: INT8-W8A8 braucht `cutlass_scaled_mm`, das der reine sm_70-Bau nicht enthält (5), act_order auf SM70-Marlin (1), `hadacore_transform` fehlt (1), MXFP8-MoE (1). Marlin-Bias: Fork `merge-1cat-119cae740` 150981135 (Fix) + da7cd3b63 (`test_sm70_marlin_bias.py`, 16 Fälle grün auf V100 und RTX, auf main 119cae740 16 rot), Differenzprobe bitgleich in allen 12 Fällen, Gegenprobe ohne Permutation 43–48 daneben; PR #1507 (Zweig `pr-sm70-marlin-bias` auf main cb97f379b, Text `upstream-contrib/24-1cat-prs-2026-11-13/pr-sm70-marlin-bias.txt`). Keine Produktionswirkung (kein Produktionsmodell hat Marlin-Schichten mit Bias), gehört ins nächste Stufe-1-Bündel. Neu gefunden: `test_marlin_gemm.py` ist auf SM70 561/593 rot ohne Rechenfehler (Testhelfer packt das upstream-Layout in Python, Generator erzeugt abgelehnte Kombinationen; Gedächtnis `reference_sm70_marlin_test_helper_layout_2026-11-14`). Offen: MoE-Marlin lehnt Bias weiter ab; Turing-Lücken oben; fp8_qpn8-BA-maskiert-Op, Ratchet und die übrigen Punkte vom 07:00-Nachtrag.

**Nachtrag 14.11. 08:40 (CET): Test-PR #1506 an 1Cat geöffnet** (Zweig `pr-sm70-stale-tests-4` auf main 156cdaf1b, 6 thematische Commits, 76 Dateien; Text `upstream-contrib/24-1cat-prs-2026-11-13/pr-sm70-stale-tests-4.txt`). Belege `gputests_testpr4_2026-11-14/`: V100 Zweig 72/74 Testdateien grün (rot nur test_fp8 Marlin-Bias, trace_golden Ratchet), main 72/74 rot; RTX Zweig 67/74 grün, main 67/74 rot, nirgends mehr rote Fälle als auf main. Zurückgehalten: `test_compressed_tensors.py` (Diff `23-1cat-test-pr-2026-11-08/obsolete-on-main-156cdaf1b/test_compressed_tensors.py.held-back.diff`): auf der RTX hängt die ganze Datei dann bei `test_compressed_tensors_mxfp8_moe_setup` — der Fall scheitert auch auf main (MXFP8-MoE läuft über SM70-Marlin, das FP8 mit E8M0-Skalen ablehnt: echte Lücke auf Turing), allein in Sekunden, nach den vorigen Fällen bleibt die gescheiterte EngineCore aber am Leben und der Client wartet in `wait_for_engine_startup` (py-spy-Abzug am Kind scheiterte an ptrace). Ursache offen; betrifft womöglich auch Fehlboots in Produktion. 1Cat main inzwischen cb97f379b (#1505, nur Kern-Digest), keine Überschneidung mit #1502–#1506.

**Nachtrag 14.11. 07:00 (CET): PRs an 1Cat #1502 (Stack-Limit + Worker-Testattrappen), #1503 (Sampler-Pivot), #1504 (Fähigkeits-Kopien entfernt + GDN-Split-Stubs) geöffnet**, Texte in `upstream-contrib/24-1cat-prs-2026-11-13/`, alle Zahlen aus den Läufen dieser Nacht (`gputests_v100_followup_2026-11-14/`, `gputests_v100_recheck_2026-11-14/`, `gputests_recheck2_2026-11-14/`, A/B v9). Test-PR-Baum `1Cat-vLLM-pr-sm70-tests-3`: 31 rote Dateien der Testreihe bewertet, 20 Korrekturen auf V100 grün, offen bleiben test_fp8 (Marlin-Bias), trace_golden (Ratchet), native_policy (unvollständig eingebundenes Op), fp8_kernel_selection, prefix_decode_rows, long_context_attention-Benchmark und die alten long_attention_batch/rows, batched_gemm_layouts, gguf_turbomind_model_moe (Einzelheiten `23-1cat-test-pr-2026-11-08/agent-reports/ERGEBNISSE.md`). Gedächtnis `feedback_update_pinning_tests_with_code_2026-11-14`: vier dieser Fehler kamen aus unseren gemergten PRs. Offen außerdem: wer 03:00–03:52 per httpx an das GLM-v9 schickte (AIfred-Seite klären; A/B-Arme sollten fremde POSTs im Journal melden), HF-Testcache 52 GB (Löschen = `rm`, Peuqui), scipy im vLLM-venv (7 Tests, Installation nur mit Freigabe).

**Nachtrag 14.11. 06:40 (CET): PRODUKTION aller vier Einträge aus `1Cat-vLLM-v9` (prod-v9 50699d616), Tag `verified-2026-11-14-prod-v9`.** Umstellung 05:17 DeepSeek, 05:33 K7, 05:48 GLM, 06:14 27B (`chain_prod_v9_2026-11-14.sh`, frische Caches `*-<key>-prod-v9-2026-11-14`, Sicherungen `config.yaml.vor-prod-v9-<key>-2026-11-14`). Kontrollläufe `validate_v9_<key>_2026-11-14.log` alle bestanden (Robustheit je 5/5): DeepSeek Prefill 2,28 s, Decode kurz 58,51 tok/s (17,1 ms), GSM8K 29, Langkontext 54,2–65,8 ms je Runde bis 486k, Texte gleich dem ersten T-Arm; K7 2,28 s, 52,78 tok/s (18,9 ms), `zug` und `code_bug` anders formuliert als die v8-Kontrolle, beide richtig (84 km/h; `+1` entfernt); GLM 3,86 s, 41,13 tok/s (24,3 ms), GSM8K 29, KV 550 502, alle Texte tokengleich; 27B 5,54 s, 57,28 tok/s (17,5 ms), GSM8K 27, `zug` anders formuliert, richtig (84 km/h). Rücksprung `rollback_prod_v9_2026-11-14.sh <dsv4|k7|glm|fp8rtx>` (→ v8). In v9 wird nicht entwickelt.

**Nachtrag 14.11. 05:30 (CET): Bündel v9 besteht die Stufe-1-A/B, Umstellung aller vier Einträge auf `1Cat-vLLM-v9` läuft.** A/B `chain_ab_v9_2026-11-14.sh` 02:16–05:09 (T T P, Logs `ab_v9_{dsv4,glm,fp8rtx}_2026-11-14a.log`), T = `merge-1cat-119cae740` 50699d616 (prod-v8 + Stack-Limit, Sampler-Pivot, 1Cat main 156cdaf1b, #1498 statt unseres Helfers, Testcommits; nur Python, `_C` e0d78a32faf3). Ergebnis T1/T2/P3: DeepSeek Prefill 2,28/2,28/2,28 s, Decode kurz 58,50/58,50/58,51 tok/s (17,1 ms), Langkontext je Runde 32k–486k T2 gegen P3 54,2/54,2 bis 65,7/66,2 ms; GLM Prefill 3,87/3,86/3,86 s, Decode kurz 41,23/41,16/41,21 tok/s (24,3 ms), Langkontext 78,9/78,7 bis 91,1/90,2 ms (±3 % ohne Richtung); 27B Prefill 5,54/5,54/5,56 s, Decode kurz 57,18/57,19/57,17 tok/s (17,5 ms), Langkontext gleich. KV-Pools gleich (509 292 / 550 502 / 851 394), Speicherspitzen je Karte ±60 MiB, GSM8K 29/29/27 je Arm gleich, alle acht Qualitätstexte je Modell tokengleich, Bilder erkannt. Auffällig: Ein fremder lokaler Client (`python-httpx/0.28.1`, Journal llama-swap) schickte 03:00–03:52 rund 30 Chat-Anfragen an das gerade geladene GLM-v9, parallel zu GSM8K und Qualitätslauf von T1 (GSM8K dort 4,5 statt 66 tok/s, Annahme 2,69 statt 5,57, 1 836 statt 125 s; erster T-Arm, zählt nicht), und seine Anfrage von 03:41:01 lud das Modell nach dem Entladen neu (GLM-T2 „bereit nach 0 s“). Die letzte fremde Anfrage endete 03:52:12, vor den T2-Messungen; T2, P3, 27B und alle Kontrollläufe ohne Fremdlast. User-Agent passt zu AIfred (meldete 02:06 „Ende“). Baum `1Cat-vLLM-v9` (Zweig `prod-v9` = 50699d616, gepusht) per `make_prod_v9_2026-11-14.sh`; Umstellung `chain_prod_v9_2026-11-14.sh dsv4 k7 glm fp8rtx` seit 05:17 (frische Caches `*-<key>-prod-v9-2026-11-14`, Kontrollläufe `validate_v9_<key>_2026-11-14.log`, GPU-Orc-Halt), Rücksprung `rollback_prod_v9_2026-11-14.sh <key>` (→ v8).

**Nachtrag 14.11. 00:50 (CET): Bündel v9 vorbereitet, 1Cat main 156cdaf1b nachgezogen, PR-Entwürfe neu.** Zweig `merge-1cat-119cae740` (Baum `1Cat-vLLM-merge-v8`, nur Python seit prod-v8): fc7a70239, 2237431cf (Stack-Limit), c61ec3dbd (Sampler-Pivot), 73596e638 (totes `if compact is not None` entfernt, belegt: die kompakte Strecke gibt nie None zurück), e22cafee8 (Rundungstest ruft die kompakte Strecke direkt; die Pivot-Strecke sagt die Rundungsmarge nie zu; Mutationsprobe Marge 0 → Fall [0] rot), 859833396 (Merge 1Cat main 156cdaf1b: #1498 macht alle `is_device_capability`-Abfragen beim Kompilieren zur Konstante, #1500 Flash-Next-Retention nur mit `qsa_host_kv`), 9f1ec8e6d (unser Helfer `compiled_capability.is_sm70_device` entfernt, 1Cats Fassung ist allgemeiner; GDN-Datei wieder gleich 1Cat). RTX-Tests: Sampler 213 grün/7 rot (nur scipy), Kapazitätsdateien 1090 grün/1 rot (bekannte Reihenfolge-Abhängigkeit `mtp_fc_gather[9]`); Quellprüfung ohne blockierende Sperre. Qwen4Exp `mtp_moe_u13`: Auswahl prüft SM70 je Gerät plus TP4, Kern prüft SM70 → erledigt (nur SM72 inkonsistent, nicht unsere Karten). SM70-Testreihe (489 Dateien, 1Cat main + Korrekturen vom 08.11.) läuft aus; Folgeläufe `v100_followup_2026-11-14.sh` (PR-Tests auf V100, rote Dateien gegen reinen main), danach `chain_ab_v9_2026-11-14.sh dsv4 glm fp8rtx` (T T P, Halt per GPU-Orc). PR-Entwürfe `upstream-contrib/24-1cat-prs-2026-11-13/`: Stack-Limit (unverändert), Sampler (neu, Zweig `pr-sampler-pivot-smallest-logit`, Baum `1Cat-vLLM-pr-sampler-pivot-floor`), Kapazität umgebaut zu `pr-sm70-capability-copies` (Teststubs: main 23 rot `TypeError device_id`; vier lokale Kopien entfernt); der alte Zweig `pr-compiled-sm70-capability` ist durch #1498 überholt (ungeöffnet). Noch offen: Marlin-Bias auf SM70 (main 156cdaf1b unverändert), fp8-Doku `cache.py` (noch falsch), Ratchet.

**Nachtrag 13.11. 23:30 (CET): ALLE vier Einträge laufen aus `1Cat-vLLM-v8` (prod-v8 fe40dd63e), Tag `verified-2026-11-13-prod-v8`.** Umstellung 21:27 DeepSeek, 21:43 K7, 21:58 GLM, 22:39 27B (Peuqui: alles auf den neuesten Baum, keine Versionsmischung). Caches `*-<key>-prod-v8-2026-11-13` frisch kompiliert (`chain_prod_v8_2026-11-13.sh`, `MAKE_ENTRY_FRESH=1`). A/B Stufe 1 gegen Produktion (`ab_v8_{dsv4,glm}_2026-11-13a.log`, `ab_v8b_fp8rtx_2026-11-13b.log`): DeepSeek Decode kurz 17,1 statt 17,9 ms (58,5 statt 55,9 tok/s, +4,7 %), Langkontext 32k–486k je Runde −2,8 bis −3,4 %; GLM 24,3 statt 24,8 ms (41,2 statt 40,3 tok/s, +2,1 %), Langkontext −1,3 bis −3,7 %; 27B in allen Größen gleich v5d (1Cats MTP-Beschleunigungen #1472/#1478/#1491 greifen nur auf Volta); Prefill, KV-Pools (509 292 / 550 502 / 851 394 Token), GSM8K, Bilder gleich; alle abweichenden Texte gelesen, inhaltlich richtig. Unterwegs behoben: (1) 27B-T-Arm brach in Dynamo ab, weil 1Cats #1491 `is_device_capability(70)` in den kompilierten GDN-Ausgabepfad legte → zentraler kompilierfester Helfer `vllm.platforms.compiled_capability.is_sm70_device` (e985e7071), vier Kopien darauf umgestellt (358d70eda), 1Cats rote GDN-Split-Tests repariert (fe40dd63e); (2) `make_variant_entry` und `extract_prod_entry` vertragen gefaltete cmd-Zeilen (AIfreds Config-Schreiber); (3) GLM-Name in A/B- und Kontrolllauf-Skripten. Kontrollläufe: DeepSeek, K7, 27B bestanden; **GLM scheiterte im ersten Boot mit leeren Caches am KV-Check** (RTX-Stufen `non_torch` 0,65 statt 0,02 GiB, PP0 1,17 statt 1,80 GiB KV), zweiter Boot bestanden. **Ursache gefunden:** Ein beim kalten Autotuning ausprobierter Triton-Kern mit starkem Register-Spill hebt das Stack-Limit des Treibers auf der RTX von 1 024 auf 10 240 B (V100: 1 424 B); die Local-Memory-Reservierung (Stack × 72 SMs × 1 024 Threads ≈ 0,63 GiB) bleibt stehen, `empty_cache` gibt sie nicht frei (Diagnose `diag_lmem_glm_2026-11-13.out`). Korrektur im Entwicklungsbaum `1Cat-vLLM-merge-v8`: `determine_available_memory` setzt das Stack-Limit nach dem Aufwärm-Forward auf den Wert davor zurück (`CudaRTLibrary.cudaDeviceGet/SetLimit`); Test `tests/distributed/test_cudart_stack_limit.py` (Limit 10 KiB belegt ≥ 4 KiB × Threads, Zurücksetzen gibt alles frei; RTX und V100 grün); Prüf-Boot kalt läuft (`fix_lmem_glm_2026-11-13.out`). vLLM upstream: #58926 geschlossen (V1-Runner entfernt), #54758 per Merge-Commit ohne Force-Push wieder mergebar (Teil für die entfernte `uses_fa4_hd256_kernel` entfällt). Nächstes Bündel: diese Korrektur, Sampler-Gleichstand (Top-k+Top-p auf Nicht-SM70), Testkorrekturen auf neuem main, PRs an 1Cat.

**Nachtrag 13.11. 17:10 (CET): Merge v8 gebaut und getestet, Nachtkette läuft; Störung durch Cache-Aufräumen behoben.** Merge 8018abc2d + DeepSeek-Parser 36b3887bc (upstream-Semantik: `invoke` im V3.2-Rahmen bleibt ein Aufruf; 1Cats Rahmen-Regel zurückgenommen, Peuqui einverstanden), Zweig `merge-1cat-119cae740` gepusht; Bau `build_merge_v8_2026-11-13.sh` 11:14 min, `_C` e0d78a32faf3. Architektur-Sperren der geänderten Quellen: keine für unsere Pfade (Python-Sperren je Gerät über `resolve_device_id`; neue SM70-only-C++-Prüfungen nur in SM70-gesperrten Kernen; `mtp_moe_u13` (Qwen4Exp) ohne eigene Sperre → vor Qwen4 prüfen). GPU-Tests (73 Dateien je Kartentyp, `gputests_merge_v8_{v100,rtx}_2026-11-13/`): V100 66 grün, RTX 68 grün; alle 12 roten Dateien scheitern auf reinem 1Cat main 119cae740 (Baum `1Cat-vLLM-main-check-v8`, `gputests_maincheck_v8_2026-11-13/`) mit exakt denselben Zahlen → 1Cat-Altfehler (u. a. `long_attention_batch/rows`, `batched_gemm_layouts` auf V100, `topk_topp_tied_cutoffs` auf RTX). **Störung 16:14:** Das 27B startete nicht (`Errno 2` im `torch_compile_cache`), weil kopierte Produktions-Caches per absolutem Pfad auf Caches verwiesen, die ich um 15:20 gelöscht hatte; GLM ebenso betroffen. Behoben: kaputte Teile nach `*.defekt-2026-11-13` verschoben, 27B-Aufwärm-Boot 2:54 min ok, `cleanup_caches_2026-11-07.sh` prüft jetzt Verweise (Gedächtnis `reference_cache_copies_reference_source_2026-11-13`). **Nachtkette** `night_chain_v8_2026-11-13.sh` seit 17:01 (Einheit `night-chain-v8`): Aufwärm-Boots GLM, DeepSeek, K7 (mit GPU-Orc-Freigabe; erster Versuch 16:58 scheiterte am STT-GPU-Worker auf Karte 2), dann `chain_ab_v8_2026-11-13.sh dsv4 glm fp8rtx` (T T P T P, Langkontext in Arm 2/3, Logs `ab_v8_<key>_2026-11-13a.log`). Hilfsskripte `make_variant_entry`/`ab_variant` auf den neuen GLM-Namen gezogen. **Sampler-Fehler gefunden** (nächstes Bündel): Der allgemeine Triton-Top-k/Top-p-Pfad (alle Nicht-SM70-Karten) verwirft bei Top-k+Top-p die gleichwertige Gruppe am Top-p-Schnitt (behält 2 statt 19), 1Cats kompakte Strecke trifft die Referenz auch auf SM75; Gedächtnis `project_sampler_topk_topp_tie_bug_2026-11-13`.

**Nachtrag 13.11. 16:10 (CET): Freitagsliste, 1Cat-Welle vom 09.–10.11., Nachzug von 1Cat main 119cae740 läuft.** (1) 27B-Langzeitprobe 09.11. 00:55–04:40, 22 Zyklen bei 37,7–41,4 h Laufzeit (`chain_lz_q27_2026-11-08.out`): langsame Boots (Median-Prefill 8 490 Token > 6,2 s statt ≈ 5,54 s) v7 in Produktionsform 0/22, v7 mit Proben 2/22 (6,67 s und 6,83 s), v6 als Gegenprobe 0/22. Die Gegenprobe greift nicht, der v7-Code zeigt die Ausreißer aber → 27B bleibt auf v5d; Host-Reduce-Proben in beiden langsamen Boots unauffällig (2,49–2,53 wie schnelle), Host-Reduce also nicht die Ursache. (2) 1Cat hat am 09.–10.11. 23 unserer PRs gemergt (#1187, 1217, 1218, 1228, 1235, 1236, 1273, 1293, 1294, 1344, 1345, 1346, 1349, 1365, 1406, 1410, 1411, 1415, 1416, 1417, 1418, 1420, 1421), teils mit eigenen Reparaturen über Sammel-PRs #1448–#1479; 14 offen, meist „retained for qualification“ in den Entwurfs-Sammlern #1448–#1463. #1414: 1Cat fand eine Rekursion im qwen3_coder-Leerblock-Pfad (600 leere Blöcke in einem Delta → RecursionError) und legte eine iterative Korrektur bei; eingebaut als f5ccaa160 auf `pr-bp-openai-frontend-tools` mit Regressionstest (ohne Fix 8/16 rot, mit 226 grün), gepusht, Kommentar an 1Cat. Produktion nicht betroffen (das 27B mit qwen3_coder läuft aus v5d ohne diesen Code; v7-Einträge nutzen deepseek_v4/glm47). Laut 1Cat sind #1279/#1280 durch #1282 und #1414 durch #1462 ersetzt, die PRs sind aber noch offen. vllm#58926 hat seit 12.11. wieder einen Merge-Konflikt (Rebase = Force-Push, Peuqui). (3) AIfred hat am 09.11. 06:27 den GLM-Eintrag in `GLM-5.3-Flash-320B-A18B-NVFP4-DFlash2-vllm` umbenannt (auch `--served-model-name`); die Rücksprünge v6…v7 lesen ihre Einträge jetzt über `extract_prod_entry_2026-11-13.py`, der umbenannte Einträge unter dem alten Namen findet und Kopf und `--served-model-name` umschreibt (Trockenlauf v7/v6f: cmd gleich, nur Baum und Caches ändern sich). (4) Platte 51 → 121 GB frei: HF-Testcache, alte Compile-Caches (27B-Probe, Rücksprungziele), mypy-/Python-Caches, pip-Cache (`cleanup_list_2026-11-13.txt`); alte Bäume per `remove_worktrees_2026-11-13.sh nach-v7` (19 GiB, Peuqui). (5) Nachzug: Baum `1Cat-vLLM-merge-v8`, Zweig `merge-1cat-119cae740` = `fork-main-v6` 75fdbf415 + `git merge origin/main` 119cae740 (286 Commits, 43 Konfliktdateien, rerere aus), Bau `build_merge_v8_2026-11-13.sh`. Danach #1414-Fix in den Fork, GPU-Tests, Stufe-1-A/B je Modell, 27B auf die neue Basis (1Cats schnelleres Qwen-MTP #1472/#1478/#1491) und Testkorrekturen auf dem neuen main (Gruppe A neu). AIfred-Dienst aus, Karten bei vllm-research (AIfred-Intelligence hat Vorrang).

**Nachtrag 08.11. 11:40 (CET): Volle SM70-Testreihe von 1Cat main, Korrekturen in Arbeit; Pause bis Freitag (Kontingent 72 %).** 458 Dateien auf den drei V100 (Fenster mit AIfred-Intelligence, Vorrangwächter `yield_guard_2026-11-08.py`): 380 grün, 78 rot (681 rote Fälle). Fünf Helfer haben 77 davon im Baum `1Cat-vLLM-pr-sm70-tests-2` korrigiert (uncommittet, nur `tests/`; Gruppe Konfiguration unfertig). Drei echte Fehler im Code gefunden (SM70-Marlin lehnt den Bias ab, den FP8-Marlin übergibt; falsche fp8-Doku in `cache.py`; 1Cats Komplexitätsgrenze im Flash-V100-Code überschritten). Alles mit Stand, GPU-Listen und offenen Entscheidungen in `upstream-contrib/23-1cat-test-pr-2026-11-08/agent-reports/ERGEBNISSE.md`. Kartenprüfung der 63 fertigen Dateien läuft (`gputests_sm70_fixcheck_2026-11-08/`). `pytest_1cat.sh` legt jetzt das venv-`bin` auf den PATH (ninja). Optimierung: kein Hebel ≥ 1,5 % in Sicht, GLM-Destillation erst ganz am Ende (Peuqui). Übergabe `.agent-orc/handover.md`.

**Nachtrag 08.11. 02:45 (CET): Qwen3.8-27B-FP8-RTX läuft seit 02:11 mit eingeschränktem Entwurfsvokabular (weiter aus `1Cat-vLLM-v5d`, prod-v5d ae0d76216). Tag `verified-2026-11-08-prod-v5d-q27-draftvocab`.**
- **Volle A/B bestanden** (Stufe 2, `chain_ab_dv98k_q27_2026-11-08.sh`, Log `ab_dv98kv5d_fp8rtx_2026-11-08a.log`, 01:14–02:09, T T P T P, Langkontext in T2 und P3; T = v5d + `draft_token_map` `v100-skinny/tools/draft_vocab/qwen38-flash-next-de-en-code-98304.json`, P = Produktion v5d): Runde 40,7 gegen 42,3–42,5 ms bei gleichen Runden (80/82/87) und gleicher Annahme (1,39/1,33/1,20); Decode kurz (Median) 57,19/57,18 gegen 54,69/54,67 tok/s (17,5 gegen 18,3 ms/Token, +4,6 %); Decode nach 8 490 Token 64,27/64,23 gegen 61,89/61,88 tok/s; GSM8K 27 gegen 26 richtig, Decode 77,24/77,21 gegen 74,46/74,44 tok/s (+3,7 %), Annahme 3,286 gegen 3,296; Langkontext 184k/250k/260k Schritt 59,0/65,7/66,7 gegen 60,7/67,4/68,6 ms (43,7/38,7/39,6 gegen 43,0/37,7/38,5 tok/s, −2,5 bis −2,8 % je Schritt), erstes Token 175,36/270,85/286,32 gegen 175,86/271,28/286,56 s (gleich); Prefill 8 490 Token 5,53–5,55 s (1 529–1 535 tok/s) in beiden Armen; Texte 8/8 tokengleich T gegen P; Karten 0/2 46 921/46 919 gegen 46 925/46 925 MiB; KV-Pool 851 394 gegen 876 615 Token (−2,9 %, der eingeschränkte Entwurfskopf ≈ 0,5 GB je Rang). Boot 107 s (P5 109 s).
- **Umstellung** (`chain_prod_dv98k_q27_2026-11-08.sh`, Einheit `prod-dv98k-q27`): einzige cmd-Änderung `draft_token_map` in der `--speculative-config`, Caches `*-fp8rtx-prod-v5d-dv98k-2026-11-08`, Sicherung `~/.cache/prod-switch-2026-09-29/config.yaml.vor-prod-v5d-dv98k-fp8rtx-2026-11-08`, Rücksprung `rollback_prod_dv98k_q27_2026-11-08.sh fp8rtx`. **Kontrolle `validate_v5d_dv98k_fp8rtx_2026-11-08.log` (02:11–02:31) bestanden:** Prefill 5,53 s (1 534 tok/s), Decode kurz 57,18 tok/s (17,5 ms/Token), Präfix-Cache 68 000 von 68 040 Token (49,95 → 0,25 s), Denkfeld getrennt, Robustheit 5/5, GSM8K 27/30 (77,27 tok/s), Langkontext 184k/250k/260k 175,63/271,15/286,41 s (59,0/65,7/66,7 ms/Schritt), 8 Texte tokengleich zum A/B-T1 und händisch gelesen richtig (Zug 84 km/h, Kuanda zurückgewiesen), KV-Pool 851 394, GPU-Spitzen 46 921/46 919 MiB. Ausgabeordner `validate_v5d_dv98k_fp8rtx_2026-10-31/` (das Skript hängt ein festes Datum an).
- **1Cat-PR #1421 offen (06:45): sieben veraltete SM70-Tests an main angepasst** (Zweig `pr-stale-sm70-tests` 5b0ce3b2f auf main c98a8d664, Baum `1Cat-vLLM-pr-stale-sm70-tests`, Texte `upstream-contrib/23-1cat-test-pr-2026-11-08/stale-sm70-tests/`, Live-Text = Entwurf). Auf main 71 rote Fälle (V100, Standard-Triton 3.6.0, `gputests_maincheck_stock_v100_2026-11-08/`), mit dem PR 181 grün (`gputests_pr_stale_final_v100_2026-11-08/`), pre-commit und mypy grün. Ursachen: Attrappen nach #1398 (`allow_penalties=`, `penalties_state`), 85a45b396/1ca9ea9f8 (`sparse_rejection.envs` weg), c9d825d5c (`native_ops`), 495fb442a/deadbde95 (`gdn_policy`, `_allocate_core_attn_out`), #1369 (MTP-MoE-Zulassung 1–80 Zeilen), Top-k/Top-p-Test mit fester Zeilenzahl (Zeile 7 liegt mit torch 2.10 im FP32-Rand und geht zu Recht dicht). **Für unsere Testläufe wichtig:** Mit dem sm7x-Triton im `PYTHONPATH` scheitern die sechs Graph-Fälle von `test_sm70_mtp_moe_fp16.py` (Triton-Referenz rundet auf Tensorkernen anders als der exakte native Kern); das war der Unterschied der Läufe vom 07.11. (10 rot) zu heute (4 rot), kein Fehler. In den Fork kommt die Korrektur mit dem nächsten main-Nachzug. Volle Durchsicht aller 458 SM70-Testdateien (ohne `tests/models`) steht aus, braucht Karte 1 für 2–4 h, Fenster mit AIfred-Intelligence abgesprochen (Peuqui 08.11.: AIfred hat derzeit Vorrang); `run_pytest_per_file.sh` kann dafür jetzt `-u <Uhrzeit>` (keine neue Datei nach der Zeit, Rest in `not_run.txt`).
- **Sitzung hing 03:01–06:25:** ein Testbefehl mit `rm -rf` wartete auf Freigabe (`rm` steht auf „ask“); AIfred-Intelligences Kartenanfrage von 03:35 blieb so bis 06:26 offen. Gedächtnis `feedback_check_clock_before_gpu_start` ergänzt (in autonomen Phasen kein `rm`/`ssh`).
- **Beim späteren v7-Wechsel des 27B muss `draft_token_map` mit** (die Probe vom 07.11. lief schon auf v7 mit dem Schalter, `ab_dv98k_fp8rtx_2026-11-07a.log`).
- **1Cats #1367 (K16-Zwilling an die nächste Projektion) betrifft das 27B nicht:** In beiden v7-Profilen (`q27-v7-{prefill,decode}16k-1107`) läuft kein K16-Pack- und kein Zwei-Phasen-Kern. Die K16-Übergabe gehört zum Volta-Weg bei M 17–32; auf der RTX nimmt der Decode (M = 4 bei MTP 3) den gepackten Kern `fp8_qpn8_sm70_kernel`, M 9–512 unseren m16n8k8-Kern `fp8_qpn8_mma_sm75_kernel`. Unser Host-Allreduce umgeht also nichts → kein Hebel.
- **GLM-Host-/Übergabezeit zerlegt: kein Hebel über der Schwelle.** Werkzeug `~/.cache/bench-scripts/pp_round_split_2026-11-08.py <capture.sqlite>` (kritischer Pfad je Decode-Runde aus der vorhandenen Aufnahme `glm-v7-decode16k-1107`, Erfassung „Decode kurz“, 40 Runden; Gegenprobe `dsv4-v6f-longdecode-1107`, 38 Runden). Runde unter nsys 78,94 ms (Median, weniger ist besser): S0 bis zum Senden 24,15 (GPU leer 0,97), Sprünge 0,28/0,36/0,37/0,40, S1/S2/S3 11,02/10,96/10,07 (leer 0,53/0,71/0,52), S4 bis zum Broadcast 21,10 (leer 0,41), Broadcast 0,01. Die „6,8 ms Host/Übergabe“ vom 07.11. waren zu grob: auf dem Pfad liegen 1,41 ms Übergaben und 3,14 ms leere GPU, davon nur 0,77 ms in Lücken > 50 µs (S0 0,47 ms beim Vorbereiten der Eingaben zu Rundenbeginn; S1–S3 je 0,07–0,10 ms zwischen Empfang und erstem mHC-Kern), der Rest sind Startlücken zwischen Graph-Knoten (S0 ≈ 700 Kerne je Runde). Die GLM-Sprünge tragen 5/6/7/8 Tensoren (je Stufe ein weiterer Hilfszustand für den DFlash2-Entwurf), jeder als eigenes NCCL-SendRecv (Folgekerne je 21–34 µs); DeepSeek sendet einen Tensor je Sprung (0,14–0,16 ms). Eine Sendung je Sprung spräche beim GLM ≈ 0,8 ms je Runde (≈ 1,0 %), die Host-Lücken ≈ 0,77 ms (≈ 1,0 %): beide GLM-eigen und unter 3 % → notiert, nicht verfolgt. DeepSeek: Lücken > 50 µs 0,03 ms je Runde, nichts zu holen. Offener GLM-Hebel bleibt die Entwurfsannahme (Destillation; Peuqui 08.11.: erst ganz am Ende).
- **Langzeitprobe 27B heute Nacht vorbereitet:** Baum `1Cat-vLLM-v7probe` (Zweig `q27-hostreduce-probe-v7` = prod-v7 525327866 + beide Host-Reduce-Proben 4382b8f91/a94525dd6, gepusht; `make_v7probe_2026-11-08.sh`, Bibliotheken bytegleich v7), Einträge `v7probe` und `v6lz` (prod-v6 33a070e99 = Stand der Ausreißer, Positivkontrolle; der alte `v6`-Eintrag zeigt auf `1Cat-vLLM-main-v6`, der inzwischen auf v7-Stand ist), dazu `dv98k` (v7 in Produktionsform). Kette `chain_lz_q27_2026-11-08.sh` (Zyklen v7probe → v7 → v6, je Boot + Kurz-Client, Start bei ≥ 36 h Laufzeit und 10 min ohne geladenes Modell, Schluss 04:40, endet beim ersten gescheiterten Arm), Auswertung `lz_summary_2026-11-08.py`; Timer `lz-q27.timer` So 22:45 (Ausgabe `chain_lz_q27_2026-11-08.out`, Logs `ab_{v7probe,v6lz}_fp8rtx_2026-11-08lz<n>.log`). Aufwärmboots 02:41–02:52 (`chain_lz_warm_q27_2026-11-08.sh`, frisches System, 15,4 h): v7probe / v7 / v6 Prefill 5,55 / 5,53 / 5,53 s, Decode kurz 57,44 / 57,32 / 57,19 tok/s, Probe 2,49–2,51 GB/s je Richtung. Fragmentierungsprotokoll `buddyinfo-log` seit 02:41 wieder an (`buddyinfo_2026-11-08.csv`; lag seit dem Absturz 07.11. 11:11 still).

**Nachtrag 07.11. 22:45 (CET): GLM-Runde, frische nsys-Profile auf v7** (`chain_nsys_glm_v7_2026-11-07.sh`, `~/.cache/nsys-runs/glm-v7-{prefill,decode}16k-1107`, Auswertung `nsys_stage_report_2026-11-07.py <a.sqlite> [<b.sqlite>]`, Vergleich mit `glm-v6a-*-1106`).
- **Prefill 16 256 Token** (unter nsys 6,82 s, v6a 7,53 s): S0 (RTX, 14 Schichten) bleibt Engpass mit ≈ 5,3 s Rechnen (6 642 ms belegt, 1 344 ms NCCL-Warten, vor allem Leeren der Pipeline), V100-Stufen 3,0–3,4 s, S4 4,6 s. Durch die 1024er-Stücke MoE S0 −822 ms, V100 je −310 ms, S4 −690 ms. QPN8-FP8 auf der RTX nimmt bei M = 1024 Entpacken + cuBLAS (S0: Entpacken 323 ms) statt des m16n8k8-Kerns (M 9–512); je Token billiger als der Kern bei M = 512 (v6a 1 340 ms), also kein Hebel. Neu sichtbar: NCCL-Broadcast (S0 1 064 ms) = Warten, Prefill-Zeit in den A/Bs unverändert.
- **Decode** (sauber nur Erfassung „Decode kurz“; „Decode lang“ enthält ein neues Vorfüllen des 16k-Prompts, 154 KDA-Prefill-Kernel): 42 Runden in beiden Profilen, 82,5 ms je Runde (v6a 84,5, Unterschied = FP8-Entwurf von v6c). Je Runde S0 23,4 ms (MoE 13,2), S1–S3 je 9,8–10,7 (MoE 4,9–5,5), S4 21,5 (MoE 8,3, gepackter QPN8-FP8-Kern `fp8_qpn8_sm70_kernel` 7,2 ms bei 62 Aufrufen: Projektionen, LM-Kopf, Entwurf), Rest ≈ 6,8 ms Übergaben/Host. MoE je Schicht RTX 0,94 / V100 0,73 ms (1,29×, Bandbreite 1,34×) → MoE-Decode auf der RTX bei GLM schon an der Bandbreite.
- **PP-Übergabe gemessen** (`pp_hop_latency_2026-11-07.py`, 256 KiB = 8 Zeilen mHC): NCCL Send/Recv mit P2P aus 178–182 µs je Sprung, über gepinnten Host-Speicher 191–199 µs → kein Hebel (4 Sprünge ≈ 0,7 ms je Runde).
- **QPN8-FP8-Kern bei kleinem M im CUDA-Graph gemessen** (`qpn8_graph_sweep_2026-11-07.py`, JSON `qpn8_graph_sweep_gpu{0,1}_…`): der gepackte Kern (S0 5,0 + S4 7,2 ms je GLM-Runde) erreicht auf der RTX bei GLMs Formen schon 500–586 GB/s (M = 8), auf der V100 633–814 GB/s; die „44–64 %“ vom 20.10. waren Python-Dispatch im Messaufbau (Einzelaufrufe ohne Graph). Bester Split je Form auf der RTX für GLM nur +2 bis +4 % (≈ 0,3 ms je Runde) → **kein GLM-Hebel**. 27B-TP2-Formen auf der RTX bei M = 4 (MTP 3): Split 8 statt 16 bei o_proj (K 3072) 32,2 → 28,4 µs und down_proj (K 8704) 90,5 → 76,2 µs, übrige gleich. **Korrektur 22:55:** Das wählt die Auslastungsregel `fp8_qpn8_occupancy_split_k` (seit 20.10., 6c0ef8efb, auch in v5d) zur Laufzeit schon (N = 5120: 160 Blöcke > 144 Plätze, Split 8); der Sweep hatte nur die Tabellenwahl als „Produktion“ genommen. **Kein QPN8-Hebel**, auch nicht fürs 27B; offen nur N = 6144/7168 bei M = 8 (wenige Prozent je Kern, unter der Schwelle).
- **GLM-Hebel danach:** Entwurfsannahme (≈ 3,05 von 8 Token je Runde; Destillation vorgemerkt) und die ≈ 6,8 ms Host-/Übergabezeit je Runde (CPU-Seite zerlegen, nsys mit CPU-Spur); MoE an der Bandbreite, PP-Übergabe kein Hebel.
- **A/B 27B-FP8-RTX v7 gegen v5d bestanden (Stufe 1, 22:33–23:31, `ab_v7_fp8rtx_2026-11-07a.log`, Laufzeit ≈ 11 h):** Prefill 8 490 Token 5,55/5,57 gegen 5,56/5,55 s, Rundenzeit bei Temperatur 0,7 43,6–44,1 gegen 43,8–44,1 ms, Decode kurz (Median) 54,22/54,20 gegen 54,68/54,67 tok/s (Text 0 und 2 bei v7 schneller, Text 1 langsamer → Annahme je Text), GSM8K 27/27 gegen 26/26 (Annahme 3,305 gegen 3,296, Decode 74,95 gegen 74,46 tok/s), erstes Token 184k/250k/260k 175,83/271,20/286,53 gegen 176,11/271,35/286,53 s, Decode dort gleich, Texte 7/8 gleich (zug anders formuliert, beide 84 km/h richtig), Karten 0/2 46 997 gegen 46 925 MiB, KV-Pool 876 615, Boot +4 s. **Umstellung erst nach der Langzeitprobe** (Ausreißer nur nach 36–47 h). Frisches 27B-Profil auf v7 läuft (`chain_nsys_q27_v7_2026-11-07.sh`, `~/.cache/nsys-runs/q27-v7-{prefill,decode}16k-1107`).
- **27B-Vorversuch größere Prefill-Stücke verworfen** (`chain_chunk8k_q27_2026-11-07.sh`, Log `ab_chunk8k_fp8rtx_2026-11-07a.log`): Anlass im v7-Profil `q27-v7-prefill16k-1107`: `fp8_qpn8_dequantize_sm70_kernel` 1,95 s von 10,8 s je Karte (Turing entpackt die FP8-Gewichte je Stück > 512 Zeilen neu für cuBLAS; 2048er-Stücke, 8 je 16k). T = v7 mit `--max-num-batched-tokens 8192` und `host_reduce.copy_engine_max_bytes` 80 MiB: Prefill 8 490 Token 6,87 gegen 5,55 s (+24 %), Startkurve 3,9k/7,8k/15,7k/31,7k 2,92/6,34/12,81/26,38 gegen 2,74/5,58/10,73/21,85 s (P v5d), erstes Token 184k/260k 196,36/310,43 gegen 175,83/286,53 s (v7 2048er), KV-Pool 853 687 statt 876 615, Karten +1,4 GiB. Der TP-Prefill ist fast kopiergebunden (Host-Reduce 7,8 s je Richtung gegen 9 s Rechnen je 16k), größere Stücke überlappen schlechter → 2048 bleibt.
- **27B-Probe eingeschränktes Entwurfsvokabular: Hebel** (`chain_dv98k_q27_2026-11-07.sh`, Log `ab_dv98k_fp8rtx_2026-11-07a.log`, je ein Arm, v7 + `draft_token_map` gegen P v5d): Runde 40,5–40,6 gegen 42,3–42,5 ms bei gleichen Runden (80/82/87) und gleicher Annahme (1,39/1,33/1,20), Decode kurz 57,45 gegen 54,68 tok/s (+5,1 %, alle Texte), GSM8K-Decode 78,03 gegen 74,46 tok/s (+4,8 %, 27 gegen 26 richtig, Annahme 3,306/3,296), Decode nach 8,5k +4,3 %, Prefill gleich, Texte 7/8 gleich (zug nur umgebrochen, 84 km/h), KV-Pool 851 394 statt 876 615 (Entwurfskopf ≈ 0,5 GB je Rang). v5d kennt den Schalter → **volle A/B auf v5d** (`chain_ab_dv98k_q27_2026-11-08.sh`, Einheit `ab-dv98k-q27`, Log `ab_dv98kv5d_fp8rtx_2026-11-08a.log`, T T P T P, Langkontext 2+3) startet automatisch nach dem Borg-Backup. Bei Bestehen: Produktionseintrag v5d + `draft_token_map` (eine cmd-Änderung).
- (Anlass:) Der FP16-LM-Kopf (124 160 × 5120 je Rang, cuBLAS gemvx 2,14 ms) läuft ≈ 4× je Runde (Verifikation + 3 MTP-Entwurfsschritte, ≈ 8 ms von ≈ 60 ms); `draft_token_map` mit 98 304 Ids (Flash-Next-Karte, gleicher Tokenizer) lässt die Entwurfsschritte 40 % der Zeilen lesen, verlustfrei (Ziel prüft voll). Der Hebel scheiterte am 20.10. nur am NVFP4-Kopf des damaligen 27B.
- **27B-Runde gestartet 22:33:** Stufe-1-A/B 27B-FP8-RTX v7 (prod-v7) gegen v5d (`chain_ab_v7_q27_2026-11-07.sh`, Log `ab_v7_fp8rtx_2026-11-07a.log`) bei ≈ 11 h Laufzeit (Neustart 07.11. 11:15); der v6-Prefill-Ausreißer kam nur nach 36–47 h → Langzeitprobe frühestens So 08.11. ≈ 23:00 bis zum Neustart Mo 05:30. Offen: ob unser TP-Host-Allreduce 1Cats #1367 (K16-Zwilling an die nächste Projektion) umgeht (27B-Profil auf v7).

**Nachtrag 07.11. 22:00 (CET): DeepSeek-V4, DeepSeek-Coding-K7 und GLM laufen seit 21:16 / 21:30 / 21:56 aus dem eingefrorenen Baum `1Cat-vLLM-v7` (Zweig `prod-v7` = `fork-main-v6` = 525327866 = prod-v6g + 1Cat main c98a8d664 + clang-format + Aufwärm-Fix). Tag `verified-2026-11-07-prod-v7`. Das 27B-FP8-RTX bleibt auf v5d.**
- **Kontrollläufe** `validate_v7_{dsv4,k7,glm}_2026-11-07.log` bestanden: Texte überall 8/8 tokengleich (DeepSeek und GLM zur A/B, K7 zum v6g-Kontrolllauf), Robustheit 5/5, GSM8K 29/30 (DeepSeek, K7 4,491, GLM 5,511), DeepSeek 486k 145,49 s, K7 302 833 Token 78,1 s, GLM 516k 197,51 s, GLM-Präfix-Cache 22,93 → 3,64 s. GLM-Bilder 7 Fälle von Hand: Medikationsplan wie seit v6c nach 4 000 Denk-Token abgeschnitten; Handschrift diesmal ebenfalls (Lesung inhaltlich richtig und gleich wie v6f, Grübeln über „Metodura“, kein Zerfall; Bildtexte über Boots nicht zeichengleich). **GPU-Spitzen** (MiB, Karten 0–4): DeepSeek 39 885 / 30 862 / 47 133 / 30 862 / 30 862 = v6g, K7 39 885 / 30 426 / 46 627 / 30 426 / 30 426 = v6g, GLM 48 351 / 30 886 / 46 445 / 30 542 / 30 906 (v6f-Kontrolle 46 345 auf Karte 2) — der Aufwärm-Fix holt die 1,0–1,3 GiB auf Karte 2 zurück. KV-Pools unverändert. Werte an AIfred-Intelligence (keine Neukalibrierung nötig).
- **Rücksprung** `rollback_prod_v7_2026-11-07.sh <dsv4|k7|glm>` (DeepSeek/K7 → v6g, GLM → v6f), Sicherungen `config.yaml.vor-prod-v7-<key>-2026-11-07`.
- **Nachgezogen 22:15:** Aufwärm-Fix als **#1420** an 1Cat (Zweig `pr-warmup-prompt-logprobs` d62f5ec5f, Live-Text = Entwurf, Test 16 grün, ohne Fix rot; Texte `upstream-contrib/22-1cat-prs-2026-11-07/warmup-prompt-logprobs/`). `fork-main-v6` = 75fdbf415 = prod-v7 + Bucket-Regel von #1417 (09be7b71a) + V1-Teil von #1418 (75fdbf415), Stufe 0 (keine Wirkung auf die Einträge: Listen explizit gesetzt, Entwürfe über V2), Tests grün; kommen mit dem nächsten Baum und Kontrolllauf in Betrieb.
- **Offen:** GLM-Runde (frisches Profil auf v7), dann 27B-Runde.

**Nachtrag 07.11. 21:05 (CET): A/B v7 bestanden, Aufwärm-Fix, Umstellung DeepSeek/K7/GLM auf `1Cat-vLLM-v7` läuft (`chain_prod_v7_2026-11-07.sh dsv4 k7 glm`, Einheit `prod-v7`).**
- **A/B v7 (8cbf9c145 gegen Produktion), Stufe 1:** DeepSeek T T P T P (`ab_v7_dsv4_2026-11-07a.log`): Prefill 2,28 s, Decode kurz 55,87–55,92 tok/s, GSM8K 29/4,103, Texte 8/8, 486k 145,8 gegen 146,0 s, Decode 486k 68,0 gegen 67,9 ms; Karte 2 +160 bis +220 MiB. GLM (`ab_v7_glm_2026-11-07a.log` + `…-fortsetzung.log`, unterbrochen 17:27–19:51 für AIfred-Intelligence): Prefill 3,86 s überall, Decode kurz 40,38/40,36 gegen 40,39/40,40 tok/s, GSM8K 29/5,511 überall, 516k 197,3 gegen 196,99 s, Texte 8/8, Bilder 3/3, KV-Pool 550 502; **Karte 2 (PP4) dauerhaft 47 433–47 445 statt 45 505–45 975 MiB.** AIfreds Suiten (nice 19, Kern 15) ohne sichtbare Wirkung.
- **Ursache und Fix 525327866** (`fix(warmup)`, auf `fork-main-v6` = `prod-v7`, gepusht): 1Cats #1402 wärmt zusätzlich ein volles 1024er-Prefill-Stück auf, mit `SamplingParams.for_sampler_warmup()` und damit `prompt_logprobs=1`; die letzte Stufe baut FP32-Logits für alle 1024 Prompt-Token (605 MiB bei 154 880 Vokabeln, dazu Log-Softmax), der Allokator behält sie. Gegenprobe auf v6f-Produktion (`glm_full_last_chunk_probe_2026-11-07.py`, Log `…_2026-11-07.log`): Prompts mit vollem letztem Stück (13 312, 14 336 Token) bleiben bei 46 113 MiB, echter Betrieb braucht den Speicher also nicht. Fix: `for_sampler_warmup(prompt_logprobs=None)` für die Kernel- und Vollstück-Profile, der kurze Standardzyklus übt Prompt-Logprobs weiter; Test `test_gpu_warmup_blocks.py` 16 grün, ohne Fix rot. Peuqui 21:00: Fix rein, dann umstellen. Baum `1Cat-vLLM-v7` = prod-v7 = 525327866 (nur Python gegenüber 8cbf9c145), `1Cat-vLLM-main-v6` = fork-main-v6 = 525327866 mit den v7-Bibliotheken. Als PR an 1Cat vorgesehen.

**Nachtrag 07.11. 18:25 (CET): Drei neue 1Cat-PRs offen, zwei offene PRs ergänzt.** #1416 Prefill-Stückgröße nach Promptlänge (b9ad2f2f6), #1417 feinere automatische Decode-Buckets (c1cd04d9d), #1418 Laufzeitressourcen abgeleiteter Entwurfs-Configs (9ac3ee449 + bdff2675d); #1347 + Decode-Kachel 6968a8b40 und #1282 + mHC-Ops b9fbe637c gepusht, je „Update 2026-11-07“-Absatz oben in der Beschreibung. Alle Live-Texte = Entwürfe, alle mergebar. Prüfungen (`pr_cpu_checks_2026-11-07/`, `pr_gpu_checks_2026-11-07/`): CPU-Tests und Gegenproben wie erwartet (Bucket-Test mit mains Regel 3 rot, V1-Test ohne Verlagerung rot; Scheduler 1 rot und Spec-Decode 11 rot auf Zweig und main identisch, der Scheduler-Fall mit zwei Karten 109/109 grün), pre-commit überall grün bis auf check-layering (`fused_moe.py`, `moe_runner.py`, wie main), mypy grün; GPU: Indexer RTX 97 / V100 94+3 (sm7x), mHC 9/9 und Staging V100 42, Dispatch 53 je Karte (main 51). **Offen für den Fork:** die Bucket-Regel von #1417 (gleiche Listen wie die expliziten Einträge, Stufe 0) und der V1-Teil von #1418 nach `fork-main-v6` übernehmen.

**Nachtrag 07.11. 17:00 (CET): PR-Vorbereitung für 1Cat (Ordner `upstream-contrib/22-1cat-prs-2026-11-07/`), nichts gepusht.**
- **Neue PR-Zweige** (Bäume `1Cat-vLLM-pr-<name>`, je auf main c98a8d664): `pr-finer-decode-context-buckets` c1cd04d9d (automatische Bucket-Regel in `graph_contract.py`: ab 8 × short Schritte von 8 × short, Schritt verdoppelt sich, wenn sich der Bucket vervierfacht; ergibt für 307 200 und 500 000 exakt unsere Produktionslisten; Test pinnt 4096/8192/131072/307200/500000), `pr-prefill-chunk-by-prompt-length` b9ad2f2f6 (= a8244aad8, Code gleich), `pr-drafter-runtime-resources` 9ac3ee449 + bdff2675d (e7e4c7f82 mit Konfliktlösung in `dflash/utils.py`, plus neue V1-Korrektur: die V1-Proposer leiten die Entwurfs-Config erneut per `replace()` ab, Weitergabe sitzt jetzt in `_get_model`; **die V1-Korrektur fehlt noch im Fork**, dort laufen alle Entwürfe über V2). Texte je `<name>/{title.txt,body.md,commit-msg.txt}`, Platzhalter `[FILL CPU]`/`[FILL PRECOMMIT]`.
- **Ergänzungen offener PRs:** #1347 + Decode-Kachel (Zweig `pr-dsv4-longctx-decode` 6968a8b40; Nachricht korrigiert: Volta-Abweichung zur alten Kachel bis 4,1e-2 relativ bei 57 344 Schlüsseln, nicht 3,6e-3 wie im Fork-Commit 31d5473d0, Top-512 an allen 15 Schlüsselzahlen gleich), #1282 + mHC-Ops (Zweig `pr-triton-sm7x` b9fbe637c). Entwürfe `pr1347-decode-tile/comment.md`, `pr1282-mhc-ops/comment.md`, werden als „Update 2026-11-07“-Absatz oben in die PR-Beschreibung gesetzt (Form von #1282). Die GLM-mHC-A/B misst den ganzen Tensorkern-Weg (P ohne Schalter), so steht es im Text.
- **Zwei Hintergrund-Agenten der Vorsitzung liefen nach `/clear` weiter** und legten 16:30:38–40 die drei PR-Bäume an (während des gezählten DeepSeek-Arms P#3, kurz vor dem T#4-Boot), dazu CPU-Tests und mypy; 16:48 von mir gestoppt, ihr Stand übernommen. Gedächtnis `reference_subagents_survive_clear_2026-11-07`.
- **A/B v7 unterbrochen 17:27:45** auf Bitte von AIfred-Intelligence (Vorrang, Peuqui: Arm darf abbrechen, nachts weitermachen), mitten im Boot von GLM-P#3; Config per Trap gleich Sicherung, alle Karten 0 MiB. DeepSeek komplett (T T P T P, gleich: Prefill 2,28 s, Decode kurz 55,9 tok/s, GSM8K 29/4,103, Texte 8/8, 486k 145,8 gegen 146,0 s; Karte 2 +160 bis +220 MiB). GLM T#1/T#2 fertig (Prefill 3,86 s, Decode kurz 40,4 tok/s, GSM8K 29/5,511, 516k 197,3 s / 91,0 ms, Bilder 3/3). Fortsetzung `chain_ab_v7_glm_resume_2026-11-07.sh` (P T P ab Arm 3, Log `ab_v7_glm_2026-11-07a-fortsetzung.log`) nach AIfred-Intelligences „fertig“.
- **Nach der Kette:** `pr_cpu_checks_2026-11-07.sh` (CPU-Tests, Gegenproben, pre-commit, mypy), `pr_gpu_checks_2026-11-07.sh` (Karten 0/1, sm7x- und Standard-Triton; nach Ankündigung bei AIfred-Intelligence), Texte füllen, pushen, PRs öffnen bzw. Beschreibungen ergänzen. v7-Umstellung vorbereitet: `make_prod_v7_2026-11-07.sh` (Baum `1Cat-vLLM-v7`, Zweig `prod-v7` = 8cbf9c145, Bibliotheken aus `1Cat-vLLM-merge-v7`), `chain_prod_v7_2026-11-07.sh dsv4 k7 glm`, Rücksprung `rollback_prod_v7_2026-11-07.sh <key>`.

**Nachtrag 07.11. 15:55 (CET): 1Cat main c98a8d664 gemergt, gebaut, GPU-Tests; Stufe-1-A/B läuft.** Merge im Baum `1Cat-vLLM-merge-v7`, Zweig `merge-1cat-c98a8d664` (cb63a9f83 + clang-format unserer fp8_qpn8-Zeilen 8cbf9c145, gepusht; `fork-main-v6` bleibt bis zur Abnahme 31d5473d0); Konflikte nach dem Vergleich der doppelten Fixes gelöst, 23 CPU-Testdateien grün. Bau `build_merge_v7_2026-11-07.sh` (6:26 min, ccache 95 %, `_C` 7376f6a0e160). Architektur-Sperren-Suche über die 71 geänderten Dateien: keine neue Sperre (nur Formprüfungen in zwei Qwen3.8-MoE-Kernen). GPU-Tests (30 Dateien je Karte, `gputests_merge_v7_{v100,rtx}_2026-11-07/`): unsere Kerne grün (DSv4-Indexer 95+3/98, kpool 34, skinny MoE 103+89/131+61, Top-k 225); sechs 1Cat-Testdateien rot (dflash2_sampler_graph, sm70_fp8_projection_output, sm70_mtp_moe_fp16, sm70_gdn_ba_verify, dflash2_request_fallback, topk_topp_tied_cutoffs), auf 1Cats eigenem main-Bau mit exakt denselben Zahlen (`gputests_maincheck_*`) → 1Cat-Altfehler auf dieser Hardware, später als Test-PR an 1Cat. A/B-Kette `chain_ab_v7_2026-11-07.sh` (DeepSeek T T P T P, dann GLM T T P T P) seit 15:52.
- **Aufgeräumt 15:20 (Peuqui):** 255 unbenutzte Compile-Caches, 30 mypy-Caches, 9 alte `build/`, HF-Test-Cache; frei 65 → 144 GiB (`cleanup_caches_2026-11-07.sh`). Alte Arbeitsbäume (≈ 13 GiB) entfernt Peuqui bei Bedarf.

**Nachtrag 07.11. 14:50 (CET): DeepSeek-V4 und DeepSeek-Coding-K7 laufen seit 14:17 / 14:34 aus dem eingefrorenen Baum `1Cat-vLLM-v6g` (Zweig `prod-v6g` = `fork-main-v6` = 31d5473d0 = v6f + qwen3_coder-Nachbau af0072096 + Decode-Kachel des DSv4-Indexers), feinere Buckets bleiben. Tag `verified-2026-11-07-prod-v6g`. GLM bleibt auf v6f, das 27B-FP8-RTX auf v5d.**
- **Decode-Kachel** (`_decode_score_tile`, nur Python): der fused Decode-Scorer nutzte die Prefill-Kachel (1024/2048 Schlüssel je Programm, Volta vier Token je Programm bei sechs Zeilen). Sweep `dsv4_indexer_decode_tile_sweep_2026-11-07.py` (288 Kacheln) und Prüfung `…_tile_check_…` über die C4-Schlüsselzahlen der Buckets (Logs `tile_sweep_*`, `tile_check_*`): RTX gleiche Kachel mit 256/512 Schlüsseln je Programm (bitgleich), V100 zwei Token je Programm. Benchmark fused alt → neu (ms je Aufruf): V100 16k 0,095 → 0,044, 132k 0,387 → 0,297; RTX 0,114 → 0,039, 0,307 → 0,264. Tests V100 95 + 3 übersprungen, RTX 98 grün (Decode-Test jetzt auch bei 20 480 Schlüsseln).
- **A/B** `ab_tile_dsv4_2026-11-07a.log` + `…-fortsetzung.log` (Absturz 11:11 in T#2, siehe unten; ms je Decode-Schritt T2/T4 gegen P3/P5, weniger ist besser): nach 8 921 Token 17,2/17,1 gegen 18,5/18,7 ms/Token (−7,5 %), 32 668 Token 56,0/55,9 gegen 57,6/57,5 (−2,8 %), 91 790 57,6/57,4 gegen 59,0/58,7, 178 480 60,8/60,7 gegen 62,7/62,1 (−2,6 %), 248 418 −1,4 %, 287 039 gleich, 323 199 −1,4 %, 456 810 −1,3 %, 486 316 67,5/67,1 gegen 68,9/69,5 (−2,7 %); Decode kurz, Prefill, TTFT, GSM8K 29, Speicher und Texte (8/8 tokengleich) gleich. Kontrollen `validate_v6g_{dsv4,k7}_2026-11-07.log` bestanden (5/5, GSM8K 29, Texte gleich); K7-Kartenspitze 0 = 42 441 MiB kommt von der TTS-Suite (`qwen3local` 5 270 MiB, 14:48:05 geladen). Rücksprung `rollback_prod_v6g_2026-11-07.sh <dsv4|k7>`.
- **Absturz 11:11** (Systemplatte: UAS-Resets 10:45–11:06, Journal endet 11:11:30, `hung_task_panic`, Neustart 11:16, pstore `1794046499`): die Kachel-A/B stand in T#2; ihre llama-swap-Config-Änderung blieb stehen und wurde von Hand aus `config.yaml.vor-ab-tile-dsv4-2026-11-07a-102934` zurückgestellt (Stand vorher in `config.yaml.nach-absturz-2026-11-07-1111`), Fortsetzung ab Arm 2. Systemplatte vor Boots 37–40 °C (SMART), Temperatur-Tor wartete vor dem v6g-Kontrolllauf 165 s.
- **WD (`sdb`, VIA VL817 2109:0715) läuft absichtlich ohne UAS:** Kernel-Quirk `US_FL_IGNORE_UAS` (Boot-Log „UAS is ignored for this device“). Für die Gopod-Brücke der Systemplatte gäbe es dasselbe per `usb-storage.quirks=2d01:3666:u` (sudo, Peuqui).

**Nachtrag 07.11. 07:00 (CET): Alle sieben Backport-Gruppen der Durchsicht vom 06.11. bei 1Cat; frische DeepSeek-Profile auf v6f; A/B feinere Decode-Buckets läuft.**
- **1Cat-PRs** (Texte `upstream-contrib/21-1cat-backport-prs-2026-11-07/<name>/`, Commit-Nachrichten neutral): #1408 spec-core, #1410 glm-kpool (V100 34/17/5 grün; neue Fälle mit main-Kern 5 rot; Überschneidung mit ruhendem #1260 offen genannt), #1411 persistent-topk (eigener Bau `build_pr_topk_2026-11-07_run.sh`, `_C_stable_libtorch` bytegleich v6f; V100+RTX 103/153 grün, main-Kern 37 rot, davon 36 masked_row_tail wie upstream), #1413 DSv4-Renderer/DSML-Parser, #1414 Frontend (Integer-Argumente, cached_tokens 0, leerer qwen3_coder-Block), #1415 Bilder (EXIF-Hasher, GLM-Bildbudget, ViT-Rope-Tabelle). GPU-Teil der letzten drei per E2E gegen Produktion v6f (`e2e_frontend_backports_2026-11-07.py`, Log `e2e_backports_2026-11-07.log`): Tool-Aufruf mit System-Prompt, System-Nachricht am Ende, `cached_tokens: 0`, 4K-Bild 8 002 Token erkannt, P-PNG mit kaputtem eXIf beantwortet, Streifen 20×200 000 beantwortet und Engine lebt. Kein PR gemergt oder kommentiert (Stand 06:00). EXIF (#44974) hat 1Cat selbst in #1310.
- **DeepSeek-Profile v6f** (`~/.cache/nsys-runs/dsv4-v6f-{prefill16k,longdecode,deep240000,deep300000,deep465000}-1107`, Profilmodus `deep` = ~16k neue Token hinter gecachtem Kontext, `.run_profile_nsys_v6f_2026-11-07.sh`): Prefill 16k: S0 (RTX, 10 Schichten) Engpass 3,0 s gegen V100 je 2,6 s (Aufteilung aus Kontextgründen, bleibt). Prefill je Token wächst linear mit der Tiefe: 239 µs (Tiefe 0), 400 (230k), 488 (299k), 563 (456k); Hauptanteil Index-Scorer (55–66 % Tensorkern-Spitze, schon getunt) und Sparse-Attention über die vollen 512+Fenster. Decode kurz 53,9 ms/Runde (Rechnen 51,2): LM-Kopf ~90 % Bandbreite; MoE-Decode RTX/V100 je Aufruf 278/183 µs (1,52×, Bandbreite allein 1,34×) = möglicher Turing-Hebel (nativ). **Decode lang folgt dem Graph-Bucket, nicht dem Prompt:** 279 770 / 313 896 / 473 289 Token (Bucket 500 000) 71,0 / 70,7 / 70,9 ms, 246 701 (Bucket 262 144) 64,3 ms (unter nsys).
- **A/B feinere Buckets** (Stufe 2, `chain_ab_fbuckets_dsv4_2026-11-07.sh`, T = Produktion + `dsv4_context_buckets` 2048,4096,16384,32768,49152,65536,98304,131072,163840,196608,229376,262144,327680,393216,458752,500000, Log `ab_fbuckets_dsv4_2026-11-07a.log` + `…-fortsetzung.log`; zwischen T#2 und P#3 06:29–06:46 Fenster für AIfred-Intelligences Reflex-Umstellung). T#1/T#2 gegen v6f-Produktion der Nacht (ms je Decode-Schritt): 178k 62,1 gegen 62,4/62,5, 287k 65,6/65,7 gegen 67,8/68,1 (−3,4 %), 486k gleich; unter nsys sah der Bucket-Effekt doppelt so groß aus. Langkontext-Probe kann zusätzliche Längen (`LONGCTX_EXTRA`).
- **Ergebnis A/B feinere Buckets und PRODUKTION seit 08:00** (DeepSeek-Haupteintrag, Baum bleibt v6f, `chain_prod_fbuckets_dsv4_2026-11-07.sh` + `…_install_…`): ms je Decode-Schritt T2/T4 gegen P3/P5 (weniger ist besser): 91 790 Token 58,8/58,6 gegen 58,9/58,6, 178 480 62,1/62,4 gegen 63,1/62,1, 248 418 62,3/62,4 gegen 62,6/62,0, 287 039 65,7/65,3 gegen 68,3/68,2 (−4,0 %), 323 199 65,4/65,5 gegen 68,6/68,9 (−4,8 %), 456 810 67,8/67,9 gegen 69,1 (−1,7 %), 486 316 68,9/69,1 gegen 69,5; Prefill 2,28 s, Decode kurz 55,8–55,9 tok/s, GSM8K 29, TTFT und Texte (8/8 tokengleich) gleich; Boot +3–5 s, GPU +44–84 MiB je Karte. P#3: drei UAS-Resets 07:03/07:06/07:07 (letzter mit Lesefehlern), die beiden längsten P#3-Prompts nicht gewertet. Kontrolle `validate_v6f_fb_dsv4_2026-11-07.log` bestanden (5/5, GSM8K 29, Texte gleich, 287k 65,0 ms). Tag `verified-2026-11-07-prod-v6f-dsv4-buckets`, Rücksprung `rollback_prod_v6f_fb_dsv4_2026-11-07.sh`. `install_prod_entry_2026-11-03.sh` erlaubt jetzt auch Umstellungen ohne Baumwechsel (nur Caches + eine cmd-Änderung). **K7 ebenso seit 10:12** (A/B `ab_fbuckets_k7_2026-11-07a.log` + `…-fortsetzung{,2}.log`, zweimal für AIfred-Intelligence angehalten; Liste 2048…262144,307200): ms je Decode-Schritt T2/T4 gegen P3/P5: 91 790 Token 64,0/63,9 gegen 64,1/63,8, 178 480 68,1/68,3 gegen 69,9/69,5 (−2,2 %), 248 418 67,8/68,1 gegen 69,6/69,4 (−2,2 %), 251 371 68,4/67,9 gegen 70,4/70,0 (−2,9 %), 287 039 und 302 833 gleich; Prefill, Decode kurz, GSM8K 29, Texte 8/8 gleich, GPU +32 MiB je Karte; unter 3 % übernommen als belegte billige Verbesserung (Peuqui 07.11.). Kontrolle `validate_v6f_fb_k7_2026-11-07.log` bestanden (5/5, GSM8K 29, Texte gleich, 178k 67,5 ms). Tag `verified-2026-11-07-prod-v6f-k7-buckets`, Rücksprung `rollback_prod_v6f_fb_k7_2026-11-07.sh`.
- **Nächster Kandidat:** Kachel-Sweep des Decode-Index-Scorers (`dsv4_indexer_decode_tile_sweep_2026-11-07.py`; Decode nutzt die Prefill-Kachel, rechnerisch ~30 % Spitze bei 132k Schlüsseln, auf V100 bleibt ein Viertel der MMA-Zeilen leer).
- **Reihenfolge danach:** 1Cat main nachziehen (doppelte Fixes vorher vergleichen, bessere behalten), dann GLM und 27B (Abschnitt Abschlussplan).

**Nachtrag 07.11. 02:50 (CET): DeepSeek-V4, DeepSeek-Coding-K7 und GLM laufen seit 01:54 / 02:09 / 02:23 aus dem eingefrorenen Baum `1Cat-vLLM-v6f` (Zweig `prod-v6f` = 0b342e7b5 = prod-v6e + 31 Upstream-Backports). Tag `verified-2026-11-07-prod-v6f`. Das 27B-FP8-RTX bleibt auf v5d.**
- **Verkürzte A/B** (Stufe 1, `chain_ab_v6f_2026-11-07.sh`): GLM T T P T P (`ab_v6f_glm_2026-11-07a.log`): Prefill 8 687 Token 3,86/3,86 gegen 3,86/3,86 s (2 249/2 250 gegen 2 253 tok/s), Decode kurz 40,38/40,41 gegen 40,47/40,45 tok/s (24,7 ms/Token), GSM8K 29 / Annahme 5,511 überall, erstes Token 516k 197,21 gegen 197,46 s, Decode 516k 91,7 gegen 92,9 ms/Schritt (Schritte 133 gegen 83 je 400 Token: Annahme des jeweiligen Textes, im historischen Band 83–133), Texte 8/8 gleich, KV-Pool 550 502 beidseits; Temperatur 0,7 in T 80,5/77,7/80,9 ms je Runde bei 1,99/1,67/2,07 angenommenen Token. Bilder (`bundle_probe_2026-11-07.py`): T erkennt 4K-Bildschirmfoto (8 002 Prompt-Token), 3840×2880-Foto (7 960) und EXIF-gedrehtes JPEG; P scheitert am 4K-Bild mit „7973 embedding tokens, which exceeds the pre-allocated encoder cache size 7921“. DeepSeek T P T P (`ab_v6f_dsv4_2026-11-07a.log`): Prefill 2,28 s, Decode kurz 55,88 gegen 55,87 tok/s (17,9 ms/Token), GSM8K 29 / 4,103, erstes Token 486k 145,88 gegen 145,90 s, 69,0 ms/Schritt beidseits, Temperatur 0,7 in T und P gleiche Runden und ms, Texte 8/8 gleich, KV-Pool 509 292, GPU-Spitzen gleich.
- **Kontrollläufe** `validate_v6f_{dsv4,k7,glm}_2026-11-07.log` (`chain_v6f_2026-11-07.sh`): Texte überall 8/8 gleich, Robustheit 5/5, GLM 7 Bildfälle, GPU-Spitzen unverändert. Handprobe 20×200 000-Bildstreifen an den GLM (`glm_strip_probe_2026-11-07.py`, #59126): richtig beschrieben, Engine läuft weiter (früher Absturz).
- **Rücksprung** `rollback_prod_v6f_2026-11-07.sh <dsv4|k7|glm>` (→ v6e).
- **Werkzeug:** `ab_variant_2026-11-04.sh` kann mit `AB_LONGCTX_ARMS="<n> …"` den Langkontext auf einzelne Arme beschränken (verkürzte A/B).

**Nachtrag 07.11. 00:20 (CET): Upstream-Backport-Bündel fertig eingebaut und getestet, verkürzte A/B GLM + DeepSeek läuft (Einheit `ab-v6f`, Kette `chain_ab_v6f_2026-11-07.sh`, Logs `ab_v6f_{glm,dsv4}_2026-11-07a.log`).**
- **Bündel:** 31 Backports auf `fork-main-v6` (0b342e7b5, gepusht), eingefrorener Baum `1Cat-vLLM-v6f` (Zweig `prod-v6f`, gepusht), `_C_stable_libtorch` neu gebaut (98329225cc07, `build_v6f_2026-11-06.sh`), `_C` unverändert. Liste und Gründe `upstream-contrib/20-upstream-backport-scan-2026-11-06/` (PLAN.md, review_A1/A2/B/C/D). Stufe 1: #57477, #58454 (GLM-kpool), #63475 + Sync aus #62936, #62467, #49139 (persistent_topk), #66048 (Resampling-Race), #45224 (shm-Leser), #44490 (new_block_ids-Leck), #54436 (PP-Broadcast), #51694 (MM-Block-Hash). Stufe 0: #51856, #51262 (DSv4-Renderer), #46303, #40986, #43984, #55743, #61297, #44383, #42752 (Frontend), #54838, #55954, #56141, #56271 (DSv4-DSML-Parser, Toleranz fehlerhafter Modellausgabe: Peuquis Entscheidung), #46091 (Qwen3-Coder), #44974, #56576 (EXIF, `contextlib.suppress`: Peuquis Entscheidung), #59565 (GLM-Encoder-Budget 7921 → 8000: 4K-Bildschirmfotos und 3840×2880-Fotos wurden mit 400 abgelehnt), #59126 (GLM-Bildturm-Rope-Tabelle aus dem Pixelbudget, 60 000 Zeilen), #52142, #47911 (Compile-Cache). Bewusst nicht: #46243, #60767 unverändert, #50183.
- **Tests:** CPU auf dem vereinten Stand grün (235 Core/Kern + 244 Parser/Renderer/Bild); GPU je V100 (Karte 1) und RTX (Karte 0) alle 11 Dateien grün (`gpu_tests_bundle_2026-11-07_{v100,rtx}.log`: Top-k neu 103, alle persistent_topk 153, kpool 34, kpool-Slot 17, Rejection-Sampler 81, GLM-Bild 6+3, Worker-Verträge 28/34/11, PP-Runner 8).
- **Methodenlücke gefunden und geschlossen:** 211 Upstream-PRs fielen durchs erste Raster, weil upstream die Dateien verschoben hat (z. B. `vllm/renderers/`, `csrc/libtorch_stable/`); Nachlese über Dateinamen (Bericht D) brachte 8 + #49139.
- **Danach:** bei bestandener A/B `chain_v6f_2026-11-07.sh dsv4 k7 glm` (Kontrollläufe), Rücksprung `rollback_prod_v6f_2026-11-07.sh <key>` (→ v6e). Danach Backport-PRs an 1Cat (gebündelt je Bereich, auf 1Cat main).

**Nachtrag 06.11. 22:58 (CET): DeepSeek-V4, DeepSeek-Coding-K7 und GLM laufen seit 22:04 / 22:18 / 22:33 aus dem eingefrorenen Baum `1Cat-vLLM-v6e` (Zweig `prod-v6e` = 5f1c557fb = prod-v6c + Port vllm#60472). Tag `verified-2026-11-06-prod-v6e`. Das 27B-FP8-RTX bleibt auf v5d.**
- **A/B DeepSeek** `ab_v6e_dsv4_2026-11-06a.log` (T = v6e gegen P = v6b, T T P T P): Prefill 8 921 Token 2,28/2,29 gegen 2,28/2,29 s, Decode kurz 55,91/55,89 gegen 55,85/55,84 tok/s (17,9 ms/Token), GSM8K 29 / Annahme 4,103 überall, erstes Token 486k 145,84/145,94 gegen 145,79/145,97 s, Decode 486k 69,4/69,2 gegen 69,0/69,1 ms/Schritt, Texte 8/8 zeichengleich, GPU-Spitzen gleich (39 885/30 778/47 089/30 818/30 818 MiB). Damit ist auch e7e4c7f82 (DSpark-Kopf teilt die Laufzeitressourcen) für DeepSeek abgenommen.
- **Kontrollläufe** `validate_v6e_{dsv4,k7,glm}_2026-11-06.log` (Kette `chain_v6e_2026-11-06.sh`): DeepSeek und K7 Texte 8/8 gleich, K7 Decode kurz 52,56 gegen 52,57 tok/s (v6b), erstes Token 303k 78,01 gegen 78,09 s; GLM Texte 8/8 gleich mit dem v6c-Kontrolllauf, Decode kurz 40,43 tok/s, erstes Token 516k 197,75 s, Präfix-Cache trifft, 7 Bildfälle inhaltlich richtig (Bildtexte sind wie schon zwischen v6a/v6b/v6c über Boots nicht zeichengleich, Temperatur 0), GPU-Spitzen unverändert (48 351/30 886/46 347/30 542/30 906 MiB).
- **Rücksprung** `rollback_prod_v6e_2026-11-06.sh <dsv4|k7|glm>` (DeepSeek/K7 → v6b, GLM → v6c). Baum `1Cat-vLLM-v6d` (6fad70ad4) ist überholt.

**Abschlussplan Optimierung (Peuqui 06.11.2026 22:20).** Prüfstufen und Schwellen in der Projekt-CLAUDE.md (Abschnitt Messen und Abnahme).
- **Eine letzte Runde je Modell:** frisches Profil, nur Hebel ab 3 % (modellspezifisch) bzw. ab 1,5 % (generisch, nützt mehreren Modellen und dem nächsten Modell), gemessen an Decode, erstem Token und Prefill, ausdrücklich auch bei langen Prompts (RAG). Generisch vor modellspezifisch. Kleinere Hebel werden notiert, nicht gemacht.
- **Upstream-Bündel** (Backports aus der Durchsicht vom 06.11., `~/.cache/upstream-backport-scan-2026-11-06/review_*.md`) in dieselbe Runde: Stufe 0 ohne A/B, Stufe 1 mit einer verkürzten A/B je Modell; jeder Backport auch als PR an 1Cat.
- **Vorgemerkt, aber erst ganz am Ende (Peuqui 06.11. 22:50: „interessantes Projekt, gefällt mir“; 08.11.: „Destillation kommt erst gaaaanz am Ende“):** DFlash2-Entwurf des GLM per Destillation auf deutsche, AIfred-typische Texte nachtrainieren. Gemessen 06.11. im GLM-Kontrolllauf: mittlere Annahmelänge je Runde 2,17 bis 5,77 von 8 je nach Textart, Prosa je Entwurfsposition 0,59/0,37/0,14/0,06/0,00, Code/Mathe 0,93/0,86/0,73/0,66/0,59. Generisch als Verfahren für künftige Modelle. Daneben prüfen: Rundenzeit gegen k (`decode_round_probe_2026-11-06.py`), ob ein kleineres oder adaptives k bei Prosa schneller ist.
- **Reihenfolge und 1Cat-Nachzug (Peuqui 07.11. ~06:00):** DeepSeek-Runde auf der alten Basis fertig, dann 1Cat main nachziehen (c98a8d664, 43 Commits seit b2b6b3bb9, darunter #1393/#1398 DFlash2-Tempo für GLM, #1367/#1368 für das 27B, #1394 Prefill-Kompilate), eine Stufe-1-A/B je Modell, dann GLM und das 27B auf der neuen Basis (27B direkt von v5d). Für die sechs Fixes, die 1Cat main in eigener Fassung hat (vllm#44974 über #1310/#1366, #46303/#40986/#43984/#55743/#42752 über #1317/#1309/#1308/#1314): vorher beide Fassungen vergleichen (Code, Tests gegeneinander) und die bessere behalten; ist unsere besser, bleibt sie im Fork und geht als Verbesserung an 1Cat.
- **Vergleich der sechs doppelten Fixes (07.11. 09:15, CPU-Tests gegeneinander):** Tool-Zahlen (#43984/#55743) und tool_choice none (#42752): 1Cats Fassung nehmen; Stream-Fixes (#46303/#40986 ↔ #1317): 1Cats Code plus unsere saubere Fehlerprüfung, `completion/serving.py` nach dem Merge von Hand bereinigen (Prüfung doppelt); Bilder (#44974 ↔ #1310/#1366): 1Cat besser, unsere Fassung lässt RGB-PNGs mit tRNS unbehandelt (frühe Upstream-Fassung, Upstream inzwischen korrigiert), betrifft Produktion v6f bis zum Nachzug. Details und Testbelege im Gedächtnis `feedback_compare_duplicate_fixes_before_adopting_2026-11-07`.
- **Danach Einfrieren:** nur noch Fehlerbehebungen, Nachzüge von 1Cat main, Wünsche aus der Nutzung; neue Optimierungen nur auf Bedarf aus der Nutzung.
- **3 % in absoluten Zahlen** (Produktion 06.11.): DeepSeek Decode kurz 55,9 tok/s → +1,7 tok/s, erstes Token 486k 145,8 s → −4,4 s; GLM Decode kurz 40,5 tok/s → +1,2 tok/s, erstes Token 516k 197,2 s → −5,9 s; 27B-FP8 Decode kurz 54,8 tok/s → +1,6 tok/s, erstes Token 260k 286,1 s → −8,6 s (größter Langprompt-Hebel).

**Nachtrag 06.11. 20:50, korrigiert 21:00 (CET): Hängender Fehlboot behoben durch den Port von vllm-project/vllm#60472 (5f1c557fb auf `fork-main-v6`, gepusht); mein eigener Fix 6fad70ad4 ist per Revert 967d81313 zurückgenommen. Neuer eingefrorener Baum `1Cat-vLLM-v6e` (prod-v6e = 5f1c557fb = v6c + Port), A/B DeepSeek v6e gegen v6b läuft seit 20:54. Produktion bis dahin unverändert (v6c/v6b/v5d).**
- **Ursache** (py-spy, `~/.cache/bench-scripts/fault_inject_load_2026-11-06/out_a1_ohne_fix/stacks.txt`): `WorkerProc.wait_for_ready` verband für jeden schon bereiten Worker eine Antwort-`MessageQueue` (eigener ZMQ-Kontext + SUB-Socket). Scheitert danach ein anderer Worker, hängen diese Queues am Traceback (Referenzzyklus). Beim Beenden ruft atexit `ray.shutdown()` auf, dessen Nachimport löst eine Garbage Collection aus; die finalisiert einen der Kontexte, `Context.__del__` → `destroy()` sieht keine Sockets mehr (Weak-Refs schon gelöscht) und blockiert in `term()` für immer. Upstream vLLM hat denselben `wait_for_ready`, aber seit 08.10. den Finalizer in `MessageQueue` (unten). Im Profil-Lauf scheiternde Boots betrifft das nicht, dort hält der Executor seine Queues und räumt sie auf.
- **Fix:** Upstream hat denselben Mechanismus am 08.10. behoben (#60472, 9bbc58156): jede `MessageQueue` hält Kontext und Sockets in einem `weakref.finalize`, der die Sockets mit `linger=0` schließt und den Kontext beendet (atexit aus). Das deckt auch scheiternde `collective_rpc` ab; 1Cat main hat ihn nicht. Mein Fix (Queues erst verbinden, wenn alle Worker bereit sind) war damit doppelt und wich in `wait_for_ready` von upstream ab (dort ändert auch #47422), deshalb Revert. Upstream-Test `test_reader_in_reference_cycle_is_collected_without_blocking` in `tests/distributed/test_shm_broadcast.py`; Testkörper eigenständig: v6c blockiert, Port grün; ganze Datei 7 passed, nachdem `multiprocess` 0.70.19 (passend zu `dill` 0.4.1, `--no-deps`) ins vLLM-venv kam (Peuqui 21:05, wird nur von Tests geladen). ruff, mypy-3.10 grün; `check-layering` rot wie auf 1Cat main (`moe_runner.py` 37 → 39 aus 1Cats #1254, Fix im offenen #903). Baum `1Cat-vLLM-v6d` (prod-v6d = 6fad70ad4) ist überholt, seine A/B nach dem ersten, nicht zählenden Arm angehalten (20:46, Config = Backup); T#1 bootete normal, der DSpark-Kopf mit geteilten Laufzeitressourcen (e7e4c7f82) also fehlerfrei. Kein PR bei vLLM (Duplikat von #60472). An 1Cat: **#1406** (22.06, Zweig `pr-backport-vllm-60472` = 22c17d909 auf main c98a8d664, Baum `1Cat-vLLM-pr-backport-60472`; Text `upstream-contrib/19-1cat-pr-2026-11-06/`, Live = Entwurf): Testdatei 10 passed, neuer Test ohne Fix rot; `check-layering` auf main rot (fused_moe.py 25 → 32, moe_runner.py 37 → 39, beide nicht berührt). 1Cat pinnt seine vLLM-Basis auf upstream main vom 29.05.2026 und nimmt Upstream-Fixes nur als Backport-PRs (Gedächtnis `project_1cat_pinned_vllm_base_backports`).
- **Nachstellung** ohne GLM: `~/.cache/bench-scripts/fault_inject_load_2026-11-06/run_repro.sh <Baum> <Name> [Rang]` (opt-125m mit Dummy-Gewichten, PP2 auf GPU 3/4, `hook/sitecustomize.py` wirft beim Laden auf einem Rang nach 20 s einen CUDA-OOM und erlaubt py-spy), `run_ok.sh` für den Gutlauf. Vorher: EngineCore und API-Server 60 s nach dem Fehler noch am Leben. Mit 6fad70ad4: API-Server endet 11 s nach dem Fehler; mit dem Port 5f1c557fb allein: 12 s nach dem Fehler, Exit-Code 1, keine Restprozesse; Gutlauf nach 35 s gesund, Antwort gleich.

**Nachtrag 06.11. 20:10 (CET): GLM läuft seit 19:41 aus `1Cat-vLLM-v6c` (prod-v6c = e7e4c7f82 = v6b + Korrektur der Entwurfs-Ressourcen) mit dem DFlash2-Entwurf in Block-FP8 (`/home/mp/models/GLM-5.3-Flash-DFlash2-Drafter-1.2B-FP8-Block128`). Tag `verified-2026-11-06-prod-v6c`.** DeepSeek und K7 bleiben auf v6b, das 27B auf v5d.
- **Wirkung** (A/B `ab_draft8b_glm_2026-11-06b.log`): je Decode-Runde −2,0 ms (−2,6 %) bei gleicher Annahme, Decode kurz +2,7 %, GSM8K-Decode +1,9 %, Decode bei 516k −3,1 %, Prefill gleich, Texte zeichengleich; S4 1,35 GiB weniger belegt (KV S4 3,37 → 4,34 GiB; Pool bleibt 550 502, S0 begrenzt).
- **Fork-Fehler gefunden und behoben** (e7e4c7f82): abgeleitete Entwurfs-Configs verloren per `replace()` die Laufzeitressourcen, quantisierte Entwürfe mit nativen SM70-Kernen scheiterten („requires an active runtime owner“). `share_runtime_resources()` an allen vier Stellen.
- **MemoryHigh** der llama-swap-Gruppe seit 17:47 auf 20 G (Peuqui); Kontrollboot ohne Gruppen-Swap und Drosselung.
- **Hebel 2 verworfen:** Aufteilung 13,7,7,7,11 scheitert beim Laden auf S4 (46,16 von 47,27 GiB belegt, 1,18 GiB fehlen, dazu ≈ 1,4 GiB KV für 524k). Damit sind alle fünf GLM-Hebel vom 05.11. erledigt oder geprüft.
- **Neuer Befund (behoben 20:50, Nachtrag darüber):** Scheitert ein Boot in der Worker-Initialisierung (hier CUDA-OOM beim Laden), bleibt die EngineCore schlafend am Leben, der API-Server mit ihr; llama-swap meldet „starting“ bis zum Health-Timeout (2 400 s). Im Profil-Lauf scheiternde Boots melden sich dagegen sofort.

**Nachtrag 06.11. 17:20 (CET): DeepSeek-V4 und Coding-K7 laufen seit 16:51 bzw. 17:05 ebenfalls aus `1Cat-vLLM-v6b` (a8244aad8) mit der Stückgrößen-Regel `--short-prompt-chunk-tokens 512 --short-prompt-threshold 6144` (Budget bleibt 1024). Tag `verified-2026-11-06-prod-v6b-dsv4-k7`.** Einzelheiten LEISTUNGSHISTORIE 06.11. (Abschnitt DeepSeek).
- **Kurve** `ab_adachunk_dsv4_2026-11-06a.log`: Gleichstand bei DeepSeek ≈ 6,3k Token (früher als GLM, die Stücke sind billiger).
- **A/B/A/B** `ab_adachunk_dsv4_2026-11-06b.log`: TTFT 1k/2k/4k −24/−15/−6 % (0,66/0,89/1,34 gegen 0,87/1,05/1,43 s), ab 8k alles gleich (bis 486k, Decode, GSM8K, Texte), Speicher und KV-Pool unverändert. Mittellange Prompts (2,2k und 4,7k) per `mid_prompt_text_probe_2026-11-06.py` von Hand gelesen: anders formuliert, gleichwertig.
- **Umstellung** `chain_v6b_dsv4_2026-11-06.sh dsv4 k7`, Rücksprung `rollback_prod_v6b_dsv4_2026-11-06.sh <dsv4|k7>` (→ v6). Kontrollläufe `validate_v6b_{dsv4,k7}_2026-11-06.log` bestanden. Damit laufen GLM, DeepSeek und K7 aus v6b; das 27B-FP8-RTX bleibt auf v5d.

**Nachtrag 06.11. 15:10 (CET): GLM läuft seit 14:43 aus dem eingefrorenen Baum `1Cat-vLLM-v6b` (Zweig `prod-v6b` = a8244aad8 = prod-v6a + Stückgröße nach Promptlänge), Eintrag `--max-num-batched-tokens 1024 --short-prompt-chunk-tokens 512 --short-prompt-threshold 12288`. Tag `verified-2026-11-06-prod-v6b`.** Einzelheiten LEISTUNGSHISTORIE 06.11. (Abschnitt Prefill-Stücke).
- **Befund:** Feste 1024er-Stücke sparen bei langen Prompts 14 % (MoE liest die Expertengewichte seltener je Token), kosten aber bei kurzen bis +41 % (1k), weil wenige große Stücke Füllen und Leeren der fünfstufigen Pipeline verlängern; Gleichstand ≈ 11,7k Token (`ttft_curve_probe_2026-11-06.py`).
- **Lösung** a8244aad8 (Zweig `prefill-short-prompt-chunks`, jetzt auch `fork-main-v6`): `SchedulerConfig.short_prompt_chunk_tokens` / `short_prompt_threshold` (`--short-prompt-chunk-tokens`, `--short-prompt-threshold`, Vorgabe aus). Maßgeblich ist der ungecachte Promptteil beim Verlassen der Warteschlange (`Request.prefill_chunk_cap`).
- **A/B/A/B** `ab_adachunk_glm_2026-11-06a.log`: TTFT 1k–8k gleich, 16k −2,4 %, 34k −6,7 %, 150k/250k/516k −14,1 % (516k 197,5–197,9 gegen 230,1–230,2 s), Decode gleich, Texte zeichengleich, GSM8K 29. Preis: KV-Pool 550 502 statt 582 542 Token (weiter über 524 288), GPU-Spitze Karte 1/2/4 +364/+708/+406 MiB — für die Kalibrierung der Hilfsmodelle mit AIfred relevant.
- **Umstellung** `switch_prod_v6b_glm_2026-11-06.sh`, Rücksprung `rollback_prod_v6b_glm_2026-11-06.sh` (→ v6a). Kontrolllauf `validate_v6b_glm_2026-11-06.log` bestanden. Der Installer erlaubt jetzt mit `INSTALL_CMD_OLD`/`INSTALL_CMD_NEW` genau eine Ersetzung im cmd (das v6a-Rücksprungskript nutzt dieselbe Form).
- **Systemplatte:** Heute vier Störungen des USB-Gehäuses (10:00, 13:49–13:57, 14:52, 15:03; UAS-Fehler, Abbrüche, Resets), je 30–90 s stand die Platte; betroffene Messwerte sind in der Historie ausgewiesen. Hardware ist Peuquis Thema.
- **GLM-Hebel danach:** Entwurf in 8 Bit (Decode, ≈ 1,6 ms je Runde, schafft auch Platz auf S4), Schichten von S0 nach S4 nur mit freiem Speicher, QPN8-FP8 auf der RTX zurückgestellt (je Schicht nicht langsamer als die V100).

**Nachtrag 06.11. 11:55 (CET): GLM läuft seit 11:29 aus dem eingefrorenen Baum `1Cat-vLLM-v6a` (Zweig `prod-v6a` = 0c5cbfe9b = prod-v6 + Testcommit e3ebb36fb + mHC-Schicht-Ops auf dem Tensorkern-Weg), Eintrag zusätzlich `--kernel-config '{"triton_sm7x_tensor_cores":true}'`. Tag `verified-2026-11-06-prod-v6a`.** DeepSeek, K7 und 27B unverändert (v6 bzw. v5d).
- **Hebel 4 der Liste unten** war kein Registerdeckel (26–59 Register, Stack 0), sondern der Aufbau des 1Cat-Kerns `_sm70_mhc_prenorm_staging_kernel` (liest die Eingabe je Ausgabespalte neu). GLMs CustomOps `MHCPreOp`/`MHCFusedPostPreOp` gaben `tensor_cores` nie weiter, deshalb nutzte nur DeepSeek seit 23.10. den Tensorkern-Kern `mhc_prenorm_tensor_cores` (gleiche Form, genauer gegen fp64). Fix 0c5cbfe9b (Zweig `glm-mhc-tensor-cores` auf `fork-main-v6`, gepusht); der Schalter stellt bei GLM zusätzlich auf den V100-Stufen den Prefill-Index-Scorer auf Triton.
- **A/B/A/B** `ab_mhctc_glm_2026-11-06a.log` (Tabelle LEISTUNGSHISTORIE 06.11.): Prefill 8 687 Token 3,87/3,85 gegen 4,18/4,21 s (−7,8 %), TTFT 150k/250k/516k −6,8/−6,6/−6,5 % (516k 228,7 gegen 244,7 s), GSM8K 29 überall (Decode +2,0 %, Annahme 5,533 gegen 5,423), Qualität 8/8 händisch, GPU-Spitze Karte 1/4 −124/−328 MiB, KV-Pool gleich. Decode kurz 39,44 gegen 41,82 tok/s liegt nur an der Annahme dieser drei Texte: Rundenmessung `ab_mhctc_glm_2026-11-06b.log` (`decode_round_probe_2026-11-06.py`) ms je Runde gleich (77,0 gegen 77,3). Zwei Störungen von außen: Reset der Systemplatte 10:00–10:01:37 (T2-516k ausgelassen), T4-Boot 150 s an `MemoryHigh` 16 GiB der llama-swap-Gruppe. **Peuqui hat 17:47 `MemoryHigh=20G` gesetzt; Kontrollboot `ab_memhigh_glm_2026-11-06m.log`: Gruppe Spitze 17,82 GiB im RAM, Gruppen-Swap 0,09 statt 1,0–1,35 GiB, 0 statt 29–31k Drosselereignisse, init engine 22,3 s, Rechner frei 7,2 GiB, Rechner-Swap +0,37 GiB** (vorher: Empfehlung korrigiert auf 20 G (Speicherspur v6b: GLM-Bedarf 16,5–17,4 GiB, davon 1,0–1,35 GiB im Gruppen-Swap, 29–31k Drosselereignisse je Boot bei 6,6–8,5 GiB freiem RAM; DeepSeek 15,8 GiB, ≈ 36k Ereignisse; die 22 G vom 05.11. galten vor der geteilten Einbettung)).
- **Umstellung** `switch_prod_v6a_glm_2026-11-06.sh` (Sicherung `config.yaml.vor-prod-v6a-glm-2026-11-06`, Caches `*-glm-prod-v6a-2026-11-06`), Rücksprung `rollback_prod_v6a_glm_2026-11-06.sh` (→ v6). `install_prod_entry_2026-11-03.sh` erlaubt mit `INSTALL_CMD_OLD="<Wörter>" INSTALL_CMD_NEW="<Wörter>"` genau eine Ersetzung im cmd (Hinzufügen, Entfernen oder Austauschen eines Schalters). Kontrolllauf `validate_v6a_glm_2026-11-06.log` bestanden (Texte = A/B-T1, GSM8K 29/30, Präfix-Cache, Robustheit 5/5, 7 Bildfälle von Hand, 516k 228,7 s).
- **Neue Werkzeuge:** `ab_variant_2026-11-04.sh` mit `AB_EXTRA_CLIENT=<Skript>` (Zusatzprobe je Arm), `stop_at_arm_2026-10-31.sh` findet das A/B-Skript jetzt über sein Log (jedes Skript, jeder Name).
- **GLM-Hebel danach:** (1) Prefill-Chunk bei langen Prompts, (3) `fp8_qpn8_mma_sm75` gegen Entpacken + cuBLAS, (5) Entwurf in 8 Bit, (2) Schichten von S0 wegverlagern nur mit freiem Speicher. Vor dem nächsten Hebel ein frisches nsys-Profil auf v6a (die Stufenbilanz hat sich verschoben).

**Nachtrag 05.11. 22:30 (CET): frisches nsys-Profil der GLM-Produktion (v6) als Ausgangspunkt der GLM-Optimierung (Peuqui 05.11. „allen Hebeln nachgehen“).**
- **Aufnahmen** `~/.cache/nsys-runs/glm-v6-prefill16k-1105/` (Prefill 16 256 Token, 8,04 s Wand unter nsys) und `glm-v6-decode16k-1105/` (Decode kurz, Decode bei 16k), Logs `profile_nsys_glm_v6_{prefill,decode}_2026-11-05.log`; Auswertung `v100-skinny/tools/nsys_stage_families.py … --layers 14,7,7,7,10 --cards RTX,V100,V100,V100,RTX`, `nsys_round_kernels.py --device N`.
- **Prefill** (Rechenzeit je Stufe ohne NCCL-Warten): S0 RTX 7,10 s, S1–S3 V100 4,38 / 4,46 / 4,16 s, S4 RTX 5,95 s → S0 ist der Engpass (die V100 warten je ~3,3 s). S0-Anteile: `skinny_nvfp4_moe_m16n8k8` 2 929 ms (41 %, 209 ms/Schicht; V100 `skinny_nvfp4_moe_qpn` 306 ms/Schicht), `fp8_qpn8_mma_sm75_kernel` 1 332 ms (19 %, 95 ms/Schicht), GEMM 688 ms, `_sm70_mhc_prenorm_staging_kernel` 573 ms (41 ms/Schicht, auf der V100 25 ms/Schicht), KV-Gather/Dequant 302 ms, Sparse-MLA 363 ms, KDA 315 ms. S4 zusätzlich `csf32_expand_kernel` 190 ms (Projektionen, die ihre CSF-Ebenen behalten).
- **Decode-Runde** 80,4 ms Median (25.10.: 88,7 ms): Rechnen S0 22,9 ms (MoE 13,3, QPN8-FP8 5,0), V100-Stufen je ~10,7 ms (MoE 5,5), S4 22,7 ms (MoE 8,3, QPN8 5,2, Kernel2 4,7 = Ziel-`lm_head` und Entwurf, CSF 0,8); Summe + Übergaben = Runde.
- **Hebel nach Größe:** (1) Prefill-Chunk: Der MoE-Kern liest je 512er-Chunk fast alle Expertengewichte (≈ 3,5 GiB je Schicht, bandbreitengebunden) – größere Chunks halbieren das, kosten aber Aktivierungsspeicher auf PP0 (KV 1,85 GiB, 524k braucht 1,59) und vergrößern bei kurzen Prompts die Pipeline-Blase (25.10.: 8 687 Token mit 1024 kein Gewinn); bei langen Prompts neu messen. (2) Schichten von S0 wegverlagern: S4 ist 1,15 s schneller, aber für eine Schicht (~3,8 GiB) fehlt auf S4 und den V100 der Platz; nur mit freiem Speicher (Entwurf in 8 Bit ≈ −1,2 GB auf S4). (3) `fp8_qpn8_mma_sm75` (95 ms/Schicht) gegen Entpacken + cuBLAS messen. (4) mHC-Prenorm auf Turing 1,6× langsamer je Schicht als auf V100: Triton-Kern ohne `maxnreg` (Turing-Registerdeckel 64, Gedächtnis `project_turing_triton_register_cap`) → ~0,2 s auf S0 je 16k. (5) Decode: Entwurf in 8 Bit (~1,6 ms je Runde), sonst bandbreitengebunden.

**Nachtrag 05.11. 21:10 (CET): GLM, DeepSeek-V4 und K7 laufen seit 20:09–20:50 aus dem eingefrorenen Baum `1Cat-vLLM-v6` (Zweig `prod-v6` = `fork-main-v6` = 33a070e99 = glm-vision-pp 49be961c1 + 1Cat main b2b6b3bb9 + zwei Nahtstellen-Commits, Tag `verified-2026-11-05-prod-v6`). Das 27B-FP8-RTX bleibt vorerst auf v5d.**
- **Merge** ohne rerere (die Auflösungen des Probe-Merges vom 28.10. hätten in fünf Dateien unsere Seite ganz behalten und main-Änderungen verworfen); 17 Konfliktblöcke in 11 Dateien von Hand, Auflösung je Datei in der Merge-Nachricht; `runtime_reference.md` neu erzeugt. Nahtstellen: d39f2b85b (main-V4.1-Aufrufer von `attend_gathered_keys` an die fusionierte Sparse-Softmax von #1280 angepasst, ubatching-Docstring ohne Modellnamen, `csrc/ops.h` im clang-format von main), 33a070e99 (GLM-MTP ruft die FP8-Lader mit dem Modell auf wie im #1286-Zweig; mypy-Fall am UVA-Finalizer). pre-commit grün bis auf `moe_runner.py` (wie main), mypy-3.10 über alle Dateien grün.
- **Bau** `build_v6merge_2026-11-05.sh` (28 min, ccache 95 %): FlashAttention-V100-Quelle als eigene Kopie `~/.cache/build-deps-v6-2026-11-05/` auf dem Pin c2eda5e6 mit allen fünf Patches des cmake (neu von main: `sm70_flash_attn_d256_splitkv_n.patch`, #1298); cutlass/triton_kernels aus `1Cat-vLLM-work`; `_C` 2bdf7915d353, FA2 d0363d34bcfb (enthält die neuen V100-Ops `sm70_d256_splitd_n32_dense_splitkv_fwd` und Q4096-Prefill), FA2-sm75 802051016046 aus v5g.
- **Tests** `v6merge_tests_2026-11-05.log` (190 Dateien, je RTX + V100, sm7x-Triton der Produktion; rote Dateien gegen den Basisbaum `1Cat-vLLM-pp-skip`): neu rot gegenüber der Basis nur Testattrappen; Merge-Nahtstelle: `offloading_connector/test_scheduler.py` (main-Test #1244 ruft `get_replay_boundaries` mit einer Attrappe ohne unser `drop_eagle_group_ids`); main-eigen nach Quellvergleich (Test und Code identisch mit main): `test_sm70_fp4_mainflow` (`top_k`, #1277), `test_deepseek_v41_tail` (`resolve`-Lambda), `test_shared_expert_native` (`plan()`-Signatur), V4.1-dspark/graph_metadata, V100-only-Tests von main ohne Skip auf der RTX. Noch zu klären mit einem main-Bau (nach der A/B-Kette, kein Bau neben gezählten Boots): `kv_zero` (`kv_block_copies`), `fused_sigmoid_gating` (`gdn_policy`), `long_attention_graphs` (`kv_connector`, #1232), `topk_topp_tied_cutoffs` auf V100 (Referenzweg 2× statt 1×, Ergebnis gleich).
- **A/B-Kette** `v6merge_ab_chain_2026-11-05.log` (14:37–18:48, je T T P T P, Speicherspur, Seiten-Cache geräumt; Tabellen in LEISTUNGSHISTORIE): GLM gegen v5g und DeepSeek gegen v5d in allen Größen gleich (Prefill, Decode, GSM8K samt Annahme, 500k-Kontext, GPU-Spitzen, KV-Pool, 8 Texte zeichengleich). 27B-FP8-RTX gegen v5d (plus Reihe b T P T P): Decode, GSM8K, Texte gleich, aber einer von fünf v6-Boots (a-T4) über den ganzen Arm im Prefill +23 % (6,83 statt 5,56 s, Langkontext-TTFT +11 %), Ursache offen (Takt, Temperatur, CPU, Routen unauffällig); kurze Bootreihe T/P mit PCIe-Mitschnitt `ab_v6_fp8rtx_2026-11-05c.log`. Zwei Messstörungen kamen vom STT-GPU-Worker (Mundwerk-Diktat `device=auto`): Parakeet 3 516 MiB auf Karte 0 im DeepSeek-Arm T4, Whisper 2 100 MiB auf Karte 3 im GLM-Kontrolllauf.
- **Umstellung** 20:09–21:03 mit `make_prod_v6_2026-11-05.sh` und `chain_v6_2026-11-05.sh glm dsv4 k7` (Eintrag aus dem A/B-T-Eintrag, Caches = Kopien der T-Caches `*-<key>-prod-v6-2026-11-05`, Sicherungen `config.yaml.vor-prod-v6-<key>-2026-11-05`); Rücksprung je Eintrag `rollback_prod_v6_2026-11-05.sh <glm|dsv4|k7>` (holt nur diesen Block aus der Sicherung). Kontrollläufe `validate_v6_{glm,dsv4,k7}_2026-11-05.log` bestanden (Texte = A/B-T1 bzw. K7 = v5d-Kontrolllauf, GSM8K je 29/30, Präfix-Cache, Robustheit 5/5, Langkontext bis zum Maximum, GLM 7 Bildfälle). Kontrolllauf-Skript `validate_prod_v5f_2026-11-05_run.sh` fährt die Bildfälle nur noch für GLM.
- **27B-Nachmessung** 21:03–21:47 (`ab_v6_fp8rtx_2026-11-05c.log` T/P im Wechsel, `…d.log` sechs T): wieder ein langsamer v6-Boot (6,83 s wie a-T4, fester zweiter Zustand ab Boot), PCIe unter Last stets Gen 3 x4. Bilanz v6 2 von 15, v5d 0 von 8. **27B bleibt auf v5d**, Ursache offen. Nächster Schritt: in einem langsamen Boot Schrittzeiten bzw. ein nsys-Profil gegen einen schnellen (die Bootreihe muss den langsamen Zustand erst treffen, etwa 1 von 7).
- **Tests geklärt 22:05:** Merge-Nahtstelle behoben (e3ebb36fb auf `fork-main-v6`: Attrappe mit `drop_eagle_group_ids`, gepusht). Referenzbau von reinem 1Cat main b2b6b3bb9 in `1Cat-vLLM-main-check` (`build_maincheck_2026-11-05_run.sh`, Flash-V100 nur 7.0, main kann 7.5 nicht) und Gegenprobe `maincheck_tests_2026-11-05.log` (11 Dateien, V100, sm7x- und Standard-Triton): **213 identische Fehlschläge auf main und v6** (`kv_zero`, `fused_sigmoid_gating`, `long_attention_graphs`, `topk_topp` V100, `fp4_mainflow`, V4.1-tail/dspark/graph_metadata, GGUF shared_expert native/state, `offloading test_two_groups…`) – alle main-eigen, der Merge bringt keinen neuen. Möglicher Test-PR an 1Cat später (nach unserer Arbeit).
- **27B-Ausreißer, Diagnosereihe 06.11. 06:43–07:30** (Einzelheiten LEISTUNGSHISTORIE): Zweig `q27-hostreduce-probe` (1f9fbd3bc, lokal, Baum `1Cat-vLLM-main-v6`) misst den Durchsatz des Host-Reduce-Kanals direkt nach dem Öffnen und nach der Graph-Aufnahme. Reihe `ab_v6_fp8rtx_2026-11-06e.log`: 16 von 16 schnell (Prefill 5,54–5,55 s, Probe 2,48–2,53 GB/s an beiden Stellen); ohne Modell (40 Prozesspaare, `hostreduce_open_probe_v6_2026-11-06.log`) ebenfalls nie langsam. 0 von 16 ist bei 7,4 % noch Zufall (≈ 29 %). Zwei Deutungen offen: Glück, oder die frühe Probe verhindert den Zustand (erste Benutzung des Kopier-Streams in ruhiger Lage statt im Profil-/Aufwärmlauf). Reihe f (nur Probe nach der Aufnahme) 10 von 10 schnell. **Störfaktor: Neustart des Mini 06.11. 05:31**; alle langsamen Boots lagen bei 36–47 h Laufzeit. Zerstückelungstest (`fragment_dma_test_2026-11-06a.log`, jede zweite Seite von 8 GiB belegt) ändert den Pufferdurchsatz nicht → IOMMU/Seitenlage widerlegt. Reihe g (v6 ohne Probe, Baum `1Cat-vLLM-main-v6` wieder auf `fork-main-v6`) 24 von 24 schnell → **seit dem Neustart 50 von 50**, der Zustand hängt an langer Laufzeit (≈ 2 % Zufall). IOVA-Löcher (`iova_holes_dma_test_2026-11-06a.log`) ebenfalls ohne Wirkung. **Offen bis hohe Laufzeit** (ab Sa 07.11. abends ≈ 36 h; Neustart Mo 05:30): dann v6 mit Diagnosezweig `q27-hostreduce-probe` (e9a4266d5 im Fork, für beide Proben b376394ae+1f9fbd3bc) im Wechsel mit v5d; Systemprotokoll Dienst `buddyinfo-log` → `buddyinfo_2026-11-06.csv`. Das 27B bleibt auf v5d.
- **27B-Ausreißer, Nacht 06.11. 02:44–05:08** (Peuqui 02:40 „Woran liegt es, dass du nicht weitermachst?“): Bibliothekstausch v6-Python/v5g-`.so` startet nicht (`cudaHostRegister` invalid argument); `CUDA_DEVICE_MAX_CONNECTIONS=32` senkt die Rate allenfalls (1 von 32), behebt sie nicht; weitere 16 v5d-Boots schnell. Bilanz v6 6 von 81, v5g + v5d 0 von 52 → main-Merge. Plan: (1) Diagnose, die den Zustand früh erkennt (Durchsatz des Host-Reduce-Puffers direkt nach dem Öffnen und nach dem Warmup je Worker loggen), damit eine Reihe nicht 32 Boots braucht; (2) Bisektion des main-Merges an Zwischenständen (26 fremde PRs), zuerst die Kandidaten, die beim 27B-Boot laufen (#1297 Teiltreffer Hybrid-Mamba, #1288/#1290 Mixed-Prefill samt neuer Graph-Größen 64–256, #1284 PyNCCL out-of-place, PyNCCL-Allgather-Standard, #1267 Sampler).
- **27B-Ausreißer, Ursachensuche bis 00:41** (Peuqui 22:10 „dem sollten wir nachgehen“; Einzelheiten LEISTUNGSHISTORIE): Kernelzeiten in schnellen und langsamen Boots gleich, langsamer sind nur die Kopier-Engine-Transfers des Host-Allreduce über den `/dev/shm`-Puffer (2,82 → 2,10 GB/s); PCIe, Replays, Seitenlage und Kopiermuster (isoliertes Messprogramm `hostreg_dma_probe_2026-11-05.py`) und der Host-Reduce-Code ausgeschlossen. Bilanz v6 4 von 33, v5g 0 von 16, v5d 0 von 20 → Ursache im main-Merge; sequenzielles Öffnen des Puffers (Versuch 531806ca6, lokal) hilft nicht. 27B bleibt auf v5d. Nächste Schritte: native gegen Python trennen (v6-Python mit v5g-Bibliotheken), dann main-Commits einzeln; Pufferdurchsatz direkt nach dem Öffnen messen.
- **GPU-Fenster** 21:48 bei AIfred-Intelligence beendet.

**Nachtrag 05.11. 12:35 (CET): GLM läuft seit 12:01 aus dem eingefrorenen Baum `1Cat-vLLM-v5g` (Zweig `prod-v5g` = 1f17e135f = prod-v5f + UVA-Offload exakt gepinnt und Einbettung PP0/PP4 geteilt, Tag `verified-2026-11-05-prod-v5g`).** (Peuqui 05.11. 10:00 „nimm dir den doppelten RAM-Verbrauch vor“)
- **Änderung** 1f17e135f (Zweig `glm-vision-pp`, Baum `1Cat-vLLM-pp-skip`): `Tensor.pin_memory()` rundete über den Caching-Host-Allocator auf Zweierpotenzen auf (Einbettung 1,18 GiB → 2,00 GiB gepinnt, zweimal: PP0 und DFlash-Kopie auf PP4). Jetzt memfd in exakter Größe + `cudaHostRegister` (portable, mapped); gleiche Einbettungstabellen (Name, Form, dtype, TP/DP-Rang) teilen eine Abbildung über den torch.distributed-Store, nur der Erzeuger kopiert. Test `tests/model_executor/test_uva_shared_host_memory.py`.
- **A/B/A/B** 10:32–12:00 (`ab_shared_glm_2026-11-05b.log`, T = v5g, P = v5f, T T P T P): Shmem der Gruppe 1,29/1,30 gegen 4,12 GiB, Boot-Swap 3,76/1,06 gegen 4,70/5,00 GiB, bereit 318/280 gegen 322/315 s, init engine 35,5/23,2 gegen 37,4/37,7 s; Prefill im eingeschwungenen Zustand gleich (dritter Lauf überall 4,16–4,17 s, nur die ersten Läufe nach dem Boot bei P langsamer), Decode kurz 41,79/41,78 gegen 41,58/41,61 tok/s, GSM8K 29 in allen Armen (Annahme 5,423), 516k 94,8/94,6 gegen 95,4/94,2 ms/Schritt, GPU-Spitzen ±20 MiB, KV-Pool 582 542 gegen 578 061 Token, 8 Qualitätstexte T1 = P3 zeichengleich. Tabelle in LEISTUNGSHISTORIE.
- **Umstellung** 12:01 mit `install_prod_v5g_glm_2026-11-05.sh` (Sicherung `config.yaml.vor-prod-v5g-glm-2026-11-05`, Caches `*-glm-prod-v5g-2026-11-05`, cmd unverändert, nur Baum und Caches), Rücksprung `rollback_prod_v5g_glm_2026-11-05.sh` (→ v5f). Kontrolllauf `validate_v5g_glm_2026-11-05.log` bestanden: bereit 297 s, Prefill 4,48/4,37/4,18 s, Decode kurz 41,81 tok/s, Präfix-Cache 55 296 von 62 372 Token, Robustheit 5/5, 8 Texte = A/B-T1, GSM8K 29/30, 516k 96,0 ms/Schritt, 7 Bildfälle von Hand gelesen (Handschrift-Plan mit `reasoning_effort` max diesmal ohne Antwort nach 4 000 Denk-Token, liest aber alle Zeilen richtig). Das Kontrolllauf-Skript benennt die Langkontext-Datei jetzt nach dem Baum (`longctx-prod-v5g-glm-max.json`). Die übrigen drei Einträge bleiben auf v5d.
- **AIfred-Intelligence** 12:31 informiert (Ende GPU-Fenster, Echttest auf v5g).
- **PRs an 1Cat 13:10:** #1362 um den Lader-Commit für Bildteile erweitert (924bd588c); neu **#1365** (Ports vllm#60238/#48729/#47985 gegen main b2b6b3bb9, Zweig `pr-mm-pp-ports`); #1286 um den Bildteil ergänzt (c39294460, 3315505d2 und neuer Test `tests/models/glm5next/test_vision_row_chunks.py` 75fd75d70, im Fork 49be961c1 auf `glm-vision-pp`). Texte in `upstream-contrib/18-1cat-pr-2026-11-05/`. Zurückgestellt bis nach dem main-Nachzug: exaktes UVA-Pinnen als PR (main hat seit #1199 einen gleichen Helfer im PLE-Code, gehört an eine gemeinsame Stelle) und das Teilen der Einbettung als ausdrückliches Opt-in des Modells statt der Typ-Heuristik (Gedächtnis `project_pr_round_2026-10-27`). AIfred-Intelligence: Echttest auf v5g bestanden (Medikationsplan mit `high` alle sechs Zeitspalten richtig), GLM bleibt geladen, AIfred aus.

**Nachtrag 05.11. 09:50 (CET): GLM läuft seit 09:20 MIT Bildteil aus dem eingefrorenen Baum `1Cat-vLLM-v5f` (Zweig `prod-v5f` = `glm-vision-pp` = d81d54535, Tag `verified-2026-11-05-prod-v5f`).**
- **A/B/A/B** 07:48–09:17 (`ab_vision_glm_2026-11-05a.log`, T = Bild-Eintrag auf v5f, P = prod-v5e): Prefill 4,27/4,27 gegen 4,29/4,17 s, Decode kurz 41,81/41,81 gegen 41,82/41,81 tok/s, GSM8K 29/29 gegen 29/29 (Annahme 5,423 gegen 5,430), Langkontext 516k 95,9/95,8 gegen 95,5/94,0 ms/Schritt, 8 Qualitätstexte T1 = P3 tokengleich, GPU-Spitze Karte 0 +174 MiB, KV-Pool 578 061 gegen 676 645 Token. Boot 317/311 gegen 307/290 s: +3,6 s Encoder-Profilierung, Rest Bremsung an MemoryHigh 16 GiB (T erreicht die Grenze schon beim Laden; Rest-Cache des vorigen Arms 0,9–2,7 GiB überlagert). Tabelle in LEISTUNGSHISTORIE.
- **Umstellung** 09:20 mit `install_prod_v5f_glm_2026-11-05.sh` (Sicherung `config.yaml.vor-prod-v5f-glm-2026-11-05`, Caches `*-glm-prod-v5f-2026-11-05`; im cmd nur `--limit-mm-per-prompt '{"image":12,"video":0}' --mm-processor-cache-gb 1`, Prozessor-Cache je Prozess, Standard 4 GiB hätte bis 8 GiB Host-RAM gekostet), Rücksprung `rollback_prod_v5f_glm_2026-11-05.sh` (→ v5e ohne Bildteil). Kontrolllauf `validate_v5f_glm_2026-11-05.log` (Skript `validate_prod_v5f_2026-11-05_run.sh`, mit Bildfällen) bestanden: Prefill 4,27 s (2 033 tok/s), Decode kurz 41,80 tok/s, Präfix-Cache 55 296 von 62 372 Token (erstes Token 29,1 → 4,6 s), Robustheit 5/5, 8 Qualitätstexte = A/B-T1, 7 Bildfälle, GSM8K 29/30, Langkontext 516k 93,2 ms/Schritt, GPU-Spitzen 48 313 / 30 646 / 46 997 / 30 502 / 30 828 MiB. Die übrigen drei Einträge bleiben auf v5d.
- **AIfred-Intelligence** informiert (liest `image:12` aus dem Eintrag, schickt Chat-Bilder direkt an GLM); GPU-Orc 0.7.0 und TTS-Suite 09:27 nach Absprache neu gestartet, GLM unberührt.
- **Rest-Swap:** DeepSeek-Messboot 07:41 (`model_load_memtrace_2026-11-05.sh`, `dsv4_load_memtrace_2026-11-05/`): Spitze 15,08 GiB, kein Swap, keine Grenzereignisse, Seiten-Cache 2,8 GiB. GLM braucht ~20 GiB (Prozesse ~13,5 + Einbettung doppelt im RAM 2,6 + weiterer Shmem ~1,5 + Bibliotheken ~2). Empfehlung an Peuqui: `sudo systemctl set-property llama-swap.service MemoryHigh=22G` (die 16 G von 28.09. galten der Seiten-Cache-Flut vor dem Direct-IO-Lader). Hebel ohne VRAM-Kosten: eine gemeinsame Host-Kopie der Einbettung für PP0 und PP4 (−1,2 GiB), noch nicht begonnen.

**Nachtrag 05.11. 07:45 (CET): GLM-Bildteil läuft im Entwicklungszweig `glm-vision-pp` (Baum `1Cat-vLLM-pp-skip`, d81d54535 = fork-main-v4 f0a168c29 + 6 Commits); Produktion damals noch v5e (`image:0`).** (Peuqui 05.11. 06:00 „geh das an … Ich will, dass GLM funktioniert“)
- **Ursachen:** (1) `Glm5NextForConditionalGeneration` baute den Bildteil immer ohne quant_config (1Cat-Kommentar zum zai-org-FP8-Checkpoint, dort BF16); NVIDIAs FP4-Local quantisiert ihn (attn MXFP8, MLP/Merger W4A16-NVFP4, 124 Schichten), Boot brach beim Laden ab. Kein FP8-Checkpoint war je bei uns; Fassungen auf HF: zai-org FP8 und BF16, nvidia NVFP4 (alle mit BF16-Bildteil), nur FP4-Local quantisiert ihn. (2) Bildteil auf allen 5 Stufen gebaut, rechnet nur auf PP0. (3) V2-Runner profilierte den Encoder nie (KV-Pool ohne Platz für Bildaktivierungen). (4) Lader las den Bildteil (372,5 MiB, Shard 1) auf jeder Stufe und entpackte dessen MXFP8 auf der CPU, auch in der heutigen Produktion mit `image:0`. (5) Dummy-Video-Frame-Suche (glm4_1v) zählte bei 524k Kontext bis ~60 000 Frames und warf in GLMs smart_resize.
- **Commits** (Zweig `glm-vision-pp`): 42bb59f6b Port vllm#60238 (Türme auf späteren PP-Stufen unter V2 als StageMissingLayer; Testattrappe `test_uva_tower_offload` ergänzt); 35b8bdcbd Port vllm#48729 (Frame-Suche 1…600 gegen das Video-Pixelbudget, Test übernommen); 60129d23d Port vllm#47985 (V2-Encoder-Profilierung); bbce30aa9 GLM-Bildteil mit `declared_quant_config`, Präfix `attn.qkv`; c47e6e5d2 Lader überspringt fehlende Türme (StageMissingLayer/PPMissingLayer-Kinder des Multimodal-Modells, Präfixe "" und "model."; Tests 33 bestanden); d81d54535 Bildteil rechnet tokenweise Schritte in 4096-Zeilen-Stücken (Aktivierungsspitze größtes Bild 1338 → 720 MiB, sonst bootet 524k nicht: PP0 KV 1,37 < 1,59 GiB).
- **Rauchtest-Werkzeug** `~/.cache/bench-scripts/glm_vision_tower_check_2026-11-05.py` (Bildteil allein auf einer Karte gegen fp32 auf exakt entpackten Gewichten; `--profile-input`, `--determinism`): jede Schicht rel. L2 2–5·10⁻⁴, kein NaN, größte Aktivierung 226 (0,3 % fp16); Ende-zu-Ende 2,0–6,4 % gegen fp32, bf16-Rechnung (Ampere-Weg) 6,6–23,4 %, also fp16 3–4× näher. Kerne: Qpn8Mxfp8LinearKernel, TuringQpn2NvFp4LinearKernel, FA2-sm75. Encoder bitgleich in und zwischen Prozessen. Größtes Bild (31 684 Patches, 7 921 Token) 3,6 s.
- **Testläufe** `glm_vision_run_2026-11-05{,-b,-c,-d}.log` (Eintrag `vision_entry_glm_ppskip_2026-11-05.yaml` = Produktion + `image:12`, Caches `*-glm-vision-2026-10-31`): a Frame-Suche, b KV zu klein, c und d bestanden. KV je Stufe 1,85 / 2,78 / 2,77 / 2,78 / 3,51 GiB, Pool 578 061 Token (Produktion 676 645), bereit 304 s, Prefill 8 687 Token 4,27 s (2 035 tok/s), Decode kurz 41,81 / 41,82 tok/s, 8 Qualitätstexte tokengleich zur Produktion (beide Läufe), Langkontext 516 196 Token 95,0 ms/Schritt 47,8 tok/s, GPU-Spitzen 48 313 / 30 644 / 46 997 / 30 502 / 30 826 MiB (Produktion 48 139 / 30 746 / 47 517 / 30 502 / 30 748). Bilder (auf 2048 px, ~3 662 Token): erstes Token 2,8–4,6 s, zwei Bilder 6,2 s. Händisch geprüft: RC-Heli (liest „T-REX 550E“, „pitch or die“), Blume/Ameise, Segelboote, Medikationsplan (10 Zeilen Name/Wirkstoff/Stärke/Zeiten/Daten fehlerfrei), Handschrift (unsichere Stellen selbst markiert).
- **Nebenbefunde:** GLM-5.3-Template kennt kein `enable_thinking` (nur `reasoning_effort` low/high/max, Standard max), das Modell denkt immer, unser `default-chat-template-kwargs` wirkt nicht. Lange Prompts liefern von Boot zu Boot andere Texte, auch in der Produktion (A/B 04.11.: 5 Boots, Langkontext-Antworten verschieden, kurze Prompts gleich), Bildteil nicht beteiligt; Ursache offen. PyAV (`av` 19.0.2) ins vLLM-venv installiert (Peuqui 07:30), GLM-4V-Prozessortests 13/13. `malloc_trim` nach Laden/Warmlauf gab nur 2–19 MiB je Worker zurück (verworfen, Commit entfernt).
- **Vergleich mit dem Original** (zai-org/GLM-5.3-Flash Shard 62, 1,17 GiB, `~/.cache/quality-ref-2026-11-05/`, `glm_vision_weights_compare_2026-11-05.py`): alle 223 BF16-Tensoren des NVIDIA-Bildteils bitgleich zum Original, MXFP8-Codes 100 % = gerundetes Original (Gewichtsfehler 2,65 %), NVFP4-Codes 96,3–96,6 % (Gewichtsfehler 9,5 %). NVIDIA hat den Bildteil nur quantisiert, nicht nachtrainiert. BF16-Bildteil kostet auf PP0 +0,68 GiB, dann trägt PP0 nur ~385k statt 524k Kontext. Wirkung auf die Bildmerkmale noch ungemessen (`glm_vision_tower_check_2026-11-05.py --original <Shard> <Bilder>`).
- **Offen:** Bildmerkmale quantisiert gegen Original messen, PRs an 1Cat (Ports gegen main, Lader-Commit zu #1362, GLM-Bildteil zu #1286).

**Nachtrag 05.11. 01:15 (CET): GLM läuft seit 00:47 aus dem eingefrorenen Baum `1Cat-vLLM-v5e` (Zweig `prod-v5e` = f0a168c29, Tag `verified-2026-11-05-prod-v5e`): der Lader liest Randmodule nicht mehr, die eine PP-Stufe nicht hält.**
- **Korrektur** (Peuqui 04.11. 23:00 „bau die empfohlenen Korrekturen ein … heute Nacht AB“): f0a168c29 auf `fork-main-v4` (gepusht, auch `pp-missing-skip`): `default_loader._missing_module_filter` sammelt die `PPMissingLayer`-Kinder des Decoder-Stapels und der Sprachmodell-Wurzel, `direct_io.missing_module_filter` ordnet die Checkpoint-Namen über dieselben Präfixe wie der Schichtfilter zu; gilt für Standard- und Direct-Laden unter PP, allgemein für jedes Modell. GLM: PP0 überspringt `norm` + `lm_head`, PP1–PP3 zusätzlich `embed_tokens`, PP4 hält alles (DFlash-Kopie der Einbettung). DeepSeek (Checkpoint `embed`/`head`) wäre nur bei `norm.weight` betroffen; DeepSeek, Coding-K7 und 27B-FP8 bleiben auf `1Cat-vLLM-v5d`. Tests: `test_direct_io.py` 30 bestanden (8 neu), weitere Ladertests bestanden, mypy grün; `check-layering` meldet vorbestehende Kopplungen in `moe_runner.py` und `ubatching.py` (schon in fork-main-v4, offen).
- **A/B/A/B** 23:15–00:46 (`ab_ppskip_glm_2026-11-04a.log`, neues Skript `ab_variant_2026-11-04.sh` mit `AB_MEMTRACE`/`AB_EVICT`): Gewichte laden 192 gegen 259–263 s (−26 %), bereit 301/306 gegen 397/346 s, Boot-Swap der Gruppe 4,7–5,0 gegen 10,7–14,9 GiB; Prefill, Decode, GSM8K-30 (29, Annahme 5,430), langer Kontext, GPU-Spitzen und KV-Pool (676 645) gleich; acht Qualitätstexte zeichengleich. Tabelle in LEISTUNGSHISTORIE (05.11.).
- **Umstellung** 00:47 mit `install_prod_entry_2026-11-03.sh` (Sicherung `config.yaml.vor-prod-v5e-glm-2026-11-05`, Caches `*-glm-prod-v5e-2026-11-05`), Rücksprung `~/.cache/bench-scripts/rollback_prod_v5e_glm_2026-11-05.sh` (→ v5d). Kontrolllauf `validate_v5e_glm_2026-11-05.log` bestanden: bereit 296 s, Prefill 4,26 s (2 038 tok/s), Decode kurz 41,82 tok/s (23,9 ms/Token), GSM8K 29/30, Präfix-Cache 29,1 → 4,47 s, Robustheit 5/5, 516k 93,8 ms/Schritt, Texte gleich dem A/B, kein Traceback. In diesem Baum wird nicht entwickelt.
- **Danach:** Testeintrag `GLM-5.3-Flash-NVFP4-DFlash2-vision-vllm` (Bildteil, `image:12`, eigene Caches `*-glm-vision-2026-10-31`) für AIfred-Intelligence eingefügt (`glm_vision_test_entry_2026-11-05.sh add|remove`, Sicherung `config.yaml.vor-glm-vision-test-2026-11-05`); er misst Speicher und KV mit Bildteil (Zusage vom 20.10.).
- **Bildteil-Test von AIfred-Intelligence 01:12 gescheitert, Eintrag wieder entfernt:** Boot brach nach 46 s beim Laden ab (PP1, PP2: `blocks.0.mlp.down_proj.weight` Checkpoint (1024, 2048) gegen Parameter (1024, 4096)). Der Bildturm ist im NVFP4-Checkpoint gemischt quantisiert (attn.qkv/proj MXFP8, MLP NVFP4, 124 quantisierte Linear-Schichten, BF16 nur Normen/Biases), `Glm5NextVisionTransformer` schaltet die quant_config für `visual.*` aber ab (Kommentar stammt vom FP8-Checkpoint) und wird auf jeder PP-Stufe gebaut; PP0 wählte `FLASH_ATTN` (Turing-FA2) für den ViT. Speicher mit Bildteil daher weiter ungemessen. Korrektur (quant_config an den Bildturm, Bau nur auf PP0) ist eine eigene Aufgabe, Entscheidung Peuqui. Eintrag mit `glm_vision_test_entry_2026-11-05.sh add` wieder einfügbar.
- **PR an 1Cat:** #1362 „[Bugfix][Loader] Skip the embedding, final norm and LM head a pipeline stage does not hold“ (05.11. 01:20, Zweig `pr-pp-missing-skip` = 33da5dd64 auf main b2b6b3bb9, Baum `1Cat-vLLM-pr-pp-missing-skip`, Text `upstream-contrib/18-1cat-pr-2026-11-05/body-pp-missing-skip.send.md`; Tests auf main: test_direct_io 30, index_filter 14, ep_weight_filter 36, eagle_weight_sharing 8, dspark 15, mtp_skip 13 bestanden, mypy grün, `check-layering` nur `moe_runner.py` 37 → 39 wie auf main).

**Nachtrag 04.11. 22:55 (CET): Ursache des Swaps beim GLM-Laden gefunden — die Stufen ohne `lm_head` entpacken ihn trotzdem auf der CPU. Korrektur offen, Produktion unverändert.** (Behoben, siehe Nachtrag 05.11. 01:15.)
- **Befund (Peuqui 22:25):** Jeder GLM-Boot seit mindestens 03.11. (geprüft 03.11. 07:14, 16:38, 18:27; 04.11. 06:10, 22:22) schiebt beim Gewichteladen 13–16 GB in den Swap, DeepSeek-Boots nie (+0,2–0,6 GB, Prometheus Port 9091). Der Swap kommt aus `llama-swap.service` selbst (MemoryHigh 16 GiB, `memory.peak` 16 387 MiB, `memory.swap.peak` 15 666 MiB), nicht aus Mangel am Rechner (vorher 23 GB frei). Gewichte laden 280–420 s gegen 168–184 s bei DeepSeek (165 gegen 156 GB).
- **Messboot 22:42–22:51 (Fenster mit AIfred-Intelligence abgesprochen):** `~/.cache/bench-scripts/glm_load_memtrace_2026-11-04.sh` mit dem neuen Mitschreiber `load_memtrace.py` (je Sekunde Speicher je Worker, offene Shards, Plattendurchsatz; alle 5 s smaps) und `load_memtrace_report.py`; Daten `glm_load_memtrace_2026-11-04/`. Kalt (Seiten-Cache 0 von 168 534 MiB). Gewichte 293 s, Boot 442 s. PP1–PP3 (V100) stehen 3:37 min auf Shard 3 (22:43:43–22:47:20) und wachsen dabei auf je ~7 GiB anonym in großen Abbildungen (≥ 300 MiB), Platte 20–180 MB/s; PP0 dasselbe bis 22:45:09 (7,2 GiB), PP4 nur 2,3 GiB. Danach lesen alle mit ~900 MB/s weiter.
- **Ursache (Code `1Cat-vLLM-v5d`):** Shard 3 enthält `lm_head.weight` (F8_E4M3 [154880, 4096], 605 MiB) mit E8M0-Skala. `dequantize_mxfp8_weight_pairs` (`mxfp8_utils.py`) lässt nur Module roh durch, die `_mxfp8_held_modules` (`glm5next/nvidia/model.py`) als MXFP8-Linear findet; auf PP0–PP3 ist `lm_head` eine `PPMissingLayer`, also entpackt jede dieser Stufen ihn per `dequant_mxfp8_to_bf16` auf der CPU (fp32-Kopie 2,42 GiB + Produkt 2,42 GiB + BF16 1,21 GiB ≈ 6 GiB) und verwirft ihn danach. Vier Stufen gleichzeitig ≈ 24 GiB → Gruppe am Deckel, Drosselung und Swap. Nur GLM nutzt die Paarstufe.
- **Offen:** Korrektur im Fork (eigener Arbeitsbaum), dann A/B und Umstellung. Nach dem Laden liegt GLM weiter knapp über dem Deckel (anonym ~10 GB + Shared Memory 4,1 GB + Dateiseiten); 6,6 GB blieben nach dem Messboot im Swap.

**Nachtrag 04.11. 20:30 (CET): Qualitätsvergleich 27B abgeschlossen; Peuqui: beim 27B nur noch FP8 (RTX), NVFP4 und das Original gelöscht. Produktion jetzt vier vLLM-Einträge.**
- **Ergebnis** (Abschnitt „04.11.2026: Qualitätsvergleich 27B“ in `docs/journal/LEISTUNGSHISTORIE.md`, Dateien `~/.cache/bench-scripts/qref_2026-11-04/`):
  - Token für Token gegen das unquantisierte Original (175 721 Positionen): KL NVFP4 0,0199 [0,0188; 0,0211] gegen FP8 0,0023 [0,0021; 0,0024] Nats (Faktor 6,9–12,2 je Bereich), Perplexität +1,8 % gegen +0,15 %, anderes Top-Token an 6,74 % gegen 1,99 % der Stellen; kein Anstieg mit der Position bis 32k.
  - MMLU-Pro 1 400 Fragen ohne Denken: Original 870, NVFP4 849, FP8 880; NVFP4 gegen FP8 gepaart 35 zu 66, p = 0,003; FP8 vom Original nicht zu unterscheiden (p = 0,13).
  - GSM8K alle 1 319 Fragen (max_tokens 16 384): NVFP4 1 277 (96,82 %), FP8 1 288 (97,65 %), gepaart 5 zu 16, p = 0,027; die 21 abweichenden Fälle gelesen (NVFP4: fünf klare Rechen-/Lesefehler; FP8: zwei der fünf sind Datensatz-Label 1038 bzw. Teilzahlen statt Summe 753).
  - Nadeltest 60k/120k/240k: alle drei 30/30 Einzelfragen; „alle zehn“ bei 240k Original und FP8 9, NVFP4 10.
- **Tempo bei Parallelität (A/B/A/B 19:40–20:15, `ab_concurrency_27b_2026-11-04.sh`):** einzeln NVFP4 +35,9 % (Aufsätze 75,23 gegen 55,35 tok/s) bzw. +32,5 % (GSM8K-30), mit drei gleichzeitigen Anfragen nur +5,3 % gesamt (126,92 gegen 120,58 tok/s) bzw. +1,5 % je Anfrage (GSM8K-30). Vermutete Ursache (nicht per Profil belegt): NVFP4 ab M 9 nur Zweizeilen-Kachel, FP8 hat den Turing-Kern m16n8k8 für M 9–512.
- **Aufgeräumt (20:20–20:28, Peuqui „auf das FP8 konzentrieren und die anderen Versionen löschen und auch aus den Profilen entfernen“):** Eintrag `Qwen3.8-27B-NVFP4-vllm` mit `remove_llama_swap_entries.sh` (Sicherung `config.yaml.vor-27b-nvfp4-raus-2026-11-04`, 21 → 20 Einträge); gelöscht `models--RadixArk--Qwen3.8-27B-NVFP4` (21 GB), das Original `~/.cache/quality-ref-2026-11-04` (52 GB), alle NVFP4-27B-Caches (`*-q27-prod-v5d/-v5b/-v5`, `*-q27dflash2-*`) und die Test-Caches `*-qref-2026-11-04`; `/` 66 → 155 G frei. `llama-swap-restart`: Autoscan entfernte AIfreds Profil `data/operating_points/Qwen3.8-27B-NVFP4-vllm.yaml` (Sicherung `operating-point-Qwen3.8-27B-NVFP4-vllm.yaml.vor-27b-nvfp4-raus-2026-11-04`), säte nichts neu; den VRAM-Cache-Eintrag nahm ich nach der Autoscan-Regel heraus (er prüft ihn nur, wenn er selbst die Config ändert; Sicherung `model_vram_cache.json.vor-27b-nvfp4-raus-2026-11-04`). HF-Cache enthält nur noch den Tokenizer Qwen/Qwen3-4B. vLLM-Menü: DeepSeek, DeepSeek-Coding-K7, GLM, 27B-FP8-RTX.
- **Nebenbei:** AIfreds Scheduler holte nach dem Neustart 14:08 die verpassten Morgenjobs nach (Gebet, Heizöl, Briefing) und lud DeepSeek; auf Peuquis Bitte die drei auf morgen verlegt (`data/scheduler/jobs.db.bak-20261104-vor-nachholen-abwuergen`), Peuqui startete den Dienst neu.
- **1Cat-Folgekommentar gesendet (20:24, Peuqui „Ja“):** unter Discussion #1353, https://github.com/1CatAI/1Cat-vLLM/discussions/1353#discussioncomment-19404743, Text `upstream-contrib/17-1cat-discussion-2026-11-04/comment-quality-27b.send.txt`, Live-Text gleich (`live-1353-comment-quality.json`); vorher 0 Kommentare, Discussion offen. Alle 31 Zahlen per Skript gegen die Messdateien geprüft.

**Nachtrag 04.11. 11:40 (CET): FP8-V100-Eintrag gestrichen; Qualitätsvergleich 27B NVFP4 gegen FP8 gegen das Original läuft (Peuqui: „fp8 v100 streichen, besserer Test der NVFP4 gegen FP8. Qualität muss herausgearbeitet werden“).**
- **FP8-V100 gestrichen (10:31):** neues Werkzeug `~/.cache/bench-scripts/remove_llama_swap_entries.sh <Stempel> <Eintrag>… [--apply]` (flock, Probelauf, prüft alle übrigen Einträge und Gruppen auf Gleichheit). Eintrag und Gruppenzeile raus, 22 → 21 Einträge, Sicherung `config.yaml.vor-fp8v100-raus-2026-11-04`. vLLM-Menü: DeepSeek, DeepSeek-Coding-K7, GLM, 27B-NVFP4, 27B-FP8-RTX. AIfred nennt den Eintrag nirgends; der Autoscan sät ihn nicht neu, weil FP8-RTX denselben Modellpfad belegt (`registered_model_paths`). Die Gewichte bleiben (FP8-RTX). Entfernt (Peuqui „Ja“, 13:20): die Caches `*-fp8v100-prod-v5d-2026-11-03` (2,0 GB) und der Baum `1Cat-vLLM-v100verify` (`git worktree remove`; Zweig `v100-tp2-grouped-verify` = 671babc33 und Tag `verified-2026-11-01-v100-verify` liegen auf dem Fork). Die V100-TP2-Merkpunkte (gruppierter Verify-Kern, FP8-Schnellwege) betrafen nur diesen Eintrag und ruhen.
- **Bezugsmodell:** unquantisiertes Qwen/Qwen3.8-27B (Revision 1d4bf0f2ff, Gewichte gleich der Quellrevision e13a4f0e35 von RadixArks NVFP4, nur die README unterscheidet sich), 55,6 GB in `~/.cache/quality-ref-2026-11-04/Qwen3.8-27B` (außerhalb von `~/models` und HF-Cache, also ohne Autoscan-Eintrag). Tokenizer und Chat-Template bytegleich zu NVFP4 und FP8.
- **Befund vorab:** RadixArks NVFP4 rechnet MLP und `lm_head` als NVFP4 (Gruppe 16), Attention in FP8, MTP und Bildteil BF16; sein Rezept ist W4A4, unser `TuringQpn2NvFp4LinearKernel` rechnet die Aktivierungen in fp16. Die FP8-KV-Anweisung des Checkpoints ignoriert unser Stack auf Volta/Turing (`vllm.py:1122`), KV bleibt bei beiden Modellen fp16.
- **Aufbau** (Kette `~/.cache/bench-scripts/qref_chain_2026-11-04.sh`, Unit `qref-chain-2026-11-04`, Log `qref_chain_2026-11-04.log`, Ergebnisse `qref_2026-11-04/`):
  - Teil 1, Token für Token: Testeinträge `*-qref-vllm` (`make_qref_entries_2026-11-04.py`: Produktionseintrag mit GMU 0,90 wegen der Logit-Blöcke von prompt_logprobs, eigene Cache-Kopien; das Original = FP8-RTX-Eintrag mit anderem Checkpoint). Korpus `qref_corpus_2026-11-04.py`: 163 840 Token in deutscher Prosa (AIfred-Doku), Wikitext-2, frischen englischen PR-Texten, eigenem Code, GSM8K-Lösungswegen und einem 32k-Dokument; dazu 24 Antworten des Originals (`qref_native_2026-11-04.py`). Alle drei Modelle bewerten dieselben Token-IDs (`qref_logprobs_2026-11-04.py`, Top-20); Auswertung `qref_report_2026-11-04.py`: Perplexität, ΔNLL und genäherte KL gegen das Original mit Bootstrap-Intervall, Top-1-Übereinstimmung.
  - Erster Lauf 11:35–11:56 verworfen: Mein Antwort-Generator gab statt der Prompt-IDs die Schlüsselnamen des `BatchEncoding` von transformers 5 weiter, das Original antwortete also auf „input_ids“; die Server-Prüfung wies die Folge beim Bewerten ab (HTTP 400). Behoben (Template als Text rendern, dann zerlegen, IDs geprüft), neu gestartet 13:24.
  - Teil 2, Aufgaben auf den unveränderten Produktionseinträgen: MMLU-Pro 1 400 Fragen ohne Denken (`mmlu_pro_client.py`), Nadeltest 60k/120k/240k (`needle_probe.py`), GSM8K alle 1 319 Fragen mit max_tokens 16 384 (`gsm8k_api_client.py`, neu `GSM8K_CONCURRENCY`, Standard 1); gepaarter McNemar-Test NVFP4 gegen FP8.

**Nachtrag 04.11. 08:15 (CET): Abschluss-Sweep aller sechs Produktionseinträge bestanden; das 27B-FP8 liegt jetzt auf der SSD.**
- **27B-FP8 auf die SSD (Peuqui: „hol die siebenundzwanzig-B-FP8-Fassung auf die SSD“, in den normalen Models-Ordner):**
  - **Kopie:** `~/.cache/bench-scripts/move_fp8_27b_to_ssd_2026-11-04.sh` kopierte 05:34:54–05:39:49 nach `/home/mp/models/Qwen3.8-27B-Dense-FP8-Block128-MTP-Qwen`, 163 Dateien, alle Größen gleich (Log `move_fp8_27b_to_ssd_2026-11-04.log`).
  - **CRC32:** 74 von 77 stimmten. Die drei Abweichungen (`chat_template.jinja`, `generation_config.json`, `tokenizer_config.json`) zeigt schon das Original gegen seine `crc32.txt`. Die Kopie ist per `cmp` bytegleich.
  - **Umstellung:** `switch_fp8_27b_ssd_2026-11-04.sh` stellte um 05:41 die beiden FP8-Einträge um (Sicherung `config.yaml.vor-fp8-ssd-2026-11-04`).
  - **Aufräumen:** Beide Sweep-Boots lasen nachweislich von der SSD. Danach ist die HDD-Kopie gelöscht. Auf `/mnt/speicher` liegt nur noch Qwen3VL-30B, dort sind 2,3 T frei, auf `/` 121 G.
- **Sweep 05:41–07:48:**
  - **Ablauf:** Peuqui stieß ihn an, AIfred war aus, `GPU_WINDOW_RELEASED=1`. Unit `sweep-2026-11-04`, Kette `sweep_2026-11-04/run_chain.sh`, Log `sweep_2026-11-04.log`.
  - **Tabelle:** `sweep_table_2026-11-04.py` → `sweep_2026-11-04/table.md`, Ergebnisse in `docs/journal/LEISTUNGSHISTORIE.md`, Abschnitt „04.11.2026: Abschluss-Sweep“.
  - **Neue Werkzeuge:** `coding_probe.py` (sechs Aufgaben mit verdeckten Asserts) und `glm_ab_client.stream()`.
- **Ergebnis:**
  - **Decode kurz** (tok/s, mehr ist besser) liegt höchstens 0,2 % neben den Kontrollläufen vom 02. und 03.11.: DeepSeek 55,86, K7 52,59, GLM 41,81, 27B-NVFP4 78,11, FP8-RTX 54,66, FP8-V100 47,44.
  - **GSM8K-30:** 29, 29, 29, 28, 27 und 27 richtig. Falsch sind nur die mehrdeutige Frage 12 und Antworten, die an der Grenze von 1 024 Token abbrechen.
  - **Coding:** 6/6 bei allen Einträgen.
  - **Texte:** 46 von 48 bytegleich. Die zwei Varianten der Zugfrage sind richtig (84 km/h).
  - **FP8-Boot von der SSD:** 5:29 → 2:34 min auf den RTX, 5:27 → 2:18 min auf den V100.
- **Offen bei Peuqui:**
  - **27B-NVFP4 behalten?** Gegen FP8-RTX ist es beim Decode +42,9 %, beim GSM8K-Tempo +33,0 % und beim Coding +36,9 % schneller, mit einem Pool von 1,04 Mio. statt 877k Token. Kein Test zeigt einen Qualitätsunterschied.
  - **FP8-V100-Eintrag weglassen?** Er ist in jeder Tempokennzahl langsamer als FP8-RTX (Decode −13,2 %, Prefill bei 250k 7:37 statt 4:31 min) und hat den halben Pool.
- **1Cat-Bericht gesendet (09:08):** Discussion #1353 „Three models on 3x V100 + 2x RTX 8000 with 1Cat-vLLM: numbers from August to November 2026“ in „Show and tell“ (Peuqui einverstanden), Text `upstream-contrib/17-1cat-discussion-2026-11-04/body.send.txt`, Live-Text gleich (`live-1353.json`). Zahlen gegen `sweep_2026-11-04/table.json` und die Logs geprüft; PR-Stand beim Senden 60 gemergt, 23 offen.

**Nachtrag 04.11. 04:55 (CET): Testmodelle aus dem HF-Cache und ihre drei llama-swap-Einträge entfernt (Peuqui); DFlash2 auf dem FP8-27B endgültig ohne Zusatzeintrag.**
- **Ursache der Mini-Modelle in AIfreds Menü:** AIfreds `scripts/llama-swap-autoscan.py` (ExecStartPre von llama-swap) sät für jedes Checkpoint-Verzeichnis mit Chat-Template im HF-Cache einen `-vllm`-Eintrag, und die 1Cat-/vLLM-Tests laden ihre Modelle in denselben Cache. So entstanden `Qwen3-0.6B-vllm`, `Qwen3-0.6B-FP8-BLOCK-vllm` und `tinysmokeqwen3moe-W4A16-first-only-CTstable-vllm`; dazu 51 Links in `~/models` auf GGUF-Testdateien (alle 51 in `autoscan-skip.json`).
- **Entfernt** mit `~/.cache/bench-scripts/aufraeumen_testmodelle_2026-11-04.sh --apply` (04:51): 102 HF-Repos und ein gemeinsamer Blob (6,37 GB, `/` 143 → 149 G frei), die 3 Einträge samt Gruppenzeilen (34 → 31, übrige strukturell unverändert geprüft), 51 Links, 51 Sperreinträge. Sicherungen `~/.cache/prod-switch-2026-09-29/{config.yaml,autoscan-skip.json}.vor-testmodelle-2026-11-04`. llama-swap lud die Config per `--watch-config` neu und meldet 31 Modelle.
- **Behalten im HF-Cache:** RadixArk/Qwen3.8-27B-NVFP4, maurienne-ai/Qwen3.8-27B-DFlash2-NVFP4-RTNcal, nvidia/Qwen3.8-Flash-Next-NVFP4 (nur Links nach `/mnt/speicher`), Qwen/Qwen3-4B (Tokenizer für AIfreds `context_manager.py`). `stt-suite` nutzt vom Host-Cache nur die Token-Datei.
- **Flash-Next gelöscht (Peuqui „wenn ja, löschen“, 04:54):** Gewichte `/mnt/speicher/models/Qwen3.8-Flash-Next-180B-A4B-NVFP4-MTP-nvidia-fc694b5` (124 GB, `/mnt/speicher` 1,8 → 2,0 T frei) und Link-Verzeichnis `models--nvidia--Qwen3.8-Flash-Next-NVFP4`; Config-Sicherung `config.yaml.vor-flashnext-loeschen-2026-11-04`. `llama-swap-restart` (Autoscan) nahm die 8 Einträge und 7 VRAM-Cache-Einträge heraus, säte nichts neu: 31 → 23 Einträge, übrige unverändert, keine Gruppe mit fehlendem Mitglied. AIfreds vLLM-Menü: die 7 Produktionseinträge. Fork-Code und PRs zu Flash-Next bleiben.
- **Getrennter Test-Cache umgesetzt (05:05, Peuqui):** `~/.cache/bench-scripts/pytest_1cat.sh` setzt PCI-Reihenfolge, `HF_HUB_CACHE=~/.cache/huggingface-tests/hub` und CUDA 12.8; `run_pytest_per_file.sh` ruft es auf (Sicherung `run_pytest_per_file.sh.vor-pytest-1cat-2026-11-04`). Geprüft: `opt-125m` landet im Test-Cache, nicht im Hauptcache. Regel in der Projekt-CLAUDE.md.
- **27B-NVFP4-DFlash2 entfernt (05:17, Peuqui: beim 27B nur mit Bildern):** Entwurf maurienne-ai aus dem HF-Cache gelöscht, `llama-swap-restart` nahm den Eintrag heraus (23 → 22, übrige unverändert), Sicherung `config.yaml.vor-27b-dflash2-raus-2026-11-04`. vLLM-Menü: DeepSeek, DeepSeek-Coding-K7, GLM, 27B-NVFP4, 27B-FP8-RTX, 27B-FP8-V100.
- **`/mnt/speicher` ausgemistet (05:15, Peuqui):** gelöscht `glm53-debug-checkpoints` (94 GB), `DeepSeek-V4-Flash-Mini8-…-Testcheckpoint` (29 GB, samt Link in `~/models`; nachbaubar mit `dsv4-mini/make_mini_dsv4.py`), GLM-Entwurf `main-bf582e4` (2,2 GB) und das Doppel `release-7d74cdd` (2,2 GB; vorher geprüft: 9 Dateien, gleiche Größen, gleicher SHA-256 wie die Kopie in `~/models`, die die Produktion liest), leerer Rest `Qwen3.5-397B-A17B-MTP-UD-IQ3_S`. `/mnt/speicher` 2,0 → 2,1 T frei. Es bleiben das FP8-27B, Qwen3VL-30B und der DeepSeek-GGUF.
- **DeepSeek-GGUF `UD-Q8_K_XL` (151 GiB, Juli) bleibt für einen Qualitätsvergleich (Peuqui):** Kopfdaten gelesen: Experten MXFP4 (129 Tensoren, 147,2 GB, wie in unserer Produktion), übrige Gewichte BF16 (555 Tensoren, 14,5 GB; Produktion FP8), kein Q8-Tensor, keine nextn-/MTP-/DSpark-Tensoren, 43 Schichten. Unterschied zur Produktion also nur BF16 gegen FP8 außerhalb der Experten, Laufzeit llama.cpp. Alte llama-swap-Vorlage liegt im Ordner (`llama-swap-profiles.yaml`, Pfad noch `~/models`).
- **DeepSeek-GGUF gelöscht (05:26, Peuqui „wenn das so ist, löschen“):** bitgleich zur Produktion geprüft: Schicht 0, Experte 0, Gate und Down, alle E8M0-Skalen und alle 4-Bit-Codes gleich (GGUF-Reihenfolge Element j unten / j+16 oben gegen Safetensors gerade unten); Expertensumme beidseitig 147,2 GB. Unsere Produktion ist das Original von DeepSeek (README: „FP4 + FP8 Mixed“, Experten MXFP4, Rest FP8 128×128, dazu DSpark-Kopf 10,9 GB). `/mnt/speicher` danach 2,2 T frei.
- **Abschluss-Sweep:** startet Peuqui selbst; Einträge DeepSeek, Coding-K7, GLM, 27B-NVFP4, 27B-FP8-RTX, 27B-FP8-V100 mit dem Kontrollprogramm plus Coding-Block; danach `LEISTUNGSHISTORIE.md` nachziehen und ein Verlaufsbericht für 1Cat als Discussion „Show and tell“ (Peuqui einverstanden).
- **DFlash2 auf dem 27B-FP8:** kein Zusatzeintrag (Peuqui 04.11.).

**Nachtrag 04.11. 04:40 (CET): PP2-Scheduler-Tests laufen mit einer sichtbaren Karte, #1349 um diesen Fix erweitert, Fork nachgezogen (Peuqui „na klar, den kannst du auch committen“).**
- **Ursache:** `test_v2_pp_spec_decode_respects_pipeline_cadence` täuschte `device_count` 2 vor, die Laufzeit-Standardwerte fragen dann jedes beteiligte Gerät ab, Gerät 1 eingeschlossen → `IndexError` in `device_id_to_physical_device_id`, wenn `CUDA_VISIBLE_DEVICES` eine Karte nennt. Den `IndexError` prüft 1Cat in `tests/video/test_h3_gpu_visibility.py` ausdrücklich, deshalb Fix im Test. `test_async_scheduling_pp_allows_rescheduling_with_output_placeholders` scheiterte an der Weltgrößen-Prüfung (schon in #1276 als rot genannt).
- **Fix:** Helfer `pretend_gpu_count` in `tests/v1/core/utils.py` ersetzt `device_count` und `is_device_capability` auf der Plattform-Instanz (Muster `_patch_visible_devices` in `test_sm70_gates_any_visible_device.py`), jede vorgetäuschte Karte antwortet wie die erste.
- **#1349:** zweiter Commit 9d0a833e2 (gepusht 04:19), Titel jetzt „[Test] Fix the V2 MTP profile report test and two PP2 scheduler tests“, Text `upstream-contrib/16-1cat-prs-2026-11-02/body-v2-profile-report-test.md`, Live-Text gleich, 2 Commits, MERGEABLE. `test_async_scheduler.py` + `test_scheduler.py` auf main 3 rot / 118 grün auf V100 und RTX, mit PR 1 rot (Abort-Test, behebt #1260) / 120 grün; die zwei Tests grün mit RTX, V100, beiden, keiner und allen fünf Karten sichtbar; pre-commit grün. Duplikatsuche: kein PR ändert die Tests oder `utils.py`; #1260 bringt fünf neue Tests mit `device_count` 7, im Text als Hinweis genannt.
- **Fork:** `fork-main-v4` = f29a2bf00 (gepusht): Cherry-pick 990ded8e6 + f29a2bf00 stellt die zwei nur im Fork vorhandenen Sync-PP-Tests aus fc51a3be1 (nie PR) auf den Helfer um. Beide Dateien 123 grün auf RTX und V100 (vorher 2 rot / 121 grün). Arbeitsbaum `1Cat-vLLM-fork-v4-dev` wieder entfernt.
- **Hardware der Systemplatte** (Lüfterstrom, Kabel, Gehäuse): macht Peuqui selbst, kein offener Punkt hier.
- **DFlash2-Zusatzeintrag für das 27B-FP8:** Entscheidung bei Peuqui. Einschätzung: Gewinn nur bei gut vorhersagbarem Denk- und Rechentext (GSM8K +32 %), bei freiem Text auf fast jeder Länge langsamer (kurz −12,5 %, 33k −15,6 %, 150k −3,1 %, 250k −8,3 %, 259 552 −10,5 %; nur nach 8 490 Token +1,9 %), dazu ohne Bildverarbeitung.

**Nachtrag 03.11. 23:15 (CET): Abschluss der Liste (Peuqui „zieh durch bis zum Schluss“): Testfix #1349 gesendet, Fork aufgeräumt, GSM8K-Client mit Präfixregel.**
- **#1349** „[Test] Expect the V2 MTP profile report on every TP rank of the last stage“ (Zweig `pr-v2-profile-report-test` 1ead96d52 = 8f62d5056 auf main 6db9c816c, Baum `1Cat-vLLM-pr-v2-profile-test`, Text `upstream-contrib/16-1cat-prs-2026-11-02/body-v2-profile-report-test.md`, Live-Text gleich, MERGEABLE). `tests/v1/worker/test_gpu_model_runner_v2.py` auf main 2 rot / 5 grün auf V100 und RTX (PCI-Reihenfolge), mit PR 7 grün; mit `test_step_profiler.py` 20 grün; pre-commit grün. Ursache: 85c71e9bf lässt den V2-Profiler absichtlich von jedem Rang berichten, der #414-Test erwartete das Gegenteil.
- **457ba3151 nicht gesendet:** 1Cats offener #1260 fügt dieselbe Zeile (`scheduler.mixed_prefill_budget = Mock()`) an derselben Stelle ein; der Test ist auf main rot (`AttributeError`). Im Fork war die Zeile tot, weil 23e34b03c drei Zeilen tiefer `MixedPrefillBudget(1, 0.0)` setzt → entfernt, `fork-main-v4` = 8fddb4892 (gepusht; `tests/v1/core/test_async_scheduler.py` 14 grün mit zwei V100 und mit zwei RTX sichtbar).
- **Neuer Befund (behoben 04.11., siehe Nachtrag 04:40):** `test_v2_pp_spec_decode_respects_pipeline_cadence` (main und Fork) scheitert, wenn nur eine Karte sichtbar ist: Er täuscht `device_count` 2 für PP=2 vor, die Laufzeit-Standardwerte (`runtime_defaults._participating_cuda_device_ids` → `is_device_capability(..., device_id=1)`) fragen dann NVML nach Gerät 1 (`IndexError` in `cuda.py`). Mit zwei sichtbaren Karten grün.
- **GSM8K-Client:** `gsm8k_reasoning_effort.json` hat statt der Namensliste `by_name_prefix` (`Qwen3.8-27B-` → xhigh) und `default` max; gegen die alte Liste für alle 31 Namen (alte Liste + llama-swap) gleich. Sicherung `gsm8k_reasoning_effort.json.vor-praefixregel-2026-11-03`. Dabei die vier ruff-Meldungen der Datei (Kontextmanager, Shebang ohne x-Bit) und ein mypy-Fehler behoben.

**Nachtrag 03.11. 23:00 (CET): DFlash2 mit FP8-Ziel auf den RTX (Punkt 2 der Freigabe „1–3“): Qualität gleich, Tempo gemischt, Produktion bleibt MTP.**
- **A/B** `ab_dflash2_fp8rtx_2026-11-03a.log` (Ordner `ab_dflash2_fp8rtx_a/`, Startkopie `ab_variant_2026-11-03d_run.sh`, Einheit `ab-dflash2-fp8rtx-2026-11-03`, 21:17–22:57), Arme T T P T P, beide aus Baum v5d. T = Testeintrag `Qwen3.8-27B-FP8-RTX-dflash2-vllm` (`~/.cache/bench-scripts/dflash2_entry_fp8rtx_2026-11-03.yaml`: Entwurf maurienne-ai Qwen3.8-27B-DFlash2-NVFP4-RTNcal, k = 7, greedy, ohne `quant_lm_head`, weil der FP8-LM-Kopf unquantisiert ist; `--language-model-only`, GMU 0,92), P = Produktion `Qwen3.8-27B-FP8-RTX-vllm` (MTP k = 3, GMU 0,95). Vorab-Quellprüfung ohne blockierende Sperre (die (7,0)-Prüfungen in `lm_head`/`sm70.py` fallen auf der RTX auf dichte Logits zurück). Gewertet T#2 + T#4 gegen P#3 + P#5:
  - Prefill 8 490 Token 5,17 / 5,18 gegen 5,55 / 5,55 s (1 643 / 1 638 gegen 1 529 / 1 531 tok/s, weniger s besser): −6,8 %.
  - Decode kurz (192 Token) 47,74 / 47,94 gegen 54,69 / 54,71 tok/s (20,9 gegen 18,3 ms/Token, mehr tok/s besser): **−12,5 %**.
  - Decode lang nach 8 490 Token 63,02 / 63,22 gegen 61,91 / 61,92 tok/s (15,9 / 15,8 gegen 16,2 ms/Token): +1,9 %.
  - GSM8K (nur T#4, siehe unten) 27/30 gegen 27/30 und 27/30, dieselben drei Fragen falsch (Index 2, 12, 16, alle `finish=length`); Decode 98,66 gegen 74,54 / 74,55 tok/s (**+32 %**), Annahme 5,02 gegen 3,30, Laufzeit 114,9 gegen 152,8 s.
  - Langkontext (tok/s aus dem Log, mehr besser; erstes Token s, weniger besser): 33k 56,2 / 56,4 gegen 66,7 / 66,7 (−15,6 %), erstes Token 21,52 / 21,55 gegen 22,93 / 22,94; 150k 41,5 / 41,6 gegen 42,9 / 42,9 (−3,1 %), 163,55 / 163,56 gegen 175,69 / 175,77; 250k 36,0 / 36,1 gegen 39,3 / 39,4 (−8,3 %), 250,92 / 251,17 gegen 270,65 / 270,80; 259 552 Token 34,7 / 34,7 gegen 38,8 / 38,7 (**−10,5 %**), 265,61 / 265,81 gegen 285,93 / 285,99 (−7,1 %). Alle Längen fehlerfrei.
  - Acht Qualitätstexte T#1 gegen P#3 byte-gleich. Speicherspitze je RTX (250-ms-Raster) 45 671 / 45 679 gegen 46 925 / 46 925 MiB, Pool 825 282 gegen 876 615 Token (GMU 0,92 gegen 0,95 und ohne Bildteil). Boot 262 / 256 gegen 269 / 258 s.
  - GSM8K von T#1 und T#2 fehlt: HTTP 400, weil der neue Name in `gsm8k_reasoning_effort.json` fehlte und der Client die GLM-Stufe „max“ schickte (Name 21:43:06 nachgetragen, T#2 scheiterte 21:42:41). Der geplante Zusatzarm T#6 entfällt: Die Entscheidung hängt am Tempo, und T#4 beantwortet jede Frage wie beide P-Arme.
- **Urteil:** Die Regel „Tempo UND Qualität mindestens gleich“ ist nicht erfüllt (Decode kurz −12,5 %, bei vollem Kontext −10,5 %); gewinnen würden Prefill, erstes Token (−7 %) und rechenlastige Antworten (GSM8K +32 %). Das Muster ist wie beim NVFP4-27B am 19.10. Produktion unverändert, Config nach der Reihe gleich der Sicherung. Ein zusätzlicher Eintrag neben MTP, wie beim NVFP4-27B seit 10.09., wäre möglich (Testeintrag liegt bereit), aber nur auf Peuquis Wunsch, weil er ohne Bildverarbeitung läuft.

**Nachtrag 03.11. 21:30 (CET): Zwei Punkte von Peuquis Freigabe „1–3“ ohne Code erledigt.**
- **AOT-Cache-Schlüssel (Nebenbefund vom Nachmittag) ist kein Fehler.** `aot_compile_hash_factors` nimmt Triton/Torch zwar nur bei `mega_aot` auf, ohne `mega_aot` enthält das AOT-Artefakt aber nur Dynamo/FX (Triton-unabhängig); die Inductor-Stücke legt `VllmBackend` unter `torch_compile_cache/<hash>` ab, und dieser Hash enthält `get_inductor_factors()` mit `CacheBase.get_system()` = `triton_key()` (Hash über Triton-Quellen und libtriton) und `torch_key()`. Gemessen: Standard-Triton gegen Wheel 2adbae8bc2 ergibt anderen System-Hash (8992189f… gegen 3731637596…) und andere Inductor-Faktoren, ein Triton-Wechsel baut also neu. Kein PR.
- **`check-layering` rot auf 1Cat main:** Ursache 1Cats eigener #1254 (b32072ac9, SM70-Diagnose `sm70_round_cost` direkt in `moe_runner.py`, 37 → 39). Die Grundlinie darf laut `docs/design/architecture/README.md` nur sinken. Den Fix (`kernel_config.attach_moe_route_recorder(...)`, Import in der KernelConfig, Test) enthält schon der offene #903 (areslp, mergebar, 03.11. aktualisiert); ein eigener PR wäre ein Duplikat (AGENTS.md). Kein PR.

**Nachtrag 03.11. 19:15 (CET): GLM-A/B mit dem korrigierten Triton-Wheel 2adbae8bc2 bestanden (Tempo, Qualität und Speicher gleich); Absturz 17:47 durch die Systemplatte dazwischen. Produktion unverändert, Release des Wheels steht aus.**
- **Absturz:** 17:47:32 hingen acht Schreibbefehle auf `sda` (UAS), Reset `success`, danach Stille; `hung_task_panic` startete den Mini 17:51 neu (Dump `/var/lib/systemd/pstore/1793724596/001/dmesg.txt`, Kopie `AIfred-Intelligence/data/handover/pstore-2026-11-03.txt`). Auswertung Temperaturen, Last und SMART im Gedächtnis (`project_boot_nvme_uas_freezes.md`): Temperaturen Alltag, Resets gehäuft bei Schreiblast, die SSD verlor bei keinem Reset den Strom, PS0 5,5 W über den 4,5 W der USB-A-Buchse. Nach dem Neustart lud der aktivierte AIfred-Dienst DeepSeek (Peuqui kümmert sich).
- **A/B** `ab_wheelfin_glm_2026-11-03a.log` (Ordner `ab_wheelfin_glm_a/`), T = GLM-Eintrag mit Wheel 2adbae8bc2 (`wheelfin_entry_glm_2026-10-31.yaml`, Baum v5d), P = Produktion. Arme T T P bis 17:46, nach dem Absturz T#4 und P#5 ab 18:27 über die neue Option `AB_FIRST_ARM=4` von `ab_variant_2026-11-02.sh` (Startkopie `ab_variant_2026-11-03z_run.sh`; die vom Absturz stehengebliebene Config vorher auf `config.yaml.vor-ab-wheelfin-glm-a-163710` zurückgesetzt, der Zustand danach liegt als `config.yaml.nach-absturz-2026-11-03-1747`). Gewertet T#2 + T#4 gegen P#3 + P#5 (T#1 = kalter Boot mit leeren Caches, zählt nicht, lieferte aber die richtigen Texte):
  - Prefill 8 687 Token 4,17 / 4,21 gegen 4,17 / 4,19 s (2 083 / 2 065 gegen 2 082 / 2 074 tok/s, weniger s besser).
  - Decode kurz 41,83 / 41,82 gegen 41,83 / 41,82 tok/s (23,9 ms/Token). Decode lang nach 8 687 Token 53,45 / 48,60 gegen 53,38 / 52,22 tok/s (Einzelwerte 44–57 tok/s, streut innerhalb der Arme so stark wie zwischen T und P).
  - GSM8K 29/30 überall, Annahme 5,4298 in allen fünf Armen, Decode 61,71 / 61,77 gegen 61,55 / 61,81 tok/s; acht Qualitätstexte T#1 gegen P#3 byte-gleich.
  - Langkontext (ms je Schritt, weniger besser): 150k 90,2 / 89,4 gegen 88,9 / 87,5; 250k 92,5 / 92,0 gegen 91,0 / 91,5; 516k 93,3 / 93,4 gegen 94,8 / 92,8; erstes Token bei 516k 244,7 / 244,3 gegen 244,4 / 244,6 s.
  - Speicher gleich: Boot-Werte (Gewichte 43,0 GiB, KV 2,35 GiB, Graphen 0,10 GiB, vor der Aufnahme 46 260 MiB) und Betrieb auf GPU 0 aufs MiB identisch (T#4 und P#5: nach dem Boot 47 213, Client 47 215, GSM8K 47 219, Langkontext 47 659 MiB); Pool 676 645 Token in allen Armen. Die gemeldeten Spitzen (T 48 139 / 47 859, P 47 660 / 47 659 MiB) unterscheiden sich nur durch das 2-s-Raster von `gpu_log.sh`: Die MoE-Umsortierung im Boot (Logzeile „expert codes re-permuted“, vLLM-Code, kein Triton) steigt in allen Armen in denselben Stufen von rund 280 MiB etwa 8 s lang an und fällt dann auf 44,8 GB; welche Stufe die Abtastung erwischt, ist Zufall. Echte Boot-Spitze GPU 0 also mindestens 48 139 MiB, auch in der Produktion (für AIfreds Kalibrierung). T#1 (kalt) einmal 48 112 MiB im ersten Langkontext durch Kompilieren und Tunen.
- **Release-Vorbereitung 03.11. abends:** Notizen `upstream-contrib/16-1cat-prs-2026-11-02/triton-release-notes-v3.6.0-sm7x.2adbae8bc2.txt` geschrieben (Zahlen gegen die Logs abgeglichen). GEMM-Zahlen mit genau diesem Wheel: `~/.cache/bench-scripts/triton-sm7x/release_2adbae8bc2/gemm-{stock,wheel}-gpu{1,0}.log` (fp16, TFLOPS, mehr besser: V100 Standard-Triton 3,9–8,7, Wheel 10,5–83,1, cuBLAS 8,2–94,4; RTX 3,8–7,5, Wheel 9,1–80,7, cuBLAS 7,7–94,4). Prüfkern für Nutzer (ohne `@triton.jit`, sonst GitHub-Erwähnung) auf beiden Karten getestet: Wheel `True`, Standard `False`. Fork-Zweig `sm7x-tensor-cores` von a89775cf52 auf 2adbae8bc2 vorgespult (ohne Force). Zwei Fehler in Doku und alten Notizen behoben: `triton.__version__` bleibt `3.6.0` (Prüfung über `importlib.metadata`), Rückweg nur mit `--reinstall` (der Bau zählt als 3.6.0).
- **Erledigt 03.11. ~20:45:** Release https://github.com/Peuqui/triton/releases/tag/v3.6.0-sm7x.2adbae8bc2 (Peuqui; Tag auf 2adbae8bc2, Anhang 186 262 223 Byte, öffentlicher Download = SHA-256 7b11b73c…, Text = Entwurf). Doku-Commit per Amend 294882b45 (Peuqui gab das Amend frei), als Vorlauf nach `fork/pr-triton-sm7x` gepusht, PR-Kopf #1282 = 294882b45. Kerntests des Testplans von #1282 auf diesem Kopf mit dem Wheel: 11 Dateien grün auf V100 und RTX (`~/.cache/bench-scripts/pr1282_wheel_tests_2026-11-03/`). PR-Text um „Update 2026-11-03 (wheel)“ ergänzt (`upstream-contrib/16-1cat-prs-2026-11-02/update3-1282.final.txt`, Gesamttext `body-1282-2026-11-03-update3.md`, Live-Kopien `live-1282-*`), Live-Text inhaltlich gleich dem Entwurf. #1286, #1347, #1348 bauen auf #1282 auf, tragen den Doku-Commit nicht. `check-layering` ist auf 1Cat main selbst rot (`moe_runner.py` Plattform 39 gegen Grundlinie 37 seit b32072ac9, main 6db9c816c), nicht aus unserem Zweig.

**Nachtrag 03.11. 04:45 (CET): PRODUKTION ALLER SIEBEN EINTRÄGE aus dem eingefrorenen Baum `1Cat-vLLM-v5d` (Zweig `prod-v5d` = ae0d76216), Tag `verified-2026-11-03-prod-v5d-all`, `fork-main-v4` auf ae0d76216 vorgespult (ohne Force).**
- **DeepSeek (A/B, `ab_fp32_dsv4_2026-11-03b.log`, T = v5d, P = v5c, gewertet T#2 + T#4 gegen P#3 + P#5):**
  - Prefill 8 921 Token 2,29 / 2,29 gegen 2,29 / 2,28 s (3 898 / 3 895 gegen 3 903 / 3 912 tok/s, weniger s besser).
  - Decode kurz 55,89 / 55,85 gegen 55,90 / 55,87 tok/s (17,9 ms/Token).
  - Erstes Token bei 486 316 Token 145,79 / 145,82 gegen 147,96 / 148,01 s; ms je Runde 69,2 / 69,4 gegen 69,0 / 69,4.
  - GSM8K 29/30 überall, Annahme 4,1033; acht Texte byte-gleich; Speicherspitzen und Pool (509 292) gleich.
  - Umgestellt 02:24 (`install_prod_entry_2026-11-03.sh`, Caches `*-dsv4-prod-v5d-2026-11-03` = Kopien der T-Arme), Kontrolle `validate_v5d_dsv4_2026-11-03.log` bestanden (8/8 byte-gleich zum T-Arm, Präfix-Cache, 486k). Rücksprung `rollback_prod_v5d_dsv4_2026-11-03.sh` (→ v5c).
- **Übrige Einträge per Kontrolllauf** (Kette `chain_v5d_rest_2026-11-03*.log`, je Eintrag `make_variant_entry_2026-10-31.sh` mit `MAKE_ENTRY_PRODUCTION=prod-v5d-2026-11-03`, Sicherung `config.yaml.vor-prod-v5d-<key>-2026-11-03`, Kontrolle `validate_v5d_<key>_2026-11-03.log`). Vergleich mit den Kontrollen auf v5b bzw. v100verify, alles mindestens gleich:
  - 27B-FP8-V100 (vorher v100verify): 8/8 byte-gleich, GSM8K 27, Prefill 6,66 gegen 6,63 s, erstes Token 259k 486,5 gegen 480,1 s (Einzellauf, Pfad unverändert).
  - 27B: Prefill 5,62 gegen 5,61 s, Decode kurz 78,02 gegen 78,11 tok/s, erstes Token 259k 284,8 gegen 288,2 s, GSM8K 29.
  - 27B-DFlash2: 5,36 gegen 5,40 s, 57,46 gegen 56,67 tok/s, 503,2 gegen 504,3 s, GSM8K 28.
  - 27B-FP8-RTX: 5,56 gegen 5,58 s, 54,76 gegen 54,67 tok/s, 286,1 gegen 290,2 s, GSM8K 27.
  - K7: 2,29 gegen 2,30 s, ms je Runde bei 302k 69,7 gegen 70,0, GSM8K 29, Annahme 4,449 gegen 4,392.
  - Abweichende Texte (neue Compile-Artefakte) von Hand gelesen, alle richtig: Zugaufgabe bei den drei 27B-Einträgen (84 km/h), Motor/Primzahl/Codefehler bei K7 (Primzahlfunktion ausgeführt: 100. Primzahl 541).
- **Rücksprungziele bleiben:** v5c (DeepSeek), v5b (GLM, 27B, 27B-DFlash2, 27B-FP8-RTX, K7), v100verify (27B-FP8-V100). Entbehrlich: v5, v5a (Gruppe `nach-v5d` von `remove_worktrees_2026-11-02.sh`).
- **PR-Runde 03.11.:** #1279 (+ 4a95e6bea Testersatzobjekte), #1280, #1282, #1286 (+ f7df3f270 Zulassungstest) neu gepusht (Archiv-Tags `archive-<zweig>-2026-11-02`), Update-Absätze live = Entwurf. Neu: #1347 (DeepSeek-Langkontext: fused Decode-Scorer, Pass 512; Boot `pr_boot_2026-11-03_p4.log`, Mikrobench `dsv4_indexer_decode_microbench_p4_2026-11-03.log`), #1348 (GLM-KDA-Tuning im Profillauf, MXFP8-LM-Kopf über QPN8; Boot `pr_boot_2026-11-03_p5.log`). Grundlage: Import-Sweep über 294 Testdateien (`stack_sweep{3,4}_2026-11-02.log`), nur die zwei behobenen Testfehler neu rot.

**Nachtrag 02.11. 17:05 (CET): PRODUKTION GLM seit 16:42 aus dem eingefrorenen Baum `1Cat-vLLM-v5d` (Zweig `prod-v5d` = ae0d76216 = prod-v5c + Prefill-Index-Scores in fp32 auf allen drei Wegen), Kontrolle bestanden, Tag `verified-2026-11-02-prod-v5d`, gepusht. DeepSeek bleibt vorerst auf v5c, A/B läuft.**
- **Gegenprobe mit Fix** (`nf_probe_fix_2026-11-02.log`, Diagnosebaum `1Cat-vLLM-nf-probe-fix` 774f80008 = Fix + Zählung): 0,000 % nicht endliche Scores auf allen fünf Stufen und allen elf Index-Schichten, über dieselben Prompts bis 516 196 Token (vorher 3,2–53,8 % je Stufe).
- **Kontrolle** `validate_v5d_glm_2026-11-02.log` (16:41–17:03): 8/8 Texte byteweise gleich zum ersten T-Arm des A/B, Robustheit 5/5, Präfix-Cache 55 296 von 62 372 Token (erstes Token 4,5 statt 29,0 s), GSM8K 29/30 bei 61,3 tok/s, Annahme 5,423; Prefill 8,7k 4,16 s (2 088 tok/s), Decode kurz 41,83 tok/s (23,9 ms/Token); 516 196 Token erstes Token 244,49 s, 95,3 ms je Runde (45,0 tok/s), Antwort gelesen, ohne Wiederholung. KV-Pool 676 645, Speicherspitzen MiB 0=48 139 1=30 746 2=47 515 3=30 502 4=30 748.
- **Eintrag:** nur `PYTHONPATH` und die drei Cache-Pfade geändert (`*-glm53-prod-v5d-2026-11-02`, Kopien der T-Arm-Caches), cmd unverändert. Sicherung `config.yaml.vor-prod-v5d-glm-2026-11-02`, Rücksprung `rollback_prod_v5d_glm_2026-11-02.sh` (→ v5b). Baum mit `_C` de5e22dc4b17, alle übrigen Bibliotheken byteweise wie v5c.
- **Fork:** Zweige `prod-v5d`, `fp32-index-scores`, `fork-mypy-fixes` (6504633fb, aa297ebdd; nicht in Produktion) gepusht. `fork-main-v4` noch nicht nachgezogen (erst nach DeepSeek).

**Nachtrag 02.11. 16:20 (CET): GLM-A/B fp32-Index-Scores BESTANDEN (`ab_fp32_glm_2026-11-02a.log`, T = `1Cat-vLLM-fp32-scores` ae0d76216, P = Referenzbau `1Cat-vLLM-v5c-rebuild` 772cbe803, beide mit Produktionsbibliotheken, T nur mit eigenem `_C` de5e22dc4b17; Arme T T P T P, gewertet T#2 + T#4 gegen P#3 + P#5). Umstellung GLM auf `1Cat-vLLM-v5d` läuft (Einheit `chain-v5d-glm-2026-11-02`), vorher Diagnose mit Fix.**
- **Kurze Prompts (unter 2 048 Token, Weg nicht berührt):** acht Texte T/P byteweise gleich, GSM8K 29/30 in allen Armen, Annahme 5,423 / 5,423 gegen 5,423 / 5,430, Speicherspitzen gleich, KV-Pool 676 645 Token.
- **Tempo (erstes Token, weniger besser):** 169 693 Token 77,34 / 77,38 gegen 77,87 / 77,83 s; 283 230 Token 130,68 / 130,75 gegen 132,17 / 132,11 s; 516 196 Token 244,01 / 244,20 gegen 248,42 / 248,32 s (−1,7 %). Prefill 8 687 Token 4,15–4,24 gegen 4,21–4,30 s. ms je Runde streuen in beiden Armen um rund 2 ms ohne Richtung (169k 88,6 / 87,5 gegen 89,2 / 88,6; 516k 95,6 / 91,7 gegen 93,9 / 91,5). Die fp32-Kachel ist also nicht teurer.
- **Qualität bei langem Kontext:** P#5 kippt bei 516 196 Token in eine Schleife („DFlash2, DFlash2, …“, 38-mal), P#3 und P#5 weichen bei 283 230 Token ab dem 9. Zeichen voneinander ab; alle T-Arme ohne Wiederholung, zusammenhängende Zusammenfassungen. Die Produktion hat damit einen sichtbaren Qualitätsschaden bei langem Kontext, den der Fix behebt.

**Nachtrag 02.11. 13:40 (CET): BESTÄTIGT — die GLM-Produktion liefert bei Prompts über 2 048 Token zu großen Teilen nicht endliche Index-Scores (fp16-Überlauf), die Schlüsselauswahl der sparse Attention ist entsprechend verfälscht. Fix gebaut, A/B folgt. DeepSeek noch ungemessen.**
- **Messung** (`pr_boot_2026-11-02_nfglm.log`, Diagnosebaum d4955bc8e = prod-v5b + Zählung, Produktionseintrag unverändert, Client + Qualität + Langkontext bis 516 196 Token; Anteil nicht endlicher Scores im kausalen Fenster, weniger ist besser): Stufe 0 (RTX, SM75-Scorer) 36,9 %, Stufe 1 (V100, cuBLAS-fp16-Kachel) 24,3 %, Stufe 2 3,2 %, Stufe 3 53,8 %, Stufe 4 (RTX) 31,0 %. Je Schicht bis 54,5 % (Schicht 3) und 70,2 % (Schicht 39), einzelne Anfragen bis 85 %. Die cuBLAS-Kachel selbst enthält +inf/−inf (Stufe 1: 115 Mrd. +inf). Gleicher Befund wie 1Cat #1327.
- **Fix-Zweig** `fp32-index-scores` (Baum `1Cat-vLLM-fp32-scores`, auf prod-v5c): d52068f23 cuBLAS-Kachel fp32 (= #1328, squibloads), ba59d1e00 Triton-Scorer fp32, ae0d76216 SM75-Scorer fp32 (nativ). Für #1280: Zweig `pr-dsv4-prefill-fp32` dff18c253. Bau mit Referenzbau von 772cbe803 (gleiches Rezept), Einheit `fp32-builds-2026-11-02`. Danach A/B GLM (NF-Zählung muss 0 werden, Texte, GSM8K, Langkontext, Prefill-Tempo der fp32-Kachel) und DeepSeek.
- **Fork-mypy:** Zweig `fork-mypy-fixes` (6504633fb Import `tp_slice_packed`, aa297ebdd MTP-Lader-Argumente), keiner der Pfade in Produktion erreichbar.

**Nachtrag 02.11. 13:20 (CET): Verdacht auf ungültige Index-Scores in der GLM-Produktion (fp16-Überlauf), Diagnose-Boot läuft; #1282 hat zwei Fehler, Korrekturen liegen lokal; Triton-Wheel gebaut und geprüft. Produktion unverändert.**
- **fp16-Überlauf:** 1Cat-Issue #1327 misst auf GLM-5.3 (V100) 20–25 % nicht endliche Index-Scores in Schicht 3 bei 2,8k Prompt, Fix #1328 (cuBLAS-Kachel in fp32, offen, squibloads). Bei uns runden drei Wege Kopfprodukte auf fp16: cuBLAS-Kachel (main, V100-Stufen von GLM), nativer SM75-Scorer (`indexer_prefill_scores_sm75.cu`, #1280, RTX-Stufen), Triton-Prefill-Scorer (#1282; main rechnete dort fp32 = Rückschritt). Normen aus den Gewichten (Agent, CPU): GLM ‖q_h‖ 42–99, Überlauf ab 12,9; DSv4 ≤ 4,2. Diagnosebaum `1Cat-vLLM-nf-probe` (Zweig `nf-probe-2026-11-02` = prod-v5b + Zählung, nie pushen), Boot `pr_boot_2026-11-02_nfglm.log`, Auswertung `nf_probe_2026-11-02.sh summary`.
- **#1282 Korrekturen (lokal, Baum `1Cat-vLLM-pr-triton-fp32`, Zweig `pr-triton-sm7x-fp32-scores`):** ebf0f603f Triton-Prefill-Scores in fp32; afda5c5ce Test `test_deepseek_v4_sm70_sparse_policy.py` (auf main grün, ab #1282 rot: Attrappe ohne `sparse_tensor_cores`). Gefunden nur über die P4-Testliste → Lücke im Prüfverfahren, jetzt Importsuche über alle Tests (333 Dateien) gegen main, Einheit `stack-sweep-2026-11-02`, Prüfzweig `stack-all-2026-11-02` (Baum `1Cat-vLLM-stack-all`, dea4a9d28 = neuer #1282-Kopf + #1286 + P5 + P4).
- **Triton-Wheel:** `triton-3.6.0+sm7x.a89775cf52`, manylinux_2_27/2_28, 178 MiB, SHA-256 f234abacf83058de7932fa1eece50d7fd422c75469df0c2554ec554b67978865, gebaut in 19:09 min (`triton_wheel_2026-11-02b.log`). Erster Bau scheiterte an C++20-Capture in `MMAv1.cpp` (clang -Werror); Fix a89775cf52 im Fork Peuqui/triton (Fast-Forward). Ausgepackt `~/.cache/triton-sm7x-wheel-a89775cf52`: `tl.dot` → MMA auf sm_70 und sm_75, Triton-Routentests grün auf V100 und RTX (`triton_wheel_check_2026-11-02/`). A/B gegen Produktion und Release stehen aus.
- **P5 (`1Cat-vLLM-pr-glm53-prefill-head`, c8882ad20, 7616a598b, e14b8e80a):** Tests auf V100/RTX × sm7x/Standard grün bis auf `test_dflash2.py` (6 Fälle, auf main identisch rot). **P4** (`1Cat-vLLM-pr-dsv4-longctx-decode`, auf ebf0f603f: c43d421ed, 81cddeb8f): grün bis auf den #1282-Testfehler oben. Platte aufgeräumt 64 → 113 G frei (`cleanup_2026-11-02.sh`).

**Nachtrag 02.11. 12:15 (CET): PR-Stapel #1279 > #1280 > #1282 > #1286 force-gepusht (Köpfe 7344bc20e, 2aa808dab, af91cddde, 53a6f0973, alle MERGEABLE, Texte mit Update-Absatz live = Entwurf); neu eröffnet #1344 Stack-Fix, #1345 V100-Verify, #1346 FA2-Pin. Produktion unverändert.**
- **Prüfung** (Logs `pr_chain_2026-11-02.log`, `pr_tests_extra_2026-11-02.log`, Ordner `pr_verify_2026-11-02/`, Gate `pr_gate_2026-11-02-*.log`): Gate je Kopf (Dateiumfang, Revert-Prüfung 0 Treffer, Autor noreply, Signed-off-by, Kennungen 0, mypy-3.10 0 Fehler, `check-layering` wortgleich main); Tests je Kopf mit V100 und RTX als Gerät 0, #1279/#1280 mit Standard-Triton, #1282/#1286 mit sm7x und Standard; dazu alle Dateien aus den Testplänen der Live-Texte. Rot nur, was auf echt gebautem main 4d57473db genauso rot ist: Runner-Test (2 Fälle) und Volta-Test M=64. `test_deepseek_v4_sm70_indexer.py` scheitert an #1280 nur mit sm7x-Triton auf V100 (Kompilierfehler), mit Standard-Triton grün; im PR-Text vermerkt.
- **Vollboots aus dem Kopf von #1286** (`pr_boot_2026-11-02_{dflash2,q27,dsv4,glm}.log`): 27B-DFlash2 mit Überlappung bis 259 552 Token fehlerfrei (erstes Token 503,85 gegen Produktion 504,25 s; ms je Runde bei langem Kontext 1–5 % über Produktion, vermutlich alte FA2-Heuristik im PR-Baum, ungemessen), 7/8 Texte gleich Produktion; 27B-MTP bis 259 552, 7/8; DeepSeek ohne DSpark bis 336 216, 8 Antworten gelesen, richtig; GLM bis 516 196, 8/8 byteweise gleich zum PR-Boot vom 28.10. Alle mit Robustheit 5/5. Erster DFlash2-Versuch scheiterte an meinem Testeintrag (`quant_lm_head` gibt es auch auf main).
- **In #1279 gefaltet:** ea2ec07f6 (`cat_ubatch_outputs` für verschachtelte DFlash-Ausgaben), Docstring ohne Modellnamen (sonst `check-layering` ubatching 0 → 1). main steht inzwischen auf 6db9c816c (#1339, #1343); alle sieben Zweige mergen sauber, nicht neu aufgesetzt.
- **Noch ohne PR (Abgleich Produktion gegen main plus PRs):** P4 Mehrzeilen-Scorer 9bc45c663 + Pass 512 772cbe803 (auf #1282), P5 KDA-Warmup 3f6bdcc1f + MXFP8-LM-Kopf 0181fdc6c (auf #1286, Handport). Triton: #1282 liefert nur Routen und Schalter, kein installierbarer Bau; Peuqui hat Wheel, A/B, Release in Peuqui/triton und PR freigegeben, offen sind Container-Image und Plattenplatz. PLE-Plattenstufe: Zeilen-Cache auf main Duplikat, Rest ohne Nutzennachweis auf main, nicht eingereicht; Zweig `pr-ple-disk-tier` (Baum `1Cat-vLLM-pr-ple-disk-tier`) liegt bereit.
- **Archiv:** Tags `archive-<zweig>-2026-11-01` im Fork; Prüfbaum `1Cat-vLLM-main-check` hat seit heute einen eigenen Bau (`_C` c19f37868dc2), vorher lud er die Bibliothek aus `1Cat-vLLM-work`.

**Nachtrag 02.11. 06:05 (CET): Nacht ohne Störung des Mini, Produktion unverändert. Der PR-Stapel #1279 > #1280 > #1282 > #1286 ist NICHT gepusht: Die Sitzung stand von 23:37:46 bis zum Cron-Neustart 05:30 vor einem Aufruf, der nie lief.**
- **Mini:** Kein Absturz, Kernel-Log 23:15–05:30 ohne NVRM, Xid, Reset oder `hung_task`. Neustart 05:30 per `/etc/cron.d/auto-reboot` (Mo/Mi/Fr **05:30**, die Angabe 04:30 in älteren Notizen ist falsch). Karten 06:00 alle 0 MiB. Nachts lief nur AIfreds Bildbeschreibung: `Qwen3VL-4B-Instruct-Q8_0-visiond` 03:00–03:03, 17 Anfragen, entladen 03:18 (TTL 900 s); im AIfred-Journal 03:02:19 eine Beschreibung bei `max_tokens` abgeschnitten (`n_frames=6`).
- **Stillstand:** Der letzte Aufruf 23:37:46 (mypy-Gegenprobe plus Spur der Volta-Route) hat kein Ergebnis im Protokoll und lief nachweislich nicht: `1Cat-vLLM-main-check` zuletzt geändert 23:35:18, `1Cat-vLLM-pr-glm53` 23:22:08, obwohl der Befehl in beide geschrieben hätte; `flash_attn_v100/` steht unversehrt im PR-Baum. Vermutlich eine Freigabe-Abfrage (`rm -rf` und `mv` in der Kette, Modus auto), nicht belegt. Drittes Mal dasselbe Muster, Gedächtnis `feedback_check_clock_before_gpu_start`.
- **Prüfung** `pr_verify_2026-11-01.log` (23:22–23:34, Baum 601c725ea auf main 4d57473db, GPU 1 und 2), Gegenprobe auf main 23:35–23:37. Bau grün (`_C` 67b418adc495). 30 Testdateien, 28 grün, 2 rot:
  - **Korrektur 06:25: kein Fehler des Stapels.** `tests/kernels/quantization/test_sm70_qpn8_block_fp8.py::test_volta_medium_prefill_keeps_original_turbomind_output[64]` ist rot im PR-Baum, aber der Vergleich „grün auf main“ war falsch: `1Cat-vLLM-main-check` hatte keine eigenen `.so` und lud die alte Bibliothek aus `1Cat-vLLM-work`. Echt gebaut (`_C` c19f37868dc2) ist main genauso rot: M=64 4 von 4, M=9 1 von 4; PR-Baum M=64 10 von 10, M=9 2 von 10; v5c 0 von 10. Zwei Prüfbäume also nie ohne eigene `.so` vergleichen. Mechanismus aus dem Quelltext: Der direkte Aufruf nutzt `legacy_policy` (`fp8_dense_tune_max_m` 16, M=64 läuft mit Standardplan), der Kern den Richtlinien-Slot (Wert 64, M=64 wird vermessen); die Abweichung sind 454 von 98 304 Elementen um höchstens 0,0078125. Warum der v5c-Bau nicht abweicht, ist nicht geklärt.
  - **Nicht vom Stapel:** `tests/v1/worker/test_gpu_model_runner_v2.py::test_sm70_v2_mtp_profile_reports_from_last_pp_stage` (2 Fälle) ist auch auf main rot.
  - **mypy-3.10:** Die 3 Fehler in `vllm/v1/attention/backends/flash_v100/runtime.py:25` sind Umgebung: ohne das unversionierte `flash_attn_v100/` 0 Fehler, auf allen vier Köpfen (06:28).
  - **`check-layering`:** rot, auf echtem main wortgleich (`moe_runner.py` 37 → 39), kommt nicht vom Stapel.
- **GitHub 06:03:** main unverändert 4d57473db, keine Reaktion auf unsere 17 offenen PRs. #1279, #1280, #1282, #1286 zeigen `CONFLICTING`, die Fork-Köpfe sind alt (lokal ce69d3ed4, 91bd3b9ab, 93ac55055, 601c725ea). Neu von 1Cat: #1338, #1339, #1340, keine Datei gemeinsam mit dem Stapel.
- **Morgen 02.11. (Peuqui ~06:10):** Force-Push-Freigabe gilt weiter, vorher volle Prüfung, AIfred von Peuqui gestoppt (Dienst 06:29 inaktiv), Karten bei mir. Die Jobs 07:05 und 07:20 entfallen damit; der erste unbeaufsichtigte Kaltstart des 500 000-Eintrags bleibt unbelegt.
- **Bestandsaufnahme Produktion minus main plus PRs:** ea2ec07f6 (`cat_ubatch_outputs` scheitert an der verschachtelten DFlash-Ausgabe) ist ein Fehler im eigenen Merkmal von #1279 und deshalb als fb6508b33 in den Stapel gefaltet. Neue Köpfe: #1279 fb6508b33, #1280 540010dd4, #1282 ecebde724, #1286 681826b42; alter zu neuem GLM-Kopf zeilengleich zum Fix.
- **Läuft:** Einheit `pr-chain-2026-11-02`, Skript `pr_chain_2026-11-02.sh`: Gate je Kopf, Bauten, Tests je Kopf mit V100 zuerst (`1,2`) und RTX zuerst (`0,3`), Vollboots DFlash2, 27B, DeepSeek, GLM aus dem PR-Baum. Die Prüfung vom 01.11. lief vermutlich nur mit V100 als Gerät 0.

**Nachtrag 01.11. 23:25 (CET): PRODUKTION DeepSeek seit 23:05 auf 500 000 Token aus `1Cat-vLLM-v5c` (`prod-v5c` 772cbe803), Kontrolle bestanden, Tag `verified-2026-11-01-prod-v5c`, gepusht, `fork-main-v4` nachgezogen. Peuquis Entscheidung 21:32: 500 000 Token mit Pass 512. Zwischenbucket 262 144 abgenommen.**
- **Kontrolle** `validate_v5c_dsv4_2026-11-01.log` (23:06–23:19, Rohdaten `validate_v5c_dsv4_2026-10-31/`): 8/8 Texte byteweise gleich zum T-Arm, Robustheit 5/5, Präfix-Cache greift (66 560 von 66 761 Token, erstes Token 0,6 statt 14,1 s), GSM8K 29/30, 69,3 tok/s, Annahme 4,103. Prefill 8,9k 2,30 s (3 880 tok/s), Decode kurz 55,89 tok/s (17,9 ms/Token), nach 8,9k 55,76 tok/s (18,0 ms/Token). 178 480 Token 62,4 ms je Runde (51,1 tok/s), 287 039 Token 68,0 ms (44,5 tok/s), 486 316 Token 69,0 ms (45,9 tok/s), erstes Token 41,2 / 73,9 / 147,8 s (2:28 min). Pool 509 292. Spitze MiB: GPU 0 39 745, V100 30 818, GPU 2 47 089. Keine Fehler im Journal, Antwort bei 486 316 Token gelesen: saubere deutsche Zusammenfassung.
- **Offen:** Coding-K7 läuft weiter auf v5b ohne Stack-Fix und Pass 512. FP8-V100 auf `1Cat-vLLM-v100verify`, dessen Commit ebenfalls in v5c steckt. DFlash2 mit FP8-Ziel nach den PRs (Peuqui fragte nach, zurückgestellt, nicht gestrichen, nie gemessen).
- **A/B** `ab_v5c500b_dsv4_2026-11-01a.log` (T = 500 000, 4220 Blöcke, Pool 509 292, Buckets `2048,4096,16384,65536,131072,262144,500000`, P = gleiche ohne 262 144; T#2 + T#4 gegen P#3 + P#5, T#1 nicht gewertet; ms je Runde, weniger besser; tok/s, mehr besser): 178 480 Token 62,3 / 62,8 gegen 68,4 / 67,9 ms (57,2 / 62,3 gegen 55,1 / 53,9 tok/s) = −8,3 %, 287 039 Token 67,9 / 68,0 gegen 67,9 / 68,1 ms (44,5 / 49,3 gegen 47,8 / 45,4 tok/s) gleich, 486 316 Token 69,2 / 69,2 gegen 68,9 / 68,8 ms (50,2 / 47,6 gegen 47,5 / 46,4 tok/s) = +0,5 %. 33k 57,6 / 57,6 gegen 57,5 / 57,7 ms. Decode kurz 55,86 / 55,88 gegen 55,89 / 55,92 tok/s (17,9 ms/Token), Prefill 8,9k 2,29 / 2,28 gegen 2,28 / 2,29 s (3 895 / 3 908 gegen 3 905 / 3 900 tok/s), erstes Token 486k 148,0 / 147,9 gegen 148,0 / 147,9 s (2:28 min). GSM8K 29/30, alle 30 Antworten gleich, Annahme 4,103. Speicherspitze V100 30 778–30 818 gegen 30 772–30 812 MiB (+6), GPU 2 47 089 gegen 47 083 MiB (+6), Graph-Capture 0,11 / 0,19 / 0,15 gegen 0,10 / 0,18 / 0,15 GiB. Frei nutzbar im Betrieb: V100 rund 1 680 MiB, GPU 2 rund 1 315 MiB.
- **Eintrag:** `--max-model-len 500000`, `--num-gpu-blocks-override 4220`, `--compilation-config` mit `runtime.dsv4_context_buckets`, Baum `1Cat-vLLM-v5c`, Caches `*-dsv4-prod-v5c-2026-11-01`. Alle 25 Bibliotheken gleich zu v5b (`_C` 44bb1007516a, FA2 802051016046). Sicherung `config.yaml.vor-prod-v5c-2026-11-01`, Rücksprung `rollback_prod_v5c_2026-11-01.sh`. Nichts sonst geändert, Coding-K7 bleibt auf v5b. AIfred liest `--max-model-len` aus dem Eintrag, keine Kalibrierung über AIfred (sie überschriebe den Eintrag).

**Nachtrag 01.11. 21:30 (CET): Kontextreihe DeepSeek durch, bis 934 854 Token fehlerfrei; Pass 512 kostet 0,3 % erstes Token; Decode hängt am Graph-Bucket, nicht am Prompt. Produktion unverändert, Peuqui entscheidet.**
- **Reihe** (`chain_e_2026-11-01.log`, 19:09–21:12, Logs `ab_{stack450k,stack589k,pass512,pass512c750k,pass512c960k}_dsv4_2026-11-01a.log`, kein Fehlstart, kein OOM; die zwei 4B-Läufe entfielen auf Peuquis Ansage). Langkontext je ein Arm, Prefill erstes Token ohne Cache (weniger besser), ms je Runde (weniger besser), tok/s (mehr besser), frei = nutzbare Kapazität minus höchster Betriebswert (mehr besser):

| `--max-model-len` / Blöcke | Pool (Token) | längster Prompt (Token) | erstes Token | ms je Runde | tok/s | frei GPU 0 (MiB) | frei V100 (MiB) | frei GPU 2 (MiB) |
|---|---|---|---|---|---|---|---|---|
| 343 000 / 3600, Stack | 349 900 | 336 216 | 89,7 s | 64,3–64,9 | 48,8–52,5 | 9 273 | 1 500 | 1 163 |
| 450 000 / 4020, Stack | 458 322 | 438 980 | 128,0 s | 67,7 | 48,7 | 8 893 | 1 100 | 701 |
| 589 000 / 4570, Stack | 599 494 | 575 978 | 186,4 s (3:06 min) | 70,9 | 44,7 | 8 373 | 598 | 181 |
| 750 000 / 5190, Stack + Pass 512 | 760 402 | 735 446 | 266,7 s (4:27 min) | 75,1 | 43,5 | 8 929 | 1 094 | 737 |
| 960 000 / 6010, Stack + Pass 512 | 971 476 | 934 854 | 388,5 s (6:29 min) | 80,7 | 43,7 | 8 403 | 628 | 211 |

- GSM8K in allen Armen 29/30 bei 69,0–69,3 tok/s, Annahme 4,103, Decode kurz 55,9 tok/s (17,9 ms/Token), Prefill 8,9k 2,29–2,30 s (3 874–3 904 tok/s). Texte 7/8 zur Kontrolle 28.10., `code_bug` wie beim Stack-Fix. Antworten bei 575 978 und 934 854 Token von Hand gelesen: sinnvolle deutsche Zusammenfassungen. Das Speichermodell traf: gerechnet 200 MiB Rest auf GPU 2 bei 589 000 bzw. 967 000 Token, gemessen 181 bei 589 000 und 211 bei 960 000.
- **Pass 512 gegen Stack-Fix** (`ab_pass512_dsv4_2026-11-01a.log`, T#2 + T#4 gegen P#3 + P#5, T#1 nicht gewertet): erstes Token 178k 41,20 / 41,20 gegen 41,11 / 41,06 s, 287k 73,53 / 73,51 gegen 73,39 / 73,38 s, 336k 89,90 / 89,97 gegen 89,72 / 89,69 s (+0,3 %). Prefill 8,9k 2,29 / 2,31 gegen 2,29 / 2,28 s (3 898 / 3 869 gegen 3 903 / 3 914 tok/s). ms je Runde 178k 63,7 / 64,2 gegen 64,4 / 64,1, 287k 64,1 / 63,8 gegen 64,4 / 64,1, 336k 64,9 / 64,9 gegen 64,9 / 64,3. Decode kurz 55,91 / 55,89 gegen 55,91 / 55,89 tok/s. GSM8K 29/30, 69,28 / 69,28 gegen 69,34 / 69,29 tok/s, alle 30 Antworten gleich. Speicherspitze V100 30 432 gegen 30 992 MiB (−560), GPU 2 46 701 gegen 47 241 MiB (−540). Zweig `dsv4-prefill-pass512` 772cbe803 (auf f1b54cf46, gepusht), Baum `1Cat-vLLM-pass512`; Kerntest 68 grün auf V100 und RTX, ruff, mypy grün, `check-layering` wie zuvor rot (nicht von hier).
- **Neuer Befund: Decode folgt dem Bucket, nicht dem Prompt.** Gleiche Prompts, je ein Arm, ms je Runde bei 178 480 / 287 039 Token: `--max-model-len` 343 000 64,2 / 64,2, 450 000 67,0 / 66,8, 589 000 69,4 / 69,5, 750 000 72,4 / 73,0, 960 000 77,3 / 77,5. Unter 131 072 Token gleich (33k 57,4–58,0 ms). Grund laut Log: Buckets `(2048, 4096, 16384, 65536, 131072, L)`, jeder Prompt über 131 072 Token läuft im Graphen der vollen Länge. Regler vorhanden: KernelConfig `dsv4_context_buckets` (`VLLM_SM70_DSV4_DECODE_CONTEXT_BUCKETS`). Zwischenbuckets sollten mittellange Prompts entlasten; Wirkung und Speicher noch ungemessen.
- **Vorschlag, wartet auf Peuqui:** (1) Pass 512 übernehmen. (2) Kurze Messung mit Zwischenbuckets, z. B. 262 144 und 524 288. (3) Wert von `--max-model-len` und Platz für die Dienste kalibriert AIfred. Erst dann gemeinsamer Baum, Kontrolle aller Modelle, Eintrag.

**Nachtrag 01.11. 19:15 (CET): GLM-Parser abgenommen; Messkette läuft (Einheit `chain-e-2026-11-01`, 19:09 bis etwa 22:00, Ablauf `chain_e_2026-11-01.sh`); die Aufteilung zwischen Kontext und Diensten wird mit AIfred kalibriert.**
- **GLM-Kontrolle bestanden** (`validate_v5b_glm_2026-11-01b.log`, 18:43–19:06, Eintrag mit `deepseek_r1`, Baum `prod-v5b`): 8/8 Texte byteweise gleich zum T-Arm, Robustheit 5/5, `enable_thinking=false` liefert `Hallo`, GSM8K 29/30, 61,8 tok/s, Annahme 5,43; Prefill 8,7k 4,24 s (2 048 tok/s), Decode kurz 41,82 tok/s (23,9 ms/Token), nach 8,7k 50,95 tok/s (20,0 ms/Token); 516 196 Token 93,0 ms je Runde, 30,6 tok/s, erstes Token 248,8 s; Pool 676 645.
- **Platz für die Dienste (Peuqui 19:05, präzisiert 19:20):** Darauf ist bei mehr Kontext zu achten, es ist aber keine feste Bedingung und kein fester Sicherheitsabstand. Die Aufteilung ermittelt die Kalibrierung mit AIfred. Bedarf laut AIfred-Intelligence 19:09, live aus `GET /engines` (MiB mit Aufschlag): Qwen3-TTS 6 536, XTTS 3 112, Parakeet fp32 3 970, int8 1 286. 4B ist kein Live-Wert: Messung 7 396 (RTX) / 7 129 (V100), mit `VLM_HEADROOM_MIB` 500 also 7 896 (RTX); die `nvidia-smi`-Spitze der Mitlast ist die bessere Zahl. Vorrang: Hauptmodell > 4B > TTS > STT. Keine Karte ist fest vorgegeben: Der Describer hat je Karte einen Eintrag, TTS und STT wählen selbst nach dem freien Speicher aus `nvidia-smi`, sonst weichen sie aus (TTS nächster Listeneintrag, STT CPU). Deshalb je Stufe die freie Menge jeder Karte auswerten.
- **Rechnung GPU 0 (nutzbar 48 404 MiB, im Betrieb mit Stack-Fix 39 131 MiB, frei 9 273 MiB):** frei bleiben rechnerisch rund 8 300 MiB bei 589 000 Token und rund 8 450 MiB bei 960 000 Token mit Pass 512. 4B mit Aufschlag (7 896 MiB) passt in beiden Fällen, Qwen3-TTS ebenfalls, einzeln. 4B zusammen mit XTTS (11 008 MiB) passt nicht, auch heute nicht (frei 8 723 MiB). V100 und RTX Stufe 4 haben für keinen Dienst Platz.
- **Schichtverschiebung `11,8,8,8,8`:** nicht verworfen. Sie legt 3,32 GiB zusätzlich auf GPU 0 und ist damit eine Frage der Kalibrierung.
- **Keine Läufe mit dem echten 4B (Peuqui 19:15):** überflüssig, aus der Kette entfernt. Geliefert wird die freie Menge je Karte je Stufe. `P_VARIANT=stack` in `ab_variant_2026-10-31.sh` vergleicht gegen den Stack-Fix statt gegen Produktion.

**Nachtrag 01.11. 18:40 (CET): Stack-Audit aller Modelle, Textänderung des Stack-Fix geklärt. Karten bei AIfred-Intelligence (Mail-Test), meine Modellläufe warten auf dessen „Karten frei“. Die Platte ist laut Peuqui nicht mehr mein Thema.**
- **Warp-Probe** (`warp_compare.py` im Sitzungs-Scratchpad, ohne Modell, 4 Seeds, gleicher Eingang gegen 4 Warps ohne `maxnreg`, V100 und RTX; Wiederholung derselben Variante bytegleich; lief 18:31:52–18:32:37 ungeplant parallel zum Boot von AIfred-Intelligence, weil sich Start und dessen Nachricht überschnitten): Register ändern nichts, 4 Warps mit `maxnreg` 255 sind bytegleich, 16 Warps ohne `maxnreg` gleich 16 Warps mit 128. Die Warp-Zahl ändert einzelne Rundungen: cr=4 mit 16 Warps 1 von 215 040 FP8-Bytes auf V100 und 2 von 215 040 auf RTX, je um genau einen Code; RoPE-Bytes unverändert; cr=128 ohne Abweichung bei 40 Token; 8 Warps bis 4 FP8-Bytes und 1 von 61 440 RoPE-Bytes. Damit ist die Textänderung Rundung und kein Verlust: Die 23/30 geänderten GSM8K-Antworten folgen aus solchen Einzelbytes über den Greedy-Weg.
- **Stack-Audit** (`~/.cache/bench-scripts/stack_audit.py`, liest `cuobjdump --dump-resource-usage` aus den Produktions-Caches; Kosten aus 1 980 MiB je 11 744 B V100 und 704 MiB je 9 088 B RTX, also rund 169 MiB je KB V100 und 78 MiB je KB RTX): Der Mechanismus ist generisch, der Treiber reserviert den größten je gestarteten Stack für alle Threads der Karte bis Prozessende. Der große Kern ist es nicht, `_fused_kv_compress_norm_rope_insert_sparse_attn` hat nur DeepSeek. Größter Stack auf V100: DSv4 und K7 11 744 B, GLM 1 416 B (Autotuner-Kandidat), 27B-FP8 1 096 B (`_topk_topp_kernel`). Auf RTX: DSv4 9 088 B, sonst höchstens 1 152 B (FA2 `flash_fwd_splitkv_kernel`) und 832 B (`_topk_topp_kernel`); GLM dazu Kandidaten von `chunk_gated_delta_rule…_h` bis 10 240 B. Graph-Capture `took` je Stufe (GiB): DSv4 0,64 / 1,76 / 1,76 / 1,76 / 0,68, mit Fix 0,10 / 0,18 / 0,18 / 0,18 / 0,15; GLM 0,10 / 0,08 / 0,08 / 0,08 / 0,12; 27B-FP8-V100 0,18 / 0,18. Bei GLM und den 27B ist also nichts Vergleichbares zu holen, rechnerisch höchstens rund 185–240 MiB je V100, unter der Schwelle von 1,5 %. Der Pool von GLM ist außerdem nicht an den V100 begrenzt.
- **RTX:** Gleicher Mechanismus, gleicher Kern, und derselbe Fix f1b54cf46 wirkt dort ohne Kartensperre: Betrieb je RTX −550 MiB (V100 −1 496 MiB). Weniger, weil ptxas auf sm_75 64 statt 32 Register gibt (9 088 statt 11 744 B) und die Karte rechnerisch weniger Thread-Plätze hat (rund 81 000 statt 177 000, aus 704 und 1 980 MiB). Nach dem Fix 1 320 B, sonst bleiben auf RTX höchstens 1 152 B (FA2) und 832 B (`_topk_topp_kernel`), rund 90 und 65 MiB. Was RTX Stufe 4 und damit die 589 000 Token begrenzt, ist kein Stack, sondern Gewichte plus Workspace. Eine Schicht zurück auf Stufe 0 (11,8,8,8,8) ergäbe rechnerisch 688 000 Token (dann begrenzt V100), kostete aber laut Messung vom 22.09. rund 7 % Prefill (11,3–11,5 gegen 12,1–12,3 s), mit dem damaligen Kernstand. Der Pass-Hebel ist deshalb der bessere nächste Schritt.
- **GLM-Autotuner:** Die 24 Varianten von `delta_h` laufen nur beim ersten Boot mit frischem Cache, danach liest `TRITON_CACHE_AUTOTUNING=1` das Ergebnis. Im Betrieb zeigt `validate_prod_v5b_glm_2026-10-31/gpu.csv` keinen Sprung von 800 MiB auf den RTX (Karte 2 bleibt bei 47 135–47 369 MiB). Ungemessen: Der erste Boot nach einem Cache-Neubau könnte diesen Stack für den ganzen Prozess tragen.
- **Reihenfolge jetzt:** (1) Nach „Karten frei“ GLM-Kontrolle. (2) DSv4-Stack-Fix mit 450 000 und 589 000 Token booten, `memory.used` gegen das Modell prüfen. (3) Bei Bestehen gemeinsamer Baum, Kontrolle aller Modelle, Eintrag mit AIfred-Intelligence. (4) Pass-Hebel. Fest im Kalender: Cron-Neustart Mo 04:30, Morgenbriefing 07:20.

**Nachtrag 01.11. 18:10 (CET): Dump gelesen; wie weit der Stack-Fix DeepSeeks Kontext trägt; Kartenläufe warten auf Peuquis Freigabe. Produktion unverändert.**
- **Dump** (`AIfred-Intelligence/data/handover/pstore-2026-11-01.txt`, nur die letzten 6:03 min vor der Panik; Auswertung AIfred-Intelligence, Kernzahlen von mir gegengeprüft): 13 Geräte-Resets, alle `success`, 0 USB-Trennungen, Panik `Attempted to kill init` 10 ms nach dem letzten `Read-error on swap-device`. Die Panik ist Folge des Plattenausfalls (Swap liegt auf sda), nicht seine Ursache. Der Auslöser um 13:17 steht nicht drin, ob Bridge oder SSD hing, ist nicht unterscheidbar. Eingegrenzt, nicht behoben. Der pstore-Ordner vom 05.07. ist leer, `tmpfiles` räumt nach 14 Tagen.
- **Neu seit 17:58 (Peuqui, `/etc/sysctl.d/90-mini-panic.conf`):** `kernel.hung_task_panic=1`, `kernel.panic=30`. Ein Prozess, der über 120 s im Zustand D hängt, löst Panik und 30 s später Neustart aus, auch bei einem Hänger im nvidia-Treiber. Endet ein Lauf mit Neustart: zuerst `/var/lib/systemd/pstore`, Dump sofort sichern (root).
- **Pool-Formel, exakt an drei Boots:** Blöcke je Anfrage = 2189 + L/256; Pool = Blöcke / Blöcke je Anfrage × L. 3600 / 343 000 → 3529 → 349 900 Token; 3500 / 307 200 → 3389 → 317 261; 3700 / 350 000 → 3557 → 364 070. Der Mittelwert 97 Token je Block täuscht, jeder weitere Block bringt 256 Token.
- **Nutzbare Kapazität** laut torch-Meldungen 32 492 MiB je V100 und 48 404 MiB je RTX, nicht die 32 768 / 49 152 aus `nvidia-smi`. Die V100 standen ohne Fix also bei 32 488 MiB praktisch bei null, die bisher genannte Reserve von 280 MiB gab es nicht. Fehlversuch 28.10. 23:36 (350 000 / 3700): OOM auf GPU 3 mit 42,25 MiB frei. Frei mit Stack-Fix bei 343 000: V100 1 500 MiB, RTX Stufe 4 1 163 MiB, RTX Stufe 0 8 799 MiB.
- **Was mit `--max-model-len` wächst:** der Workspace je Stufe. Modell gegen Messung vom 25.10. bei 307 200 Token: Schicht cr=4 851,50 MiB, cr=128 997,75 MiB, beide exakt. Das Maximum setzen die Batched-Matmul-Puffer der cr=128-Schichten (1024 Token je Pass × 64 Köpfe × (L/128 + Fenster) × 6 Byte): 3,1 KB je Token, in Stufen von 50 MiB je 16 384 Token, gemessen bei gleichem Pool 29 437 → 29 487 → 29 537 MiB. Dazu KV 0,73 KB (V100) bzw. 0,92 KB (RTX Stufe 4) je Token. Im Lauf wächst fast nichts (V100 33k → 336k +40 MiB).
- **Rechnerische Grenze mit 200 MiB Rest, ungemessen** (Token; mehr ist besser): Stack-Fix allein 589 000 (begrenzt RTX Stufe 4; V100 688 000). Dazu eine Workspace-Zeile und Pass 512: 967 000. Dazu Pass 256: Modellgrenze 1 048 576. Workspace je Stufe bei 343k / 750k / 1 048k (MiB, weniger besser): heute 1 097 / 2 334 / 3 226, Pass 512 543 / 1 158 / 1 602, Pass 256 279 / 594 / 822. Preis des kleineren Passes: laut Kernkommentar 2,19 gegen 2,45 ms (RTX, 640 Slots) und 1,92 gegen 2,20 ms (V100) für 1024er- gegen 128er-Pass; 512 ist ungemessen. Möglich wäre, den Pass nur für die breiten cr=128-Schichten zu verkleinern. Erstes Token ohne Cache, extrapoliert aus 178k und 336k (Probe 287k 73,4 gegen gemessen 73,5 s): 589k ≈ 3:13 min, 967k ≈ 6:42 min, 1 048 576 ≈ 7:36 min.
- **Zweig `dsv4-prefill-workspace-seqs`, Baum `1Cat-vLLM-ubatch-dev`, nicht committet:** `_prefill_chunk_requests` = min(8, `max_num_seqs`) für Trockenlauf und Chunk-Plan. Allein bringt das nur 26 MiB bei 343k (590 000 statt 589 000 Token), nötig wird es erst mit kleinerem Pass, sonst dominiert cr=4. `tests/models/test_deepseek_v4_sm70_routes.py` 33 grün ohne GPU, ruff, mypy grün. Commit erst nach Test mit echten Daten.
- **Offen vor dem nächsten PR:** pre-commit `check-layering` rot, `moe_runner.py` Plattform-Kopplung 37 → 39, `ubatching.py` Modell-Kopplung 0 → 1. Nicht aus dieser Änderung.
- **Textänderung des Stack-Fix, Code-Befund:** Der Kern hat drei FP32-Reduktionen über den Block (`tl.softmax`, `tl.sum` der Gewichtung, `tl.sum` für RMSNorm). Hypothese: Deren Reihenfolge hängt an der Warp-Zahl, ein anderes letztes Bit ändert `rrms`, das ändert einzelne bf16-/FP8-Rundungen. Probe ohne Modell: gleicher Eingang mit 4 und 16 Warps auf einer Karte, Bytes und ULP vergleichen; steht aus.
- **Temperatur-Tor wieder eingehängt:** `gpu_log.sh` (`gpu_orc_free`, damit jeder A/B-Arm) und `validate_prod_v5b_2026-10-31.sh`. Probe: CPU 72 °C, Systemplatte 33 °C, 15 s gewartet.
- **Nächste Schritte nach Peuquis Freigabe:** (1) Warp-Probe auf einer Karte, ohne Modell. (2) GLM-Kontrolle nachholen. (3) DSv4-Stack-Fix mit 450 000 und 589 000 Token booten, `memory.used` gegen das Modell prüfen, bis Maximum laufen lassen. (4) Bei Bestehen in gemeinsamen Baum, Kontrolle aller Modelle, Eintrag mit AIfred-Intelligence abstimmen. (5) Pass-Hebel per Kernmessung und A/B. Danach DFlash2 mit FP8-Ziel, `check-layering`, PRs.

**Nachtrag 01.11. 17:55 (CET): Absturz des Mini mitten in der GLM-Kontrolle; Stack-Fix-A/B fertig (Speicher belegt, noch nicht in Produktion); V100-Verify in Betrieb; GLM-Parser umgestellt, seine Kontrolle fehlt. Keine Kartenläufe, bis die Absturzursache klar ist.**
- **Absturz:** Das Journal endet 13:17:03, 28 s nach Start der GLM-Kontrolle (`validate_v5b_glm_2026-11-01.log`, Beginn 13:16:35, EngineCore initialisierte seit 13:16:54). Peuqui startete den Mini um 17:32 neu, er war nicht mehr erreichbar. Kernel-Dump `/var/lib/systemd/pstore/1793544078/001/dmesg.txt` (33 KB, nur root lesbar, Auswertung im Nachtrag 18:10) trägt 15:41:18 CET: Der Kernel lief also noch 2:24 h, ohne dass etwas im Journal ankam. Die Systemplatte `sda` hängt in einem USB-Gehäuse (usb 2-1, UAS). Vorlauf im selben Boot: `data cmplt err -71` auf einem Write, rund 31 s später Abort und Device-Reset, 31.10. 18:15:28–59 (während ein Boot Gewichte lud, mit `I/O error` READ Sektor 406700288), 18:36:06, 01.11. 12:33:56–12:34:28, 12:43:13 (zweimal). Auch der Boot 26.–28.10. hatte 2 Rücksetzer, die zwei Boots davor und 28.–30.10. keine. Kein NVRM/Xid/AER/Oops/MCE im Kernel-Log seit 05:00. Von AIfred-Intelligence (17:44, von mir nicht nachgeprüft): dieselbe Serie wie 05./06.07., 13.09. und 23.10. (Gopod-Gehäuse, Gedächtnis `boot-nvme-uas-freezes`); letzte Schreibspuren auf sda 13:17:15; Lesen sda zuletzt 3–9 MB/s, die Ladelast begann erst danach, und der Fehler von 12:33:56 kam bei rund 3 MB/s, hoher Durchsatz ist also keine Voraussetzung; 22,1 GiB verfügbar, kein Speichermangel; SSD laut SMART sauber (0 Media Errors, 36 °C), die Bridge hat keinen Sensor; CPU 89 °C, iGPU 70–77 °C; `kernel.panic=0`, daher blieb der Mini nach der Panik stehen. Bridge oder SSD ließen die Plattenbefehle hängen, siehe Nachtrag 18:10.
- **Stack-Fix, A/B** `ab_stack_dsv4_2026-11-01a.log` (T = f1b54cf46, Zweig `dsv4-compress-maxnreg`, Baum `1Cat-vLLM-ubatch-dev`, gepusht; 16 Warps und 128 Register für `_fused_kv_compress_norm_rope_insert_sparse_attn`; gewertet T#2 + T#4 gegen P#3 + P#5). Speicherspitze (MiB, weniger besser): V100 30 992 gegen 32 488 (−1 496), GPU 2 47 241 gegen 47 789 (−548), GPU 0 Bootspitze 39 605 gegen 39 681 (−76), im Betrieb 39 131 gegen 39 681 (−550). Prefill 8,9k 2,29 / 2,28 gegen 2,31 / 2,31 s (3 903 / 3 907 gegen 3 869 / 3 857 tok/s). Erstes Token (weniger besser) 178k 41,1 gegen 43,9 s, 287k 73,5 gegen 76,0 s, 336k 89,9 gegen 92,2 s. ms je Runde (weniger besser) 178k 64,0 / 64,4 gegen 64,4 / 64,8, 287k 64,4 / 64,2 gegen 64,8 / 64,1, 336k 64,7 / 64,7 gegen 65,1 / 65,1; tok/s dort hängen an der je Lauf schwankenden Annahme (336k 52,3 / 52,3 gegen 48,6 / 51,9). Decode kurz 55,91 tok/s (17,9 ms/Token) gegen 56,62 (17,7) = −1,3 %, nach 8,9k 54,22 / 53,61 gegen 53,05 / 53,33 tok/s (18,4 / 18,7 gegen 18,9 / 18,8 ms/Token), GSM8K-Decode 69,25 / 69,29 gegen 69,28 / 69,32 tok/s. Der kurze Decode folgt dem anderen Token-Weg (Lauf 2: 57,49 gegen 57,50 tok/s), die ms je Runde sind gleich. Pool 349 900 gleich: `--num-gpu-blocks-override 3600` hält ihn fest, und die Meldung `Available KV cache memory` sieht den frei gewordenen Speicher nicht (8,38 / 1,29 / 1,29 / 1,29 / 0,41 GiB in beiden Armen). Mehr Kontext gibt es erst mit höherem Override.
- **Stack-Fix, Qualität, Texte ändern sich:** GSM8K 29/30 in allen Armen, je Frage T#1, T#2, T#4 unter sich gleich und P#3, P#5 unter sich gleich, aber T gegen P 23 von 30 Antworten verschieden (12 285 gegen 12 445 Token, Annahme 4,103 gegen 4,118). Falsch in T Frage 12, in P Frage 2, beide im Limit von 1024 Token. Texte T#1 gegen Kontrolle 28.10. 7/8 gleich; `code_bug` 104 statt 175 Token, gelesen: gleicher Fehler erkannt, gleicher Fix, nur knapper. Der Kern rechnet also nicht bitgleich zur 4-Warp-Fassung. Warum, ist offen (Hypothese: andere Reihenfolge einer Summe je Kachel); das muss vor einer Umstellung geklärt sein.
- **Störung der Reihe:** Rücksetzer 12:33:56 fällt zeitlich auf das Warmup von T#2 (erstes Token 38,9 statt 7,1 s), 12:43:13 auf den Boot von P#3 (343 statt 246 s). Beides zählt nicht.
- **Graph-Speicher, Ursache** (`graphmem_boot_2026-11-01{,b}.log`): `took` 0,64 / 1,76 / 1,76 / 1,76 / 0,68 GiB, in PyTorch nur +42 MiB (allocated 29 557 → 29 599 MiB), der Treiberspeicher fällt 2 272 → 470 MiB, unabhängig von der Zahl der Capture-Größen. Der Treiber reserviert kartenweit den größten Kern-Stack je Thread; der Kompressions-Kern bekam mit 4 Warps auf Volta 32 Register und belegte 11,7 KB je Thread. Mit 16 Warps und 128 Registern höchstens 1 392 B, `tests/kernels/test_compressor_kv_cache.py` 32 grün, 6 übersprungen auf V100 und RTX.
- **V100-Verify in Betrieb seit 01.11. 11:27 (Peuqui: alles umstellen):** Eintrag `Qwen3.8-27B-FP8-V100-vllm` aus Baum `1Cat-vLLM-v100verify` (671babc33), Tag `verified-2026-11-01-v100-verify`, Rücksprung Sicherung `config.yaml.vor-v100verify-2026-11-01`. A/B `ab_v100verify_2026-11-01b.log` (T#2 gegen P#1, ms je Runde, weniger besser; tok/s, mehr besser): 33k 53,8 gegen 64,8 ms, 184k 75,9 gegen 126,7 (35,3 gegen 21,0), 250k 84,8 gegen 156,1 (31,6 gegen 17,2), 259k 86,4 gegen 160,3 (31,2 gegen 16,8). Decode kurz 47,26 gegen 48,17 tok/s (21,2 gegen 20,8 ms/Token) = −1,9 % in dieser Paarung, nach 8,5k 53,21 gegen 50,93 tok/s (18,8 gegen 19,7 ms/Token); Prefill 8,5k 6,64 gegen 6,69 s, erstes Token 259k 480 s gleich, Spitze 32 344 gegen 32 318 MiB, Pool 444 804 gleich, GSM8K 27/30, Texte T/P 7/8 (`zug` 741 gegen 754 Token, wie üblich). Kontrolle `validate_v100verify_fp8v100_2026-11-01.log` bestanden: Robustheit 5/5, 8/8 Texte zum T-Arm, 259k 86,0 ms.
- **GLM mit `enable_thinking=false`, Parser** (`glm_thinking_test_2026-11-01.log`, `glm_parser_test_2026-11-01.log`): Ist-Stand `glm45` lässt den Denktext samt `</think>` in `content`. `--reasoning-parser deepseek_r1` trennt in beiden Modi sauber, gleiche Tokenzahlen, Intent-Probe `TERMIN`. Template mit echtem Abschalten spart viel (Intent 5 statt 152 Token), antwortet dort aber `SONSTIGES` statt `TERMIN`, daher verworfen (eine Stichprobe). AIfred-Intelligence ist einverstanden, AIfreds `strip_thinking_blocks` fängt den alten Fall ohnehin ab (nur die Funktion geprüft). **Live-Config seit 13:16 mit `deepseek_r1`** (Sicherung `config.yaml.vor-glm-parser-2026-11-01`). Die Kontrolle lief wegen des Absturzes nicht, der Eintrag ist nach dem Parser-Wechsel nur im Testeintrag erprobt.
- **Lücke im Ablauf:** Das Temperatur-Tor `thermal_gate.sh` (seit 23.10. vor jedem Boot vorgesehen) rufen `ab_variant_2026-10-31.sh`, `validate_prod_v5b_2026-10-31.sh` und `gpu_log.sh` nicht auf, zuletzt lief es in den Reihen vom 24.10. Verhindert hätte es den Freeze nicht sicher: SMART 36 °C liegt unter der Grenze 37 °C, nur die CPU mit 89 °C über 85 °C hätte bis zu 15 min Pause erzwungen.
- **Nächste Schritte:** überholt, siehe Nachtrag 18:10.

**Nachtrag 01.11. 08:55 (CET): V100-Verify-Fix Zweig `v100-tp2-grouped-verify` 671babc33 (Baum `1Cat-vLLM-v100verify`), noch nicht in Produktion.** `ab_v100verify_2026-11-01a.log`, T#1 und T#2 gegen Kontrolle `validate_prod_v5b_fp8v100_2026-10-31.log` (ms je Runde, weniger besser; tok/s, mehr besser): 33k 53,8–54,2 gegen 65,1 ms (56 gegen 47), 184k 75,4–76,5 gegen 126,7 (35 gegen 20,9), 250k 84,7 gegen 155,8 (31,6 gegen 17,2), 259k 86,0–86,6 gegen 160,2 (31,3 gegen 16,8). Erstes Token 259k 480–481 gegen 482 s, Spitze 32 342 gegen 32 320 MiB, Pool 444 804 gleich, GSM8K 27/30. Decode kurz 45,8–47,8 tok/s, die Reihe wurde an AIfred-Intelligence übergeben (Peuqui: AIfred hat Vorrang), P#3 und T#4 fehlen noch; `chain_after_aifred_2026-11-01.sh`. Kontrolle FP8-V100 um 07:16 bestanden: Robustheit 5/5, GSM8K 27/30, bis 259 552 Token fehlerfrei, 7/8 Texte (`zug` anders formuliert, 84 km/h). „Kalibrierung“ dieses Eintrags entfällt: AIfred speichert keine Werte je Eintrag, `calibrate_vllm_checkpoint` würde den Eintrag ersetzen.

**Nachtrag 01.11. 07:00 (CET): Resteinträge auf v5b, nsys-Befunde, Fenster überzogen.**
- **Umgestellt 31.10. 22:38 (Peuqui: alles außer dem eingefrorenen Flash-Next):** `Qwen3.8-27B-FP8-RTX-vllm`, `Qwen3.8-27B-FP8-V100-vllm` (zusätzlich `block_qpn8_volta_turbomind_prefill=false`, `--max-model-len 262144`), `DeepSeek-…-Coding-K7-vllm` (bisher Stand 24.10. aus `1Cat-vLLM-work`; k = 7, 307 200, 3500 Blöcke unverändert). Caches `*-{q27fp8,dsv4k7}-prod-v5b-2026-10-31`. Rücksprung `rollback_rest_v5b_2026-10-31.sh` (Sicherung `config.yaml.vor-rest-v5b-2026-10-31`). Die K7-Caches `*-prod-2026-10-24` waren seit dem Aufräumen vom 28.10. weg.
- **T gegen P, je ein Arm, kein A/B/A/B** (ms je Runde, weniger besser; tok/s, mehr besser). FP8-RTX `ab_v5b_fp8rtx_2026-10-31a.log`: 184k 60,7 gegen 64,2 ms (43,2 gegen 41,4), 250k 68,3 gegen 72,0 (38,7 gegen 35,3), 259k 69,5 gegen 73,4 (38,0 gegen 36,2), Prefill 8,5k 5,57 gegen 5,59 s, 8/8 Texte gleich, GSM8K 27/30 beidseitig. Coding-K7 `ab_v5b_k7_2026-10-31a.log`: 178k 70,5 gegen 88,4 ms (60,2 gegen 41,4), 287k 69,9 gegen 95,1 (44,3 gegen 33,3), 303k 70,1 gegen 97,4 (47,4 gegen 30,3), Decode kurz 54,1 gegen 52,9 tok/s, Prefill gleich. K7-Texte 1/8 gleich zum Stand vom 24.10., von Hand gelesen alle inhaltlich richtig und gleichwertig; GSM8K 28 gegen 29 = Frage 12, beide im Limit von 1024 Token.
- **Kontrollen** `validate_prod_v5b_{k7,fp8rtx}_2026-10-31.log` bestanden (Robustheit 5/5, Langkontext bis Maximum, GSM8K 29 und 27). K7: 7/8 Texte gleich zum T-Arm, `prime` eine weitere korrekte Fassung. **FP8-V100: Kontrolle am 01.11. 07:16 bestanden (Nachtrag 08:55).** Versuch 1 (23:15) scheiterte beim Start an `host_reduce_open failed on rank 1: 1396 mappings; around the channel: 207c00000-400200000 ---p`, einmalig seit dem 20.10.; das Kontrollskript meldete das nicht als Fehler (repariert), die Kette lief weiter. Der nsys-Boot desselben Eintrags 23:2x lief sauber bis 222 203 Token. Versuch 2 von mir um 06:53 abgebrochen.
- **DSv4, warum −8 statt −3 ms: nicht aufgeklärt, nicht weiter verfolgt.** nsys (`~/.cache/nsys-runs/dsv4-v5b-longdecode-1031/`, Vergleich mit `dsv4-longdecode-1028`): Kernzeit ohne NCCL je Runde dev 0…4 −0,99 / −0,07 / −0,20 / −0,09 / −1,46 ms, Summe −2,8 ms, das bestätigt die Schätzung von −3 ms. Unter nsys sinkt die Runde nur von 82,7 auf 79,8 ms. Die übrigen ≈ −5 ms des untracten A/B zeigt die Aufnahme nicht; das Tracing verändert die Zeiten selbst (Runde 80 statt 64 ms), kleine Lücken 4,69 → 4,36 ms. Der Gewinn selbst ist über 7 Arme belegt.
- **V100-Decode, Befund korrigiert (nsys `~/.cache/nsys-runs/q27fp8v100-longdecode-1031/`, 222 203 Token):** Der Verify läuft NICHT ungepackt über die Skalar-Route, die Warnung `explicit fallback` stammte vom Boot. Es ist `flash_attention_decode_xqa_tc_partition_kernel_256_wide<1024,6>`, Gitter 4×2×256: Köpfe gepackt, aber jede der 4 Zeilen liest den KV-Cache selbst. 5,46 ms je Aufruf (RTX 1,29 ms), 4 403–4 438 ms von 8 408 ms Kernzeit je Karte. Der Rest-Prefill des Prompts (`flash_attention_forward_paged_d256_bm32_phase_kernel`, 17 Aufrufe je Karte, 94,6 ms je Aufruf) zählt nicht zum Decode. `sm70_grouped_fp16_fwd` („one context read serves all query rows“) bleibt der richtige Weg; gesperrt durch `query_heads=6`, Seite 832 und nativ `q.size(1) == 6`, `k.size(2) == 1`. Plan: Aufruf je KV-Kopf, Zweig `v100-tp2-grouped-verify`, Baum `1Cat-vLLM-v100verify`.
- **Fenster überzogen:** Ein Werkzeugaufruf hing unbemerkt von ≈ 23:40 bis 06:53 (vermutlich Freigabe-Abfrage), danach startete die FP8-V100-Kontrolle um 06:53:02 in AIfreds Morgenfenster und entlud das leerlaufende DeepSeek. Der Job `tägliches Gebet` war um 06:51:18 fertig. Sofort gestoppt, Karten 06:54 frei. `gpu_window_guard` in `gpu_log.sh` verweigert in `ab_variant` und `validate_prod_v5b` jetzt Starts zwischen 06:30 und 08:15.

**Nachtrag 31.10. 21:05 (CET): PRODUKTION seit 19:36 aus dem eingefrorenen Baum `1Cat-vLLM-v5b`, Zweig `prod-v5b` = 9bc45c663 (prod-v5 + Überlappungs-Fix ea2ec07f6 + Mehrzeilen-Scorer), FA2-Turing-Bibliothek 802051016046 (aus `flash-attention-sm75` Zweig `splitkv-wave-heuristic`), `_C` 44bb1007516a unverändert. Tag `verified-2026-10-31-prod-v5b`, gepusht; `fork-main-v4` per Fast-Forward nachgezogen.** Umgestellt: DeepSeek-V4-Flash-284B-A13B-MXFP4-FP8-DSpark-vllm, Qwen3.8-27B-NVFP4-vllm, Qwen3.8-27B-NVFP4-DFlash2-vllm, GLM-5.3-Flash-NVFP4-DFlash2-vllm, je nur Baum + drei Cache-Pfade `*-{dsv4,q27,q27dflash2,glm53}-prod-v5b-2026-10-31`. NICHT umgestellt: `Qwen3.8-27B-FP8-RTX-vllm`, `Qwen3.8-27B-FP8-V100-vllm` (1Cat-vLLM-v5), Flash-Next, Coding-K7. Rücksprung `rollback_prod_v5b_2026-10-31.sh` (Sicherung `config.yaml.vor-prod-v5b-2026-10-31`: GLM/DSv4/27B → v5, DFlash2 → v5a). Skripte `make_prod_v5b_`, `install_prod_v5b_entries_`, `validate_prod_v5b_`, `switch_prod_v5b_2026-10-31.sh`.
- **FA2-Pin erledigt 21:15:** Peuqui führte `fix_fa2_commit_2026-10-31.sh` aus (Commit-Nachricht korrigiert, Zweig `splitkv-wave-heuristic` = 6ab41c291 auf Peuqui/flash-attention gepusht, Baum unverändert), `fork-main-v4` = c9abb8d25 pinnt ihn. `prod-v5b` 9bc45c663 selbst bleibt eingefroren und trägt den alten Pin; die laufende Bibliothek ist dieselbe wie aus 6ab41c291 gebaut (nur die Nachricht änderte sich).
- **A/B je Eintrag** (ms je Runde, weniger besser; tok/s, mehr besser; gegen die vorher installierten Einträge). DSv4 `ab_v5b_dsv4_2026-10-31a.log`: 178k 64,4 gegen 73,3 ms, 287k 64,3 gegen 73,0 (50,2 gegen 42,5 tok/s), 336k 65,0 gegen 74,4 (52,3 gegen 43,5). 27B-MTP `ab_fa2wave_q27_2026-10-31a.log`: siehe Nachtrag 14:10. DFlash2 `ab_v5b_dflash2_2026-10-31{a,c}.log` (T#1, T#2, T#1c gegen P#3, P#2c): 33k 44,5 gegen 44,6 ms, 184k 57,1 gegen 59,1 (49,7 gegen 47,9 tok/s), 250k 63,1 gegen 66,3 (41,3 gegen 39,4), 259k 63,8 gegen 66,8 (40,1 gegen 38,1); Prefill 8,5k 5,30 gegen 5,33 s, GSM8K 28/30 und 117,3 tok/s beidseitig, 8/8 Texte T gegen P gleich. GLM `ab_v5b_glm_2026-10-31a.log` (T#2, T#4 gegen P#3, P#5): 31k 84,0 gegen 84,3 ms, 170k 88,1 gegen 88,2, 283k 90,3 gegen 90,1, 516k 94,7 gegen 94,2 = gleich innerhalb der Streuung; Decode kurz 41,8 tok/s (23,9 ms/Token) gleich, GSM8K 29/30, 8/8 Texte gleich zur Kontrolle 28.10., Pool 676 645 gleich.
- **Störung in der DSv4-Reihe:** `Qwen3VL-…-visiond-gpu0` lud 14:51 und 15:09 auf GPU 0 in T#4 und P#5 (kurzer Decode T#4 44,5 statt 57 tok/s, GSM8K 61,5 statt 69,3, Spitze GPU 0 46 821 statt 39 885 MiB; erstes Token P#5 287k 87,5 statt 75,6 s). Diese Punkte sind nicht gewertet, die ms je Runde ab 178k blieben sauber. Peuqui deaktivierte Vigilantia gegen 16:30, danach keine Fremdladung mehr.
- **Kontrollen** `validate_prod_v5b_{dsv4,q27,dflash2,glm}_2026-10-31.log` (19:36–21:01): je 8/8 Texte byteweise gleich zum T-Arm, Robustheit 5/5, Präfix-Cache greift, GSM8K 29 / 29 / 28 / 29, Langkontext bis Maximum fehlerfrei (DSv4 336 216 Token 65,0 ms, 54,3 tok/s; 27B 259 552 Token 57,9 ms, 45,3 tok/s; DFlash2 259 552 Token 63,9 ms, 40,0 tok/s; GLM 516 196 Token 93,3 ms, 35,1 tok/s), Pools unverändert. Prefill der Kontrollen 1,5–1,9 % über dem A/B, aber gleich den Kontrollen vom 28.10. (27B 5,61 gegen 5,60 s, GLM 4,30 gegen 4,25, DSv4 2,31 gegen 2,28): Eigenheit des Kontrollskripts. GLM GPU 0 zeigt je T-Boot eine einzelne Probe 48 139 statt 47 659 MiB, Betriebswert 47 399 MiB gleich.
- **Offen, GLM Denkmodus aus:** Kein Modell- und kein Kernfehler, sondern ein Widerspruch in der Software-Kette: GLMs `chat_template.jinja` kennt `enable_thinking` nicht und öffnet immer `<think>`; der Parser `glm45` (`DeepSeekV3ReasoningWithThinkingParser`) schaltet bei `enable_thinking=false` auf `IdentityReasoningParser`, also landet das Denken in `content`. „The user's request is to say only the …“ (61 Token), wortgleich am 28.10., kein Rückschritt. Unsere Probe meldet fälschlich ok, weil sie nur die Reasoning-Felder prüft. Wirkung: AIfreds Automatik-Aufgaben setzen `enable_thinking=False` (`intent_detector.py`, `context_manager.py`); `strip_thinking_blocks` greift nicht, wenn das öffnende Tag im Prompt steht. Live noch nicht nachgestellt.

**Nachtrag 31.10. 14:10 (CET): Messkette des Vormittags (Einheit `chain-2026-10-31`, 09:47–13:32), alle Reihen T T P T P, gewertet T#2 + T#4 gegen P#3 + P#5, greedy. Produktion unverändert; gemeinsamer Baum `1Cat-vLLM-v5b` (Zweig `prod-v5b` 9bc45c663 = prod-v5a + Scorer, FA2 802051016046) läuft seit 14:08 im A/B gegen DSv4, DFlash2, GLM (`chain_v5b_2026-10-31.sh`), weil GLM und DFlash2 dieselbe FA2-Bibliothek laden und der DSv4-Arm unten noch die alte hatte.**
- **27B-MTP, FA2-Split-Heuristik** (`ab_fa2wave_q27_2026-10-31a.log`, T = Dev-Baum ea2ec07f6 + FA2 802051016046, ms je Runde, weniger besser; tok/s, mehr besser): 33k 34,5 gegen 35,3 ms (89,1 gegen 87,1 tok/s), 184k 49,4 gegen 52,5 ms (55,7 gegen 52,4), 250k 57,1 gegen 60,4 ms (44,9 gegen 42,1), 259 552 Token 58,0 gegen 61,7 ms (45,3 gegen 42,6). Decode kurz 78,3 gegen 77,9 tok/s (12,8 ms/Token), nach 8,5k 80,3 gegen 79,2 tok/s (12,5 / 12,7 ms/Token), GSM8K-30-Decode 100,5 gegen 99,3 tok/s, Annahme 3,37 gegen 3,34. Prefill 8,5k 5,52 gegen 5,53 s (1 538 tok/s), erstes Token 259k 285 s gleich, Speicher 48 331 MiB je RTX und Pool 1 040 933 gleich. Texte 8/8 byteweise gleich zur Kontrolle 28.10. GSM8K 29 gegen 28 ist KEIN Qualitätsgewinn: P läuft bei Frage 2 ins Limit von 1024 Token, T endet mit 767; Frage 16 scheitert in beiden, Fragen 7 und 26 gleiches Ergebnis.
- **DSv4, Mehrzeilen-Scorer** (`ab_fscore_dsv4_2026-10-31a.log`, T = 60ee88f91 mit ALTER FA2-Bibliothek): 33k 57,8 gegen 57,8 ms, 178k 64,6 gegen 72,2 ms (−10,5 %), 287k 64,3 gegen 72,6 ms (−11,4 %), 336 216 Token 65,0 gegen 73,0 ms (−11,0 %). Das Wachstum 33k → 336k sinkt von +15,2 auf +7,2 ms. tok/s hängen hier an der je Lauf schwankenden Annahme (287k 48,6 gegen 44,0; 336k 52,2 gegen 44,5), maßgeblich sind die ms je Runde. Decode kurz 56,6 tok/s (17,7 ms/Token) gleich, Prefill 8,9k 2,30 s (≈ 3 880 tok/s) gleich, erstes Token 336k 92 s gleich, Speicher und Pool 349 900 gleich, 8/8 Texte gleich, GSM8K 29/30 in allen Armen, Annahme 4,118 gleich. Gewinn 8 ms statt der geschätzten 3 ms: der Mikrobench lief isoliert auf einer V100; nsys 28.10. zählte ≈ 11 ms wachsende Indexer-Kosten. Offen, Stufen-Vergleich per nsys folgt.
- **V100-Paar FP8, eine Gewichtskopie** (`ab_onelayout_q27fp8v100_2026-10-31a.log`, T = Eintrag + `block_qpn8_volta_turbomind_prefill=false`, gleiche 65 536): KV 15,12 gegen 3,19 GiB, Pool 393 216 gegen 83 102 Token. Erstes Token +0,4 % (64k 63,9 gegen 63,7 s), Prefill 8,5k 6,65 gegen 6,62 s, Decode gleich (64k 78,2 ms je Runde, kurz 20,9–21,4 gegen 20,9–21,1 ms/Token), GSM8K 27/30 in allen Armen, Texte 7/8 gleich, `zug` unterscheidet sich nur in zwei Leerzeilen (84 km/h). Probe `ab_onelayout262k_q27fp8v100_2026-10-31a.log` mit `--max-model-len 262144`, ein Boot, kein A/B: Pool 444 804 Token, Lauf bis 259 552 Token fehlerfrei, Spitze 32 314 MiB. **Neuer Befund:** Decode wächst auf dem V100-Paar viel stärker: 33k 64,9 ms (48,4 tok/s), 184k 127,0 (20,9), 250k 156,5 (17,1), 259k 160,8 (16,8); erstes Token 184k 280 s, 250k 452 s, 259k 481 s. Zum Vergleich RTX NVFP4 gleiche Prompts 52,5 / 60,4 / 61,7 ms und 175 / 270 / 285 s. Eintrag von AIfred-Intelligence nicht geändert, Vorschlag gesendet. Ursache laut Quelltext und Journal (noch kein nsys): `GROUPED_CONTRACTS[FP16]` verlangt `query_heads=6` und Seite 832, der native Kern `q.size(1) == 6` und `k.size(2) == 1` (`grouped-attention.cu:5085/5088`), bei TP2 sind es 12 Q-Köpfe, 2 KV-Köpfe, Seite 800; „FP16 KV grouped verifier active“ fehlt im Journal. Damit gibt es die TP4-Festlegung der Hypothese vom 29.10. doch, nur im Verify-Pfad, und sie betrifft DSv4/GLM nicht. Gedächtnis `project_v100_tp2_grouped_verifier_gate_2026-10-31`.
- **DFlash2 Live-Eintrag** (`gsm8k_dflash2_2026-10-31.log`): GSM8K 28/30, 117,2 tok/s, Annahme 5,15; damit Punkt offen aus der Nacht erledigt.
- Skripte: `make_variant_entry_2026-10-31.sh` + `ab_variant_2026-10-31.sh` (Variante, Baum, Modell als Argumente), `gpu_orc_free` in `gpu_log.sh` (jeder Arm fragt GPU-Orc). Im Klon `flash-attention-sm75` nennt die Commit-Nachricht von f1a002b noch die zu hohen Zahlen der Nacht; `git commit --amend` lehnte der Klassifizierer ab, Commit ungepusht.

**Nachtrag 31.10. 09:50 (CET): Freitagsliste, Quelltext-Befunde des Vormittags (ohne neue Messung, A/B-Kette läuft seit 09:47, Einheit `chain-2026-10-31`, Fenster bis ca. 13:45).**
- **Punkt 2, KV-Pool auf dem V100-Paar (83 102 Token):** `QPN8Fp8BlockScaledMMLinearKernel._keep_volta_turbomind_copy` (`fp8_block.py`) hält auf Volta eine zweite TurboMind-Kopie aller Gewichte, sobald `max_num_seqs × (1 + k) > 8`; der Eintrag hat 3 × 4 = 12, Boot 29.10.: 26,96 GiB je Karte, KV 3,19 GiB. Schalter ohne Code-Änderung: `kernel_config.sm70_fp8.block_qpn8_volta_turbomind_prefill=false` (M > 8 läuft dann über den FP16-Prefill mit Scratch je Aufruf). DSv4 (1 × 6) und GLM (1 × 8) sind NICHT betroffen, die Produktion verschenkt dort keinen Speicher. Test: Variante `onelayout`, letzter Teil der Kette.
- **Punkt 2, Gates `tp_size == 4` / `min_M 3920`: falsche Spur.** Sie gehören zu `TurboMindFp8LinearKernel`; der Boot wählt für das Block-FP8 `QPN8Fp8BlockScaledMMLinearKernel`, und selbst `_is_sm70_fp8_prefill_exact_dense_layer` prüft kein `tp_size`. Es gibt nichts auf TP2 zu verallgemeinern.
- **Punkt 3:** `lm_head` im offiziellen Qwen-FP8 ist `BF16` [248320, 5120], `modules_to_not_convert` nennt ihn; mit FP8-Ziel entfällt `quant_lm_head`.
- **Punkt 4, Graph-Speicher der V100-Stufen:** Boot 31.10. 06:49: RTX-Stufen 0,64 / 0,68 GiB, die drei V100-Stufen je 1,76 GiB bei weniger Schichten. Die „Schätzung“ 0,3 GiB ist auf (7,0) nur die Aktivierungsspitze (`get_sm70_cudagraph_memory_reserve`), „took“ ist die Differenz des freien Treiberspeichers über den ganzen Capture (`capture_model`), nicht nur der Pool. Ursache der 1,1 GiB offen. Die Hypothese „Logits-Matrix der V100-cuBLAS-Decode-Route“ ist WIDERLEGT: T und P der fscore-Reihe haben auf allen Stufen dieselben 0,64 / 1,76 / 1,76 / 1,76 / 0,68 GiB. Partition der Produktion `10,8,8,8,9`, die drei V100-Stufen sind gleich groß (je 27,03 GiB Modell, `driver_free` vor dem Capture 2 272 MiB).

**Nachtrag 31.10. 06:25 (CET): Freitagsliste in der Nacht 00:26–06:30 (Staffelübergabe von Mini:AIfred-Intelligence; Karten frei, Produktion unverändert prod-v5).** Details und Zahlen: Gedächtnis `project_freitagsliste_findings_2026-10-31`, Rohdaten `~/.cache/bench-scripts/ab_dflash2chunk_0{a,b,c}/`, Logs `ab_dflash2_chunk_2026-10-31{a,b,c}.log`.
- **DFlash2-„OOM“ (Punkt 1) war kein DFlash2-Fehler:** Journal 29.10. 07:26 zeigt `_allocate_kv_cache` (4,37 GiB) bei `--gpu-memory-utilization 0.98`; das Startbudget zählt die 1,24 GiB „reserved but unallocated“ des Allocators nicht mit. 0,95 trägt (Spitze 47 059 MiB von 49 152, KV-Pool 995 770 Token; 0,92: 962 962 Token, 45 327 MiB). Der Dense-Logit-Pfad (`quant_lm_head`) ist unbeteiligt.
- **Eigentlicher Fund: TP-Prefill-Überlappung stürzt mit DFlash2 ab** (Chunk 2048): `cat_ubatch_outputs` kannte nur Tupel aus Tensoren, das DFlash2-Ziel liefert `(hidden, [aux…])`. Bei `--max-num-batched-tokens 1024` greift die Überlappung nie (Mamba-Ausrichtung auf 832-Token-Attention-Blöcke kürzt die Chunks auf 832 < `tp_prefill_overlap_min_tokens` 1024), bei 2048 sind es 1664. **Fix** Zweig `dflash2-overlap-aux` ea2ec07f6 (Fork gepusht, Baum `1Cat-vLLM-ubatch-dev`; rekursiv über Tupel/Listen, `tests/v1/worker/test_prefill_overlap.py` 16 grün, ruff, mypy-3.12). Messung `ab_dflash2_chunk_2026-10-31b.log` (V, P, V, P; V = Fix + 2048 + 0,95, P = installierter Eintrag 1024 + 0,92; Prefill s, weniger besser; tok/s, mehr besser): 8,5k Token 5,3 s / 1595 tok/s gegen 8,9 s / 958 (−40 %); 32k 23,9 s / 1355 gegen 37,2 s / 870 (−36 %); 100k 112,0 s / 907 gegen 152,4 s / 666 (−26 %); Decode gleich (kurz 56,6 gegen 56,5 tok/s = 17,7 ms/Token, lang nach 8,5k 70,6 gegen 70,5 tok/s), Wiederholung innerhalb 0,5 %. Qualität `ab_dflash2_chunk_2026-10-31c.log` (V, P): 7 von 8 Texten byteweise gleich, `zug` anders formuliert ab Zeichen 1754 bei gleichem Ergebnis 84 km/h (die bekannte Abweichung dieser Frage); Langkontext ms je Runde gleich (150k 59,3 gegen 59,0; 250k 66,0 gegen 65,9; 259 552 Token 66,7 gegen 66,8), erstes Token früher (33k 24,9 gegen 38,3 s; 184k 284 gegen 354 s; 250k 473 gegen 566 s; Maximum 504 gegen 600 s, −16…−35 %). GSM8K fehlt (Client lief beim Boot in den 60-s-Zeitablauf, Skript jetzt mit Aufwärm-Anfrage). **Umgestellt 31.10. 06:31 (Peuqui):** der Eintrag `Qwen3.8-27B-NVFP4-DFlash2-vllm` läuft jetzt aus dem eingefrorenen Baum `1Cat-vLLM-v5a` (Zweig `prod-v5a` = prod-v5 + ea2ec07f6) mit `--max-num-batched-tokens 2048`, GMU weiter 0,92 (Skript `install_dflash2_entry_v5a_2026-10-31.sh`, Sicherung `config.yaml.vor-dflash2-v5a-2026-10-31`). Kontrolle am Live-Eintrag: Prefill 8,5k 5,3 s, 32k 23,9 s, Überlappung aktiv, KV-Pool 953 525 Token (vorher 962 962), VRAM nach Boot 45 603 MiB je RTX (vorher 45 327 MiB, +276 MiB).
- **27B FA2-Split-KV (Mikrobench `fa2_splitkv_microbench_2026-10-31.py`, RTX 8000, hdim 256, 2 KV-Köpfe, 6 Q-Köpfe je KV-Kopf, 832er-Seite, CUDA-Graph, ms je Aufruf, weniger besser):** Der Kern streamt ~5 GB/s je SM unabhängig von der Split-Zahl; hdim 256 auf Turing belegt 64 KB Smem = 1 CTA je SM, die Heuristik rechnet aber `num_sm * 2` und nimmt die kleinste Zahl mit 85 % der besten Wellen-Effizienz (62 Splits = 124 CTAs = volle Welle + 52). 36 Splits (= 72 CTAs, eine Welle) sind überall am schnellsten; sauberer Vergleich gegen die feste 62-Split-Zeile (`fa2wave_check_2026-10-31.log`, `query_len 4`): 236k Token 1,292 gegen 1,494 ms (−14 %), 100k 0,571 gegen 0,669 (−15 %), 33k 0,217 gegen 0,257 (−16 %); `query_len 1` −13…−17 %. KORREKTUR 31.10. 09:50: die zuerst notierten −17…−29 % verglichen mit der Zeile „heuristic“, die als erste Messung im Prozess 0,07–0,09 ms zu langsam ist (Reihenfolge-Artefakt: Ergebnisse gleich der 62-Split-Zeile, Zeit nicht; Mikrobench jetzt mit verworfener erster Messung). 37 Splits 2,18 ms (fast leere zweite Welle). Fix im Klon `flash-attention-sm75`, Zweig `splitkv-wave-heuristic` f1a002b (CTAs/SM aus dem Smem, Kosten = Wellen × Blöcke je Split, 1 % Toleranz; Host-Test ergibt 36 Splits für 33k–236k). **Bau läuft/steht aus** (`build_fa2_sm75_2026-10-31.sh`, 42 Ziele, -j4, Ergebnis nach `~/.cache/fa2-sm75-2026-10-31/`; nie parallel zu Boots; am 31.10. 06:38 wegen des 06:45-Jobs angehalten, Ninja setzt fort), danach Mikrobench gegen die neue Bibliothek und Boot-Prüfung des 27B; Erwartung 17 Aufrufe je Runde × 0,2 ms ≈ −3,4 ms je Runde bei 236k (von 60,7 ms). Noch nicht gepusht.
- **DSv4-Decode-Indexer (Mikrobench `dsv4_indexer_decode_microbench_2026-10-31.py`, Tesla V100, 6 Zeilen, 64 Köpfe, ms je Aufruf):** der fusionierte Per-Zeile-Paged-Triton-Kern (liest die Schlüssel je Zeile neu) ist nicht schneller als die cuBLAS-Route (66 048 Schlüssel 0,374 gegen 0,368 ms). Neuer Mehrzeilen-Scorer (FP8-Gather einmal, ein Tensorkern-Kern für alle Zeilen und Köpfe, FP32 behalten, Graph-Rest maskiert) Zweig `dsv4-decode-fused-scorer` 60ee88f91 (Fork gepusht, Baum `1Cat-vLLM-dsv4-scorer-dev`): 33 024 Schlüssel 0,195 → 0,104 ms, 66 048 0,368 → 0,198 (−46 %), 99 072 0,557 → 0,293, 132 096 0,747 → 0,387; Top-512-Schlüsselmengen je Zeile gleich zur cuBLAS-Route in allen Fällen. Tests `tests/kernels/test_deepseek_v4_sm70_indexer.py` 56 grün/1 übersprungen (der Graph-Rest-Test läuft zusätzlich über die fusionierte Route), ruff, mypy-3.12. Nur mit `triton_sm7x_tensor_cores` (der DSv4-Eintrag hat es); `sm70_indexer_decode_logits` hat dafür das Pflichtargument `triton_tensor_cores`. **Noch kein Boot-A/B:** Erwartung ≈ −0,15 ms × ~20 Schichten ≈ −3 ms je Runde bei 287k (von ~70 ms); Skripte bereit: `make_fscore_entry_2026-10-31.sh` (Test-Eintrag mit Cache-Kopien), `ab_fscore_2026-10-31.sh dsv4 <tag> T P T`.
- Offen aus der Liste: FP8 auf dem V100-Paar (TP2-Schnellwege; Gates in `kernels/linear/qpn/fp8.py` hängen an festen TP4-Formen, nur gelesen), DFlash2 mit FP8-Ziel, V100-CUDA-Graph-Pool bei DeepSeek/GLM, 27B-KV-Pool.
- Scheduler-Job 06:45 (Gebet), 07:05 Heizölbericht, 08:00 Öltank lädt ein großes Modell auf die Karten; mein Fenster endete davor, Karten frei übergeben.

**Nachtrag 29.10. 07:55 (CET): DeepSeek-V4-Eintrag von Mini:AIfred-Intelligence umgestellt** auf `--max-model-len 343000` und `--num-gpu-blocks-override 3600` (vorher 307 200 Token und 3500 Blöcke laut `config.yaml.vor-prod-v5-2026-10-28`; laut AIfred-Intelligence Proben bis 339k bestanden, Boot und Betrieb 29.10. 06:49 sauber; Config-Sicherungen unter `~/.config/llama-swap/backups/`, u. a. `config.yaml.vor-ds-350k-blocks3700-2026-10-28`). Code-Stand unverändert prod-v5. Von mir nicht nachgemessen.

**Nachtrag 28.10. 18:30 (CET): Woher das Decode-Wachstum bei langem Kontext kommt (nsys, prod-v5, je 128 Token nach kurzem und nach langem Prompt; `~/.cache/nsys-runs/{q27,dsv4}-longdecode-1028/`, Vergleich `nsys/kernel_diff.py` mit neuen Optionen `--skip nccl --rounds SendRecv:4`).**
- 27B (TP2 RTX, 236 584 Token): das ganze Wachstum ist EIN Kern, FA2 `flash_fwd_splitkv_kernel` (hdim 256, Kachel 64×32, 4 Warps): je Aufruf 0,013 → 1,48 ms (933 Aufrufe ≈ 17 je Runde → ≈ 25 ms je Runde; gemessen 35,3 → 60,7 ms). Gelesen werden je Aufruf ≈ 485 MB KV (2 KV-Köpfe × 256 × K/V × fp16 je Token und Rang) → ≈ 330 GB/s, etwa 49 % der 672 GB/s der RTX 8000. Hebel: Split-KV-Auslastung (Zahl der Splits / CTAs je SM bei nur 2 KV-Kopf-Blöcken), verlustfrei; Obergrenze grob −10 ms je Runde bei 250k.
- DSv4 (PP5, DSpark, 282 241 Token, 40 Runden in beiden Aufnahmen): Rechenzeit je Runde ohne NCCL-Warten +4,2…6,3 ms je Stufe. Wachsend ist der Decode-Indexer über cuBLAS (ab 131k, #1222): Score-GEMMs + `_relu_weight_headsum_kernel` ≈ +9,6 ms je Runde über alle Stufen, dazu `_dequant_gather_rows_kernel` ≈ +1,6 ms (Korrektur 02.11.: gehört zum Sparse-MLA-Decode `common/ops/sparse_decode_bmm.py`, nicht zur Indexschlüssel-Kopie) und kleinere GEMMs — zusammen ≈ das gemessene Wachstum 58 → 70 ms je Runde. Der Weg schreibt die Logits [Zeilen × 64 Köpfe, Schlüssel] und eine fp16-Kopie der Schlüssel aus; ein fusionierter Langkontext-Scorer (fp8-Schlüssel direkt, ReLU und gewichtete Kopfsumme im Register) läse nur die Schlüssel. MoE-Kerne +0,6…1,1 ms je Stufe bei gleicher Aufrufzahl = Rest-Prefill des Präfix-Treffers, kein Decode-Wachstum.
- Falle: `~/.cache/bench-scripts/nsys` zeigt auf `/mnt/speicher` (NTFS/fuseblk), dorthin schreibt nsys still nichts → Ausgabe jetzt `~/.cache/nsys-runs/`.

**Nachtrag 28.10. 16:40 (CET): Upstream-Abgleich `fork-main-v5` 40959fd24 (prod-v5 + 1Cat main 6aea01fc6) GEPRÜFT — keine neuen Fehler, alle drei Boot-Checks gleich der Produktion; DSv4-Decode-Wachstum auf 1Cat main ist weg. Produktion bleibt prod-v5 (Umstellung brächte nichts Messbares).**
- Tests `v5merge_tests_2026-10-28.sh` (108 Dateien, RTX und V100, Ergebnisse `prtests_2026-10-28/v5m-*`): alle roten Dateien mit gleichen Testnamen auf der Grundlinie `1Cat-vLLM-v4-fix` (= prod-v5) oder auf reinem main (`main-rtx`/`main-v100b` = c59b3c4cb, `v5m-base-main6aea-gpu4` = 6aea01fc6) rot; `test_sm70_fp4_mainflow.py` 168 statt 119, die 49 zusätzlichen seit 1Cat #1277 (Test-Layer ohne `top_k`), auf main ebenso. `test_scheduler.py`/`test_async_scheduler.py` brauchen zwei Karten (PP=2): mit GPU 3,4 grün 109/109 und 14/14 (`v5m-pp-2gpu`). Triton-Gruppen sm7x/Stock grün.
- Boot-Checks `ab_v6c_{dsv4,glm,q27}_2026-10-28a.log` (je ein Arm T aus `1Cat-vLLM-v5-merge`, `_C` 8cf0001b44d7): je 8/8 Antworten tokengleich zur Kontrolle `validate_prod_v5_2026-10-28.log`, GSM8K gleich (29/29/28, Annahmelänge gleich), ms je Runde bis zum Maximalkontext innerhalb 1 % (DSv4 287k 70,4 gegen 70,1 ms; GLM 516k 92,7 gegen 92,9 ms; 27B 250k 60,7 gegen 60,7 ms), Prefill gleich.
- DSv4-Decode-Wachstum auf main (Schritt 2 der Liste): der Vergleich vom 27.10. war schief (main ohne DSpark je Token-Schritt, Fork mit DSpark je Runde). Neu gemessen `dsv4_decode_growth_{M,F}_2026-10-28.log`, beide ohne DSpark, CUDA-Graph [1], Kernel-Config ohne Fork-Felder, je ein Boot (Diagnose, kein A/B): main 6aea01fc6 kurz 45,6 ms (21,9 tok/s), 33k 46,0 / 178k 46,5 / 287k 46,7 / 303k 46,8 ms (21,4–21,7 tok/s) — flach (27.10. auf main 899e9ed33: 114,7 / 197,6 / 260,0 / 268,9 ms; behoben durch die inzwischen gemergten #1263 und #1222). prod-v5 kurz 32,0 ms (31,3 tok/s), 34,6 / 38,1 / 38,3 / 38,5 ms (26,0–28,9 tok/s); der Abstand liegt in unseren noch offenen PRs. Prefill bis zum ersten Token 303k: main 238,8 s, prod-v5 ohne Triton-Routen 107,1 s.
- Probe-Baum `1Cat-vLLM-probe-main9a33` steht auf main 6aea01fc6 (gebaut mit `build_j4_run_main2_2026-10-27.sh`: auf main kennt Flash-V100 nur 7.0/7.2).
- Aufräumen: `~/.cache/bench-scripts/cleanup_2026-10-28.sh <a|b|c> [--ja]` (Worktrees entfernt der Auto-Mode-Klassifizierer nicht → Peuqui; a ≈ 75 GB, b = Mess-Caches + Probe-/Grundlinienbaum, c = alle Compile-Caches). Peuqui hat a, b, c um 16:44 ausgeführt (151 G frei); `probe-main9a33` und `v4-fix` sind damit weg.
- Cache-Neubau 16:45–17:47 (`rebuild_prod_v5_2026-10-28.log`, Kontrollskript-Kopie, alle Compile-Caches frisch): alle drei Modelle 8/8 Texte tokengleich zur Kontrolle 13:06–14:02, GSM8K gleich (GLM 29, DSv4 29, 27B 28), Robustheit 5/5, Präfix-Cache greift, Langkontext bis Maximum wie zuvor (GLM 516k 93,4 ms, DSv4 303k 70,9 ms, 27B 260k 61,3 ms je Runde).

**Nachtrag 28.10. 14:10 (CET): PRODUKTION aller drei Modelle seit 13:06 aus dem Baum `1Cat-vLLM-v5`, Zweig `prod-v5` = 89ce1e78b (= `review-fixes-2026-10-27`: prod-v4b + Fork-Fassungen aller Review-Korrekturen der 1Cat-PR-Runde, Triton-Entscheidungen (Turing behält den SM75-Indexer-Scorer, ein 1024-Token-Sparse-Durchgang auf allen Karten), Volta-Triton-MoE ab 13 Zeilen je Experte, schlanker sm_75-Bau), Tag `verified-2026-10-28-prod-v5`; `fork-main-v4` per Fast-Forward auf 89ce1e78b.**
- Bau `build_v4fix_2026-10-28.sh` im Kandidatenbaum `1Cat-vLLM-v4-fix` (7 min, `_C` 44bb1007516a, 74 × sm_70 + 4 × sm_75); Einfrieren `make_prod_v5_2026-10-28.sh` (23 Bibliotheken byte-gleich, Caches `*-{glm53,dsv4,q27}-prod-v5-2026-10-28` aus den T-Armen), Umstellung `install_prod_v5_entries_2026-10-28.sh` (je Eintrag nur Baum + drei Cache-Pfade; Sicherung `config.yaml.vor-prod-v5-2026-10-28`).
- A/B/A/B `ab_v5c_{dsv4,glm,q27}_2026-10-28a.log` (T T P T P, T#1 Kompilier-Arm): DSv4 Prefill 287k/302k T 73,2–73,4 / 78,5–78,6 s gegen P 74,0 / 79,3 s (−1 %), Decode und Schrittzeiten gleich, 8/8 Texte byte-gleich zur Produktionskontrolle, GSM8K 29/30, Annahme 4,118; GLM alles gleich innerhalb der Streuung (Schrittzeiten 31k–516k gleich; „Decode lang“ schwankt bei P selbst 49–55 tok/s), 8/8 byte-gleich, GSM8K 29/30, Annahme 5,426; 27B Decode +0,6 % (77,7 gegen 77,2 tok/s), 7/8 byte-gleich (`zug` kippt bei Zeichen 909 an einer Formulierung, Ergebnis 84 km/h gleich), GSM8K 28/30. KV-Pools gleich; V100-Stufen bei DSv4 +380…440 MiB (1024-Token-Durchgänge).
- Kontrollen `validate_prod_v5_2026-10-28.log` (13:06–14:02): alle drei 8/8 Texte byte-gleich zu den T-Armen, Robustheit 5/5, Präfix-Cache greift, GSM8K wie A/B, Langkontext bis Maximum (GLM 516 196, DSv4 302 833, 27B 259 552), kein Traceback. Die gemeldete DSv4-Spitze GPU 0 = 44 881 MiB war ein Rest des eben entladenen GLM (Protokoll startete vor dem Entladen); ab Freigabe 39 605 MiB wie v4b. Skript `validate_prod_v5_2026-10-28.sh` korrigiert (erst entladen, dann protokollieren).
- Rücksprung: `rollback_prod_v5_2026-10-28.sh` (Config zurück auf v4b-Stand). Eine Stufe weiter `rollback_prod_v4b_2026-10-27.sh`.
- 1Cat am 28.10. nachts: 17 unserer PRs gemergt (main c59b3c4cb, dann abec8ba85 mit #1284); alle offenen rebased + gepusht, Texte mit Update-Absatz, #674 nachgezogen; GLM-PR #1286 gesendet; CI-Fund: #1280 hatte DeepSeek-V4.1-Aufrufer von `attend_gathered_keys` gebrochen → behoben. Details `upstream-contrib/15-1cat-prs-2026-10-27/PLAN.md` „Stand 28.10.“.

**Nachtrag 27.10. 15:10 (CET): PRODUKTION aller drei Modelle seit 15:09 aus dem Baum `1Cat-vLLM-v4b`, Zweig `prod-v4b` = 0181fdc6c (prod-v4 + KDA-Prefill-Autotune im Profillauf 3f6bdcc1f + MXFP8-LM-Head über QPN8 0181fdc6c, beide nur GLM-Pfade), Tag `verified-2026-10-27-prod-v4b`. Vorher am Mittag: Absturz durch volle Platte (12:31–13:01), Schäden behoben.**
- Umstellung: `make_prod_v4b_2026-10-27.sh` (native Bibliotheken aus `1Cat-vLLM-v4`, 25 Dateien gleich; Cache-Kopien `*-{glm53,dsv4,q27}-prod-v4b-2026-10-27` aus dem GLM-T-Arm bzw. prod-v4), `install_prod_v4b_entries_2026-10-27.sh` (Sicherung `config.yaml.vor-prod-v4b-2026-10-27`). FEHLER des Installationsskripts: es übernahm für GLM nur Baum und Caches, nicht `--gpu-memory-utilization 0.972` und `sm70_dflash2.quant_lm_head` des gemessenen Arms → erster GLM-Boot brach im Profillauf ab („DFlash2 requires an unquantized target LM head“). Behoben mit `fix_glm_v4b_entry_2026-10-27.sh` (GLM-Befehl = gemessener Arm, Sicherung `config.yaml.vor-glm-v4b-fix-2026-10-27`).
- Kontrollen `validate_prod_v4b_2026-10-27.log`: GLM (nach Reparatur, 14:46–15:09) 8/8 Texte byteweise gleich zu `ab_glm_kdafix_b/1-T-quality.json`, GSM8K 29/30, Annahmelänge 5,43, Robustheit 5/5, Prefill 8,7k 4,25 s, Decode kurz 41,9 tok/s (23,9 ms/Token), 170k 78,03 s / 90,4 ms je Schritt, 283k 132,44 s / 89,3 ms, max 516 196 Token 249,34 s / 94,3 ms; Spitzen MiB 0=47859 1=30746 2=47515 3=30502 4=30748. DSv4 (14:09–14:23) 8/8 gleich zu `validate_prod_v4_dsv4_2026-10-27`, GSM8K 29/30, Prefill 8,7k 2,30 s, Decode kurz 56,5 tok/s (17,7 ms/Token), 178k 42,97 s / 70,0 ms, 287k 75,44 s / 70,4 ms, max 302 833 Token 79,39 s. 27B (14:23–14:45) 7/8 gleich, `zug` anders formuliert bei gleichem Rechenweg und Ergebnis (84 km/h; wie heute früh), GSM8K 28/30, Prefill 8,5k 5,63 s, Decode kurz 77,2 tok/s (12,9 ms/Token), 184k 175,64 s / 52,8 ms, max 259 552 Token 285,64 s / 61,6 ms.
- Rücksprung: `rollback_prod_v4b_2026-10-27.sh` (Config zurück auf `config.yaml.vor-prod-v4b-2026-10-27` = prod-v4; vorher prüfen, dass nur die drei Einträge abweichen). 
- sm_75-Familienbau GEPRÜFT (Peuqui „messen und fixen“): Variante `1Cat-vLLM-sm75trim` (Zweig `sm75-family-trim` c168acab6: Familie nur sm_70, sm_75 nur Skinny-MoE + drei sm_75-Quellen; `_C` sm_75-Cubins 59 → 4) gegen Produktion, 27B-A/B/A/B `ab_sm75trim_q27_2026-10-27a.log` (16:06–16:54, T P T P): Prefill 8,5k gleich (5,61–5,65 / 5,60–5,64 s), Decode kurz gemischt ±0,7 %, Schritt 33k 35,2 / 35,5 ms (−0,8 %), 184k 52,5 / 52,8 ms (−0,6 %), 250k 60,4 / 60,7–60,8 ms; erstes Token gleich; Speicher gleich; Texte 7/8 gleich (`zug` zweite bekannte Fassung). Der vermutete Verlust von ≈ 1 % bestätigt sich nicht; GSM8K der T-Arme fehlt (Namenszuordnung im Client, behoben). Vorschlag: schlanke Liste in Turing-PR und Fork, Produktion erst mit dem nächsten Bau (Hebel < 1,5 %).
- Plattenabsturz 12:31: Bau `pr-mla-codec` abgebrochen (`_moe_C` abgeschnitten, repariert und byte-gleich zu `build/`), mypy-/ruff-Cache im wo_a-Baum gelöscht, Git geprüft (79 Objekte, 4 Packs lesbar). Aragon löschte 13:01 rund 41 G Compile-Caches (Liste im Sitzungsprotokoll; Coding-K7 und Rücksprung-Caches kompilieren beim nächsten Boot neu). Danach von mir: fünf `build/`-Ordner und 45 unbenutzte Caches (24 G); 15:13–15:25 `cleanup_disk_2026-10-27.sh` (von Peuqui ausgeführt, die Sitzung darf nicht löschen): 13 überholte Arbeitsbäume entfernt (Zweige bleiben, glm53-lm-head-mxfp8 und glm53-lmhead-test vorher gepusht), `triton-sm7x/build` gelöscht, Mini8-Checkpoint und `bench-scripts/nsys` nach `/mnt/speicher` (Symlinks am alten Ort) → 109 G frei. Peuqui: nach Abschluss der Runde alle Compile-Caches einmal löschen und mit den aktiven Modellen neu bauen.

**Nachtrag 27.10. 10:10 (CET): Hebel nach der Umstellung — DSv4-Rundenwechsel-Lücke erledigt; GLM-lm_head-Prefill-Verlust war ein KDA-Autotune-Zufall, Fix im Entwicklungszweig `kda-prefill-warmup`.**
- DSv4 nsys (`nsys/dsv4-prodv4-decode-1027/`, prod-v4, 146 812 Token Kontext, Auswertung `nsys/turn_gaps.py`): Lücke letzte → erste Stufe Median 0,06 ms bei 72,25 ms Rundenabstand (24.10. vor dem Scheduler-Fix: 2,03 ms bei 78,67 ms). Nichts mehr zu holen.
- GLM nsys Prefill 8 766 Token (`nsys/glm53-{prevprod,lmhead}-prefill-1027/`, `nsys/kernel_diff.py`): der MXFP8-Kopf selbst ist schneller (fp16-GEMV 39,6 ms → QPN8 20,4 ms Kernzeit über 18 Chunks); langsamer ist `chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_inter` nur auf den RTX-Stufen: 0,25 → 1,42 ms je Aufruf (Gerät 0 48 → 268 ms, Gerät 4 30 → 169 ms) = die +0,16 s des Prefills. Laufzeit-Variante: BK 64 / 1 Warp / 3–4 Stufen statt BK 32 / 1 / 2.
- Sweep aller 24 Konfigurationen (`kda_kkt_sweep_2026-10-27.py`, CUDA-Graph, GLM-Form 64 Köpfe × 128, ms je Aufruf, weniger besser; Ausgaben aller Konfigurationen bitgleich): T = 16 RTX 0,0021–0,0035, V100 0,0030–0,0032 (reines Rauschen); T = 512 RTX 0,234 (BK32 w1 s2) bis 1,406 (BK64 w1 s3), V100 0,149 (BK32 w1 s2) bis 0,985; T = 4096 RTX 1,75 bis 11,70. Zweiter Kern `intra_sub_intra` (4 Warp-Varianten) T = 512: RTX w1 0,163 … w8 0,204, V100 w4 0,130 … w1 0,149. Ursache: Autotune-Schlüssel nur BC/BT + dtypes, GLMs KDA-Schicht kehrte im Profillauf früh zurück → die erste echte Anfrage (nach einem Boot meist kurz) tunte, Ergebnis dauerhaft im Plattencache (`TRITON_CACHE_AUTOTUNING=1`). Auch die Produktion hängt an diesem Los (je Cache-Erstellung).
- Fix 3f6bdcc1f (Zweig `kda-prefill-warmup`, Baum `1Cat-vLLM-v4-dev` = fork-main-v4 + Fix + lm_head 0181fdc6c): Profillauf ruft je Schicht einmal den echten Prefill-Pfad mit der Tokenzahl des Profillaufs (512) und den dtypes eines echten Prefills; Test `tests/models/glm5next/test_kda_prefill_warmup.py` (V100 grün). Vorhandene Caches behalten ihre Wahl. Nächster Schritt: A/B/A/B T = Fix + lm_head (frische Caches, GMU 0,972) gegen Produktion, `start_ab_glm_kdafix_2026-10-27.sh <tag>`.
- Nebenbei: GLM-MTP-Eintrag entfernt (Peuqui: GLM ist auf DFlash2 optimiert), Sicherung `config.yaml.vor-glm-mtp-entfernt-2026-10-27`. 1Cat-PR #1272 (MLA-KV-Codec) gesendet.

**Nachtrag 27.10. (CET): PRODUKTION aller drei Modelle seit 07:13 aus EINEM Baum `1Cat-vLLM-v4`, Zweig `prod-v4` = 29c31d0f2 (fork-main-v4: unsere Linie + 1Cat main 6a143197e + drei Merge-Fixes). Peuqui-Freigabe trotz DSv4-Prefill +0,5…0,9 %. Alle drei Kontrollen BESTANDEN, Tag `verified-2026-10-27-prod-v4`, Zweig und Tag gepusht.**
- GLM-Kontrolle (07:26–07:54) BESTANDEN: 8/8 Texte byteweise gleich zu `ab_v4_glm_b/1-T-quality.json` (Reihe auf 16023490c — für GLM wirkt 29c31d0f2 gleich); GSM8K 29/30, Annahmelänge 5,4252 wie alle T-Arme; Robustheit 5/5; Prefix-Cache 55 296 von 62 372; Prefill 8,7k 4,50 / 4,38 / 4,24 s (Reihe T 4,28 / 4,24 Median); Decode kurz 39,23 / 38,66 / 36,56 tok/s (Reihe T 39,21 / 38,66 / 36,55); Langkontext erstes Token s / ms je Schritt: 31k 14,76 / 86,1, 170k 78,43 / 90,7, 283k 132,91 / 91,8, 516 196 Token 249,76 / 97,9 (42,5 tok/s); Pool 645 277; Spitzen MiB 48139 / 30886 / 47787 / 30502 / 30906. Beobachtung: „Model loading“ 617–683 s (Reihe b 223–567 s, dort schon steigend) — kein Codeeinfluss erkennbar.
- 27B-Kontrolle (07:54–08:13) BESTANDEN: 7/8 Texte byteweise gleich zu `ab_v4_q27_a/1-T-quality.json`, `zug` byteweise gleich zur Produktionskontrolle vom 25.10. (`validate_q27_prod_meta_2026-10-25`; abgewichen hatte also der Kompilier-Arm T#1, beide rechnen 84 km/h); Graphen aus dem Cache geladen; GSM8K 28/30 wie die Reihe; Robustheit 5/5; Prefill 8,5k 5,63 / 5,61 / 5,59 s; Decode kurz 78,16 / 70,80 / 77,19 tok/s (Prompt 1 liegt in allen Reihen bei ≈ 70); Langkontext 33k 22,79 s / 35,5 ms, 184k 174,77 / 52,9, 250k 268,97 / 60,8, 259 552 Token 284,01 / 61,7 (42,6 tok/s); Pool 1 040 933.
- Umstellung: `make_prod_v4_2026-10-27.sh` (Zweig `prod-v4` im getesteten Baum, Cache-Kopien `*-{glm53,dsv4,q27}-prod-v4-2026-10-27` aus den Reihen `ab_v4_glm_b`, `ab_v4_dsv4_b`, `ab_v4_q27_a`), `install_prod_v4_entries_2026-10-27.sh` (je Eintrag nur PYTHONPATH-Baum + drei Cache-Pfade, trocken an einer Config-Kopie geprüft), Start `start_prod_v4_2026-10-27.sh`, Kontrolle `validate_prod_v4_2026-10-27.log` (Daten `validate_prod_v4_{dsv4,glm,q27}_2026-10-27/`). Rücksprung: `rollback_prod_v4_2026-10-27.sh` (Sicherung `config.yaml.vor-prod-v4-2026-10-27`; dann wieder GLM `1Cat-vLLM-glm53-prod-sched`, DSv4 `1Cat-vLLM-dsv4-sched`, 27B `1Cat-vLLM-q27-meta`). Nicht umgestellt: `DeepSeek-…-Coding-K7-vllm` (liest `1Cat-vLLM-work`) und `GLM-5.3-Flash-NVFP4-MTP-vllm` (Frage an Peuqui offen). Reproduzierbarkeit: Tag `verified-2026-10-27-prod-v4` + Bau `build_v4_2026-10-25.sh` (native Bibliotheken, nicht versioniert) + `link_flash_attn_v100_2026-10-26.sh` (unversioniertes Wurzelverzeichnis `flash_attn_v100/` = nur Symlinks auf `flash-attention-v100/flash_attn_v100/`; wird importiert, weil die Baumwurzel im PYTHONPATH steht).
- DSv4-Kontrolle (07:13–07:26) BESTANDEN: 8/8 Texte byteweise gleich zu `ab_v4_dsv4_b/1-T-quality.json`; GSM8K 29/30; Robustheit 5/5; Prefix-Cache 66 560 von 66 761 Token getroffen (erstes Token 14,12 → 0,65 s); Prefill 8,9k 2,31 / 2,30 / 2,32 s; Decode kurz 52,28 / 57,50 / 56,54 tok/s (Reihe T 52,31 / 57,49 / 56,58); Langkontext erstes Token s / ms je Schritt: 32,7k 7,09 / 58,1, 178k 41,48 / 70,6, 287k 74,06 / 70,9, 302 833 Token (Maximum) 79,37 / 70,6 (46,7 tok/s); Pool 317 261; Spitzen MiB 39605 / 32048 / 47609 / 32108 / 32048 wie in der Reihe.

**Nachtrag 26.10. 22:45 (CET): `fork-main-v4` DeepSeek-V4 — dritter Merge-Fehler (SWA-KV still im Ausweichpfad) gefunden und an einer Stelle behoben (29c31d0f2, gepusht); A/B/A/B danach: Decode je Schritt −3,6…4,5 % (schneller), GSM8K +5,3 %, Prefill +0,5…0,9 % (langsamer, über der P-Streuung), Qualität von Hand gleichwertig (2/8 byteweise gleich). Umstellung offen (Entscheidung Peuqui wegen des kleinen Prefill-Minus).**
- Abgebrochene Reihe a (`ab_v4_dsv4_2026-10-26a.log`, 20:11–20:24, Stand 16023490c): T#1 Decode kurz 46,6 / 47,5 / 49,4 tok/s gegen 55,7 / 54,8 / 54,7 der Produktion vom 25.10. (−13…15 %), „Decode nach 14k“ 35,9 statt 55,6; im Journal nur bei v4 „SM70 sparse decode: paged fallback because requires device-local packed FP8 cache with contiguous block bytes“ (`deepseek_v4/common/ops/sparse_decode_bmm.py`, verlangt 584-Byte-Zeilen). Ursache: auch die DSv4-SWA-Spezifikation (`v1/attention/backends/mla/sparse_swa.py`) nennt `cache_dtype_str="fp8_ds_mla"` ohne `kv_quant_mode` → `layout_cache_dtype` „auto“ → Form 512 statt 584; wegen der auf 576 Byte gepolsterten Seite lief die Umformung ohne Fehler über `as_strided`. Abbruch per `stop_ab_v4_2026-10-26.sh` (Config = Sicherung). Werkzeug zum Finden: `route_lines_diff.py` (Routen-/Policy-Zeilen zweier Boot-Journale).
- Fix 29c31d0f2: `MLAAttentionSpec` und `SlidingWindowMLASpec` leiten `kv_quant_mode` in `__post_init__` aus `cache_dtype_str` ab und lehnen einen widersprechenden Modus ab (`_bind_cache_dtype_codec`, eine Stelle statt jeder Bau-Stelle); die Einzelkorrekturen aus 16023490c sind wieder entfernt. Nebenbei: 1Cats padding-bewusstes `copy_with_new_block_size` von `KVCacheSpec` nach `AttentionSpec` verschoben (nur dort gibt es `page_size_padded`/`real_page_size_bytes`; auf 1Cat main mypy-rot, bei anderen Unterklassen AttributeError). Tests: `test_kv_cache_interface.py` 15 (neu: GLM fp8, DSv4 komprimiert und SWA tragen ihren Codec auch nach `copy_with_new_block_size`; Widerspruch wird abgelehnt), `test_glm5_kv_cache_layout.py` 4, `test_kv_cache_utils.py` 71, `test_qwen4_exp.py` 3, Runner-V2 7, `test_sm70_sparse.py` V100 12 passed; ruff, mypy-3.12 sauber. GLM- und 27B-Abnahme bleiben gültig (GLM: abgeleiteter Modus = vorher explizit gesetzter; 27B ohne MLA).
- Reihe b (`ab_v4_dsv4_2026-10-26b.log`, Daten `ab_v4_dsv4_b/`, T P T P T, 21:46–22:39; T = 29c31d0f2 mit frischen Caches `*-dsv4-v4b-2026-10-26`, T#1 Kompilier-Arm; P = Produktion f4faec141). Kein „paged fallback“ in einem Arm. Weniger ist besser bei s/ms, mehr bei tok/s:
  - Prefill 8,7k s: T 2,29 / 2,30, P 2,28 / 2,28 (+0,7 %). Erstes Token 32,7k: T 7,11 / 7,12, P 7,05 / 7,07; 178k: T 41,36 / 41,33, P 41,07 / 41,02 (+0,7 %); 287k: T 73,98 / 73,92, P 73,58 / 73,59 (+0,5 %). (T#1: 42,96 / 75,43 — Kompilier-Arm.)
  - ms je Schritt (32,7k / 178k / 287k): T 57,7 / 70,2 / 70,2 und 57,9 / 70,1 / 70,6, P 60,4 / 72,8 / 72,8 und 60,5 / 73,0 / 73,0 (−3,6…4,5 %).
  - GSM8K-30: 29/30 überall; tok/s T 69,23 / 69,27, P 65,68 / 65,90 (+5,3 %); Annahme T 4,1182, P 4,0817 (+0,9 %) → überwiegend schnellere Schritte. Decode kurz je Prompt T 52,31 / 57,49 / 56,58, P 55,67 / 54,74 / 54,65 (Mittel +0,8 %, Prompt 0 anderer Text).
  - Pool 317 261 überall; Spitzen MiB T 39605…39885 / 32048 / 47609 / 32108 / 32048, P 39605…39885 / 32060 / 47623 / 32120 / 32060.
- Qualität T#1 gegen `validate_dsv4_prod_sched_2026-10-25`: `zug`, `english` byteweise gleich; motor, prime, kuanda, logik, code_bug, summary weichen in der Wortwahl ab (DSv4 antwortet hier ohne Denkteil, erste Abweichung teils nach 25–31 Zeichen). Von Hand: Logik richtig, Code-Fehler `+ 1` mit Beispiel, Primzahlfunktion korrekt, Motor/Zusammenfassung gleichwertig; Kuanda zurückgewiesen ohne Erfindung, nennt aber anders als die Produktion Kenneth Kaunda nicht von sich aus (nach Regel bestanden, etwas weniger hilfreich).
- Herkunft der Textabweichungen (GLM und DSv4, nicht beim 27B): nur in v4-Journalen „SM70 DeepSeek V4 mHC FP32 staging decode path enabled“ und drei „SM70 GLM mHC Triton … path enabled“ — 1Cat main bringt neue mHC-Rechenpfade mit; das 27B hat kein mHC und bleibt fast byteweise gleich. Vermutlich auch Quelle des DSv4-Decode-Gewinns.
- Entscheidung offen: DSv4 auf v4 ist im Decode klar schneller, im Prefill um 0,5–0,9 % langsamer — die Regel „Tempo mindestens gleich“ ist streng genommen nicht erfüllt. Empfehlung: umstellen (Gesamtgewinn), Prefill-Minus dokumentieren und später den mHC-Prefill-Pfad prüfen.

**Nachtrag 26.10. 20:15 (CET): `fork-main-v4` 27B-A/B/A/B BESTANDEN — Tempo gleich, Texte 7/8 byteweise gleich + 1 gleichwertig, GSM8K 28/30 wie die Produktion.**
- Reihe `ab_v4_q27_2026-10-26a.log` (Daten `ab_v4_q27_a/`, T P T P T, 19:05–20:11, TP2 auf PCI 0/2; T = `1Cat-vLLM-v4` 16023490c, frische Caches; P = Produktion 806b1b2ee). Prefill 8,7k s: T 5,60 / 5,61 (T#1 5,61), P 5,60 / 5,60. Decode kurz tok/s: T 77,23 / 77,22, P 77,11 / 77,13. Langkontext (erstes Token s / ms je Schritt; 33k, 184k, 250k): T 35,5 · 175,30 / 52,7 · 270,05 / 60,6 und 35,4 · 175,32 / 52,8 · 269,92 / 60,6; P 35,4 · 175,24 / 52,7 · 269,93 / 60,5 und 35,4 · 175,23 / 52,6 · 270,06 / 60,5. Pool T 1 040 933, P 1 038 640 Token.
- GSM8K-30: T 28 / 28 (T#1 Kompilier-Arm 30), P 28 / 28; tok/s T 98,42 / 98,40, P 98,81 / 98,80 (−0,4 %): andere Texte, 11 053 statt 10 804 Token, Annahmelänge 3,3336 statt 3,3538 (−0,6 %) — kein langsamerer Schritt. Die zwei Zusatztreffer von T#1 hängen an der 1024-Token-Grenze (Aufgabe 2: 767 Token statt Abbruch, Aufgabe 16: Ergebnis vor dem Abbruch genannt).
- Qualität T#1 gegen `validate_q27_prod_meta_2026-10-25`: 7/8 byteweise gleich; `zug` weicht bei Zeichen 1754 von 1931 ab, von Hand gelesen richtig (287 km in 3 h 25 min = 84 km/h, „3444 ÷ 41 = 84“ statt „≈ 83,999 … exakt 84“). Beobachtung: beim 27B bleiben die Texte trotz frischem Compile fast gleich — die vielen GLM-Abweichungen kommen daher eher aus Kernänderungen auf GLM-Pfaden. Annahme in beiden Modellen auf v4 leicht niedriger (GLM −0,65 %, 27B −0,6 %), bei zwei Fällen nicht von Textzufall zu trennen.

**Nachtrag 26.10. 19:10 (CET): `fork-main-v4` GLM-A/B/A/B BESTANDEN — Tempo gleich (Prefill 8,7k/170k/283k und ms je Schritt), Qualität von Hand gleichwertig (8/8 richtig, 2/8 byteweise gleich), GSM8K 29/30 in allen Armen. Noch nicht umgestellt (Plan: alle drei Modelle gemeinsam auf einen eingefrorenen v4-Baum nach 27B- und DSv4-Abnahme).**
- Reihe `ab_v4_glm_2026-10-26b.log` (Daten `ab_v4_glm_b/`, T P T P T, 17:34–19:04; T = `1Cat-vLLM-v4` 16023490c mit frischen Caches, T#1 kompiliert und zählt nur für die Texte; P = Produktion 31d73aefa). Weniger ist besser bei s/ms, mehr bei tok/s.
- Prefill 8,7k s (Median aus 3): T 4,28 / 4,24, P 4,31 / 4,24 (T#1 4,42 = Kompilier-Arm). Erstes Token 170k s: T 78,35 / 78,34 (T#1 78,45), P 78,52 / 78,33; 283k: T 133,22 / 133,27 (T#1 133,17), P 133,12 / 133,20. ms je Schritt (31k/170k/283k): T 85,9/92,2/91,3 und 85,3/88,5/91,3, P 88,1/91,3/90,9 und 85,3/90,9/92,8.
- Decode kurz: die drei Einzelprompts sind je Boot exakt reproduzierbar; T 39,21 / 38,66 / 36,55, P 41,19 / 36,85 / 36,59 tok/s → Mittel 38,14 gegen 38,21 (gleich). Die Zusammenfassungszeile (mittlerer Prompt) zeigt T +4,9 % — das ist ein anderer Text mit anderer Annahme, kein Tempogewinn.
- GSM8K-30: 29/30 in allen fünf Armen; Annahmelänge T 5,4252 (alle drei T-Arme gleich), P 5,4608 (−0,65 %, andere Texte); tok/s T 60,29 / 60,52, P 60,52 / 60,88 (−0,5 %). Pool 645 277 in allen Armen; Spitzen `memory.used` MiB gleich (T 47859…47991 / 30406…30628 / 47877 / 30502 / 30446, P 47859 / 30406 / 47877 / 30502 / 30520).
- Qualität (T#1, frische Caches) gegen `validate_glm_prod_sched_2026-10-25`: `zug` und `summary` byteweise gleich; motor, prime, kuanda, logik, code_bug, english weichen an Wortwahl-Gleichständen ab (erste Abweichung nach 160–1110 Zeichen). Von Hand gelesen: Logik richtig (David jüngster, Ben zweitältester), Kuanda zurückgewiesen mit korrekten Kaunda-Daten, Code-Fehler `+ 1` richtig mit Beispiel und Leere-Liste-Hinweis, Motor (vier Takte, Pleuel/Kurbelwelle, Schwungrad, zwei Umdrehungen) und Englisch (drei Sätze, Rayleigh) richtig, prime endet wie die Referenz an 1500 Token im Denkteil. Ursache der Abweichungen nicht getrennt (frischer Compile-Artefaktsatz und/oder Kernänderungen aus 1Cat main).

**Nachtrag 26.10. 17:40 (CET): `fork-main-v4`-Abnahme begonnen — erster GLM-Boot scheiterte an einem zweiten Merge-Fehler (KV-Cache-Form), behoben in 16023490c, gepusht. Noch kein erfolgreicher Modell-Boot auf v4.**
- Vorbereitung: Wurzelverzeichnis `flash_attn_v100/` im v4-Baum fehlte (ein Boot hätte still die Flash-V100 der Produktion geladen) → Symlinks wie in den Produktionsbäumen (`link_flash_attn_v100_2026-10-26.sh`), Import zeigt in den v4-Baum; `flash_attn_v100_cuda` hat sm_70 + sm_75. Quellprüfung nur der vom Merge hinzugefügten Zeilen (`scan_arch_gates_diff.sh … 8b5d70d83 fork-main-v4`): 7 Treffer, keiner sperrt GLM/DSv4/27B (Thread-Wertprüfung; 256 Threads nur auf 7.0, RTX behält 128; GGUF; Flash-Next). Testeinträge `v4_entry_{glm,dsv4,q27}_2026-10-26.yaml` = Produktionseintrag mit eigenem Namen, Baum `1Cat-vLLM-v4`, frischen Caches `*-v4-2026-10-26` (maschinell verglichen: `compare_entry_2026-10-26.py`); gemeinsames A/B-Skript `ab_v4_2026-10-26.sh <glm|dsv4|q27> <tag> <Arme>` (Kurztest, GSM8K-30, Langkontext je Arm; Texte im ersten T-Arm gegen die Produktionskontrolle), Starter `start_ab_v4_2026-10-26.sh`.
- Fehler (Reihe `ab_v4_glm_2026-10-26a.log`, 15:42–15:52, alle fünf Stufen): `RuntimeError: shape '[20736, 64, 512]' is invalid for input of size 690094080` in `attn_utils._reshape_kv_cache`. Ursache: 1Cat main formt jeden KV-Tensor jetzt mit der Backend-Form für `AttentionSpec.layout_cache_dtype(cache_dtype)`; das fällt auf „auto“ zurück, wenn der `kv_quant_mode` der Spezifikation nicht zum konfigurierten Typ passt. `MLAAttention.get_kv_cache_spec` und die komprimierte DSv4-Attention-Spezifikation setzten `cache_dtype_str`, ließen `kv_quant_mode` aber auf NONE → `GLM5_SM70_SPARSE` lieferte die 16-Bit-Form 512 statt der FP8-Ablage 520 Byte je Token (DSv4 wäre mit `fp8_ds_mla` genauso betroffen gewesen). Fix 16023490c: beide Spezifikationen setzen `kv_quant_mode=get_kv_quant_mode(<cache dtype>)` wie `platforms/interface.py`; für FP8-Caches gibt `layout_cache_dtype` damit wieder den konfigurierten Typ zurück (Verhalten wie vor dem Merge), sonst keine Wirkung. Test `tests/models/glm5next/test_sm70_sparse.py` (Vertragstest prüft jetzt auch die Form für den deklarierten Codec) V100 12 passed, RTX 7 passed + 5 übersprungen; `test_glm5_kv_cache_layout.py` 4, `test_kv_cache_interface.py` 11, `test_kv_cache_utils.py` 71 passed; ruff, mypy-3.12 sauber.
- Offen: Ob 1Cat main selbst betroffen ist (DSv4 auf dem V2-Runner mit `fp8_ds_mla`), beim DSv4-Boot auf v4 prüfen; erst dann Bericht an 1Cat erwägen.

**Nachtrag 26.10. 15:40 (CET): GLM-lm_head-UMSTELLUNG ZURÜCKGENOMMEN — Langkontext-A/B/A/B: Prefill mit dem MXFP8-Kopf über QPN8 ≈ 4,4 % langsamer (8,7k bis 283k), Decode kurz +2,5 %. Produktion = wieder 31d73aefa (`glm53-prod-sched`, 0.98), Config byteweise gleich dem Stand vor der Umstellung.**
- Ablauf: Peuqui gab die Umstellung um 14:00 frei („Umstellen!“), Eintrag installiert 14:01 (`install_glm_prod_lmhead_entry_2026-10-26.sh`, Sicherung `config.yaml.vor-glm-prod-lmhead-2026-10-26`; Baum `1Cat-vLLM-glm53-lmhead` eee514533, 0.972, `quant_lm_head`, Cache-Kopien `*-glm53-prod-lmhead-2026-10-26`). Kontrolle `validate_glm_prod_lmhead_2026-10-26.log`: Texte 8/8 byteweise gleich zur Abnahme (T#1 der Reihe a), GSM8K-30 29/30, Annahme 5,4608, 62,15 tok/s, Robustheit 5/5, Prefix-Cache 30,82 → 4,67 → 4,12 s, Pool 676 645, Spitzen MiB (PCI 0..4) 47579 / 30522 / 47315 / 30502 / 30520; 516 196 Token durchlaufen (erstes Token 261,08 s, 93,7 ms/Schritt), danach Denkfeld getrennt. Aber erstes Token gegenüber der Kontrolle vom 25.10. durchgehend ≈ +4 % (170k 82,13 gegen 78,77 s, 283k 138,95 gegen 133,67 s, 516k 261,08 gegen 251,21 s) — die Abnahme hatte nur 8,7k-Prompts.
- Langkontext-A/B `ab_lmhead_longctx_2026-10-26a.log` (Daten `ab_glm_lmhead_longctx_a/`, P T P T, 14:36–15:31; P = bisherige Produktion unter dem Namen `…-prevprod-vllm`, gleicher Baum und Caches; T = installierte lm_head-Produktion). Erstes Token s (weniger ist besser): 170k P 78,43 / 78,74, T 82,01 / 81,97 (+4,3 %); 283k P 133,09 / 133,12, T 139,12 / 138,83 (+4,4 %). Prefill 8,7k s (Median aus 3): P 4,25 / 4,31, T 4,42 / 4,43 (+3,4 %). Decode kurz tok/s (mehr ist besser): P 36,83 / 36,83, T 37,75 / 37,75 (+2,5 %); Schritt ms bei 31k/170k/283k P 85,9/90,0/91,0 und 85,7/91,4/86,9, T 83,5/90,7/89,6 und 85,0/87,2/88,7 (Rauschen, je nur ≈ 100 Schritte). Pool P 645 277, T 676 645; driver_free Stufe 0 P 1466, T 1346 MiB; Spitzen MiB P 48139/30400…30522/47663…47877/30502/30442…30520, T 48139…47859/30522/47517/30502/30520.
- **Berichtigung der Abnahme (Nachtrag 09:50 ist überholt):** T liegt bei 8,7k in allen sechs Läufen bei 4,42–4,44 s, P in fünf von sieben Läufen bei 4,23–4,34 s; die beiden P-Arme der Reihe a (4,45 / 4,39) waren die Ausreißer, und der Median-Vergleich darauf war ein Fehlschluss. Der Deckel 0.972 hat am Prefill nichts geändert. Regel 23.10. (Tempo UND Qualität mindestens gleich) nicht erfüllt → Rücksprung 15:31:34 (`rollback_glm_prod_lmhead_2026-10-26.sh`, prüft vorher, dass nur der GLM-Eintrag abweicht), kein Verified-Tag, Zweig `glm53-prod-lmhead` nur lokal (nicht gepusht), Testbaum wieder auf `glm53-lmhead-test`; die Cache-Kopien `*-glm53-prod-lmhead-2026-10-26` bleiben liegen (Löschen nur auf Nachfrage).
- Ursache offen. Im Code geprüft und ausgeschlossen: der Ziel-lm_head im Prefill rechnet nur `logits_indices` (1 Zeile je Anfrage), der Entwurf nur 8 Zeilen (QPN8-GEMV ohne Arbeitsspeicher; M 9–512 liefe über `fp8_qpn8_mma_sm75`), `quant_lm_head` schaltet nur die Kandidatenauswahl auf dichte Logits. Der Mehraufwand ≈ 6 s bei 283k ≈ 10,8 ms je 512er-Chunk ist prefill-spezifisch (Decode schneller). Nächster Schritt, falls weiterverfolgt: nsys eines 170k-Prefills T gegen P, Stufe 4 je Chunk vergleichen.

**Nachtrag 26.10. 11:00 (CET): `fork-main-v4` (unsere Linie + Merge von 1Cat main 6a143197e) — GPU-Tests auf V100 und RTX: EIN Merge-Fehler gefunden und behoben (929a3f6ce, FlashQLA-Turing-Kern), alles andere rot ist auf dem Referenzbaum ebenso rot oder schon auf 1Cat main rot. Zweig gepusht; noch kein Modell-Boot auf v4.**
- Läufe (je Datei ein pytest-Prozess, 15 min Grenze, `HF_HUB_OFFLINE=1`): v4 (8f62d5056) auf GPU 1 (V100) `v4tests_v4v100/` 136 Dateien, 7 rot, 0 hängend; auf GPU 2 (RTX) `v4tests_v4rtx/` 136 Dateien, 12 rot, 0 hängend. Die roten Dateien danach auf dem Referenzbaum `1Cat-vLLM-glm53-prod-sched` (31d73aefa) auf derselben Karte: `v4tests_refv100/`, `v4tests_refrtx/`.
- **Merge-Fehler:** `tests/kernels/test_flashqla_turing_fused_fwd.py` auf der RTX v4 6 failed, Referenz 6 passed — 1Cat gab dem SM70-Original-TileLang-Kern ein Argument `threads` (128/256), `fused_gdr_fwd` reicht es an jeden Original-Kern weiter, unser Turing-Zwilling `tilelang_fused_chunk_gdr_fwd_sm75` kannte es nicht. Da `original_prefill` standardmäßig an ist, wäre jeder FlashQLA-GDN-Prefill auf einer RTX-Stufe (GLM S0/S4, 27B) abgebrochen. Behoben in 929a3f6ce (Turing-Kern nimmt `threads`, 256 wählt 1Cats Auswahl nur auf Gerät 7.0): 6 passed auf der RTX, `test_gdn_original_threads.py` 18 passed.
- Auf beiden Seiten gleich rot: `test_scheduler.py` (3), `test_async_scheduler.py` (1, Fixture ohne `mixed_prefill_budget`, 1Cats #1260), `test_ple_offload_worker.py` (2), `test_mhc_sm70_fp16.py` (V100, 5), `test_gguf_dense_segments.py`, `test_gguf_turbomind_dequant.py` (RTX; v4 26 statt 9 failed, unsere Linie ändert an GGUF-Quellen, -Tests und `_custom_ops.py` nichts gegenüber 1Cat main), `test_device_kv_attention.py` (RTX, Flash-Next), `test_gguf_expert_cache.py` (RTX, Abbruch rc 134).
- Nur in v4 vorhanden und schon auf 1Cat main rot: `test_sm70_hcx_dispatch.py` (v4 8 failed, Referenz 19 passed: 1Cats eigener Commit 397495138 hob `HCX_BATCH_M` von 8 auf 40, der Test erwartet weiter 8; Test und HCX-Code identisch zu main), `test_gguf_grouped_prefill.py` (RTX Abbruch: ruft `gguf_grouped_prefill_gemm_sm70_out` ohne Volta-Sperre), `test_gguf_segment_prefill.py` (V100 8, RTX 2 failed), `test_encoder_microbatch.py` (HF-Cache von `Qwen/Qwen3-0.6B` offline unvollständig, Umgebung).
- **Folge für 1Cat-PR #1228** (unser Turing-Kern, laut GitHub konfliktfrei mergebar): Der Probe-Merge `git merge-tree 6a143197e 9c291f494` ergibt für `flash_qla` und den Test byteweise den v4-Stand vor dem Fix, also denselben Abbruch auf Turing nach einer Übernahme. Fix als zusätzlicher Commit 593fd0966 auf `pr-gdn-tilelang-turing` gepusht (Fast-Forward, kein Force-Push); im PR-Baum selbst auf der RTX `test_flashqla_turing_fused_fwd.py` 6 passed, `test_gdn_prefill_backend_resolve.py` 5 passed. Kommentar gepostet (issuecomment-6413473895, Text `upstream-contrib/14-1cat-prs-2026-10-25/comment-1228-threads-2026-10-26.txt`, Live = Entwurf).
- Nächste Schritte v4: Mini8-DSv4, GLM- und 27B-Boot mit Texten byteweise gegen Produktion, dann A/B/A/B je Modell (jeweils mit GPU-Fenster); der lm_head-Commit (6e1fce274) kommt erst nach seiner Produktionsabnahme dazu.

**Nachtrag 26.10. 09:50 (CET) — ÜBERHOLT durch den Nachtrag 15:40 (die P-Arme dieser Reihe waren Ausreißer, der Prefill ist mit T ≈ 4 % langsamer): GLM-lm_head ÜBER QPN8 MIT `--gpu-memory-utilization 0.972` — A/B/A/B BESTANDEN: Decode +2,5 %, GSM8K +2,2 %, Prefill im Median gleich, Pool +4,9 %, Texte 7/8 byteweise gleich + kuanda von Hand gleichwertig. Umstellung vorbereitet, noch nicht ausgeführt.**
- Reihe `ab_lmheadcap_2026-10-26a.log` (Daten `ab_glm_lmheadcap_a/`, T P T P, 07:30–08:29; T = Baum `1Cat-vLLM-glm53-lmhead` eee514533 mit 0.972 und `quant_lm_head`, gleiche Compile-Caches wie Reihe e, T#1 kompilierte nicht neu; P = Produktion 31d73aefa mit 0.98).
- Prefill 8 687 Token s (Median aus 3, weniger ist besser): T 4,42 / 4,42 gegen P 4,45 / 4,39. Einzelwerte T 4,42 / 4,52 / 4,42 und 4,42 / 4,50 / 4,42; P 4,45 / 4,45 / 4,24 und 4,39 / 4,52 / 4,23 — der dritte P-Lauf ist beide Male ≈ 0,2 s schneller (Mittel der drei: T 4,45, P 4,38 s, −1,6 % für P). Die Reihe-e-Strafe (+4,1 % im Median) ist weg.
- Decode kurz tok/s (mehr ist besser): T 37,76 / 37,75 gegen P 36,85 / 36,84 (+2,5 %; ms/Token 26,5 gegen 27,1). GSM8K-60 tok/s: T 62,25 / 62,25 gegen P 60,90 / 60,89 (+2,2 %), 59/60 richtig und Annahmelänge 5,5109 in allen Armen. „Decode nach 14k" (≈ 128 Token) streut 45,6…51,9 tok/s und trägt nichts bei.
- Speicher: KV je Stufe GiB (S0..S4) T 2,35 / 2,78 / 2,77 / 2,78 / 3,51, P 2,72 / 3,03 / 3,03 / 3,04 / 3,34; Pool T 676 645 gegen P 645 277 Token (+4,9 %); „Graph capture headroom driver_free" Stufe 0 T 1346 MiB, P 1466 MiB (Reihe e T 1126); Spitze `memory.used` MiB (PCI 0..4) T 47859 / 30522 / 47517 / 30502 / 30342 und 47601 / … / 30342, P 47859 / 30522 / 47623 / 30502 / 30520 und 48139 / 30522 / 47877 / 30502 / 30520.
- **Berichtigung zum Nachtrag 06:10:** Nicht Stufe 0 begrenzt den Pool, sondern weiterhin Stufe 4 — die Token wachsen linear mit deren KV-Speicher (3,34 GiB → 645k, 3,51 → 677k, 3,89 → 751k gegen gemessene 645 277 / 676 645 / 748 342). Stufe 0 belegt ihren KV-Anteil in T nur fast ganz und verliert dadurch Reserve; mit 0,38 GiB mehr Reserve ist der Prefill-Nachteil im Median verschwunden (Ursache damit gestützt, nicht bewiesen).
- Qualität: T#1 7/8 Texte byteweise gleich zu `validate_glm_prod2`; kuanda byteweise gleich zum T-Text der Reihe e und von Hand gelesen: „Henri Kuanda" als unbekannt zurückgewiesen, Kenneth Kaunda mit richtigen Daten (Sambia 1964–1991, UNIP, Frontstaaten, friedliche Übergabe 1991 an Chiluba), Henri Konan Bédié als zweite Möglichkeit, nichts erfunden.
- Vorbereitet (nicht ausgeführt): Eintrag `glm53_prod_entry_lmhead_2026-10-26.yaml` (gegen den installierten Eintrag nur 0.972, `quant_lm_head`, Baum, drei Cache-Pfade), `make_glm_prod_lmhead_2026-10-26.sh` (Zweig `glm53-prod-lmhead` auf eee514533, Cache-Kopien `*-glm53-prod-lmhead-2026-10-26`), `install_glm_prod_lmhead_entry_2026-10-26.sh` (Kopie der Vorlage, noch nicht angepasst). Kontrolllauf braucht ≈ 40 min alle fünf Karten.

**Nachtrag 26.10. 06:10 (CET): GLM-lm_head ÜBER QPN8 (MXFP8 STATT fp16-KOPIE) — A/B/A/B Serie e: Decode +2,4 %, Prefill +4,1 % LANGSAMER, Pool +16 %; NICHT umgestellt. Gegentest mit gedeckeltem Pool ab 07:30.**
- Änderung: Zweig `glm53-lm-head-mxfp8` (dev2, 6e1fce274), Testbaum `1Cat-vLLM-glm53-lmhead` (eee514533 = prod-sched 31d73aefa + dieser Commit), Eintrag mit `sm70_dflash2.quant_lm_head`. Rauchtest vorher (echte Tensoren, RTX): Logits ≤ 1 fp16-Stufe, je Aufruf 2,08–2,17 → 1,11–1,17 ms, Gewicht 1,18 → 0,63 GiB (Gedächtnis `project_glm_lm_head_mxfp8_qpn8_2026-10-25`).
- A/B Serie e (`ab_lmhead_2026-10-25e.log`, Daten `ab_glm_lmhead_e/`, T T P T P, T#1 kompiliert und zählt nicht; Serien a–d wurden durch fremde GPU-Zugriffe bzw. Übergaben an AIfred abgebrochen): Decode kurz tok/s (mehr ist besser) T 37,77 / 37,78 gegen P 36,87 / 36,88 (+2,4 %; ms/Token 26,5 gegen 27,1); GSM8K-60 tok/s T 61,85 / 61,97 gegen P 60,92 / 60,63 (+1,9 %), 59/60 richtig und Annahmelänge 5,5109 in allen fünf Armen; **Prefill 8,7k Token s (weniger ist besser) T 4,51 / 4,44 gegen P 4,34 / 4,26 (+4,1 %)**; KV-Pool 748 342 statt 645 277 Token; Texte T#1 7/8 byteweise gleich, „kuanda“ weicht ab Zeichen 1139 im Denkteil ab (andere Formulierung), Endantwort von Hand gelesen gleichwertig (Henri Kuanda unbekannt, Kenneth Kaunda und Henri Konan Bédié vorgeschlagen, nichts erfunden).
- Ursache des langsameren Prefills (Hypothese, belegt durch das Journal): Mit dem kleineren Kopf begrenzt nicht mehr Stufe 4 (KV 3,34 → 3,89 GiB), sondern Stufe 0 (2,72 GiB, 14 Schichten) den Pool; Stufe 0 belegt ihren KV-Anteil jetzt ganz. „Graph capture headroom driver_free“ auf Stufe 0: T 1126 MiB, P 1466 MiB (V100-Stufen ebenfalls 100–200 MiB weniger). Pool ist laut Regel kein Kriterium (Einzelnutzer, 524 288 Token passen auch in den alten Pool).
- Nächster Schritt (Fenster ab 07:30, vereinbart mit AIfred-Intelligence): A/B/A/B mit `--gpu-memory-utilization 0.972` (Eintrag `glm53_lmheadcap_entry_2026-10-26.yaml`, Skript `ab_lmheadcap_2026-10-26.sh`, Start `start_ab_lmheadcap_2026-10-26.sh <tag>`): Stufe 0 bekommt ≈ 1,5 GiB Reserve, der Pool landet bei ≈ 645k. Zieht der Prefill gleich, ist das der Produktionskandidat.

**Nachtrag 25.10. 19:20 (CET): ZWEI UPSTREAM-PRS AN 1CAT GESENDET (#1263 Scheduler-Fix, #1264 GDN-Metadaten-Gates für Turing) und frisches nsys-Profil der GLM-Produktion — keine Änderung an der Produktion.**
- **#1263** „[Perf] Do not send a request's token history to the V2 runner every decode step" (Zweig `pr-sched-v2-token-history` 6d7608c0b = 1 Commit auf origin/main 6a143197e, Worktree `1Cat-vLLM-pr-sched`, Text `upstream-contrib/14-1cat-prs-2026-10-25/body-sched-v2-token-history.md`, Live = Entwurf bis auf die Schluss-Leerzeile). Belege wie im Nachtrag 17:45; GLM-Zahlen im Text als Einzelläufe gekennzeichnet. Tests `test_async_scheduler.py` + `test_scheduler.py` + `test_engine_core_structured_drafts.py`: 124 passed, 1 failed — der Fehlschlag (`test_abort_request_when_structured_output_fsm_cannot_advance`, Fixture ohne `mixed_prefill_budget`) ist auf reinem main identisch und wird von 1Cats offenem #1260 mit derselben Zeile behoben, deshalb NICHT dupliziert; mit der Zeile lokal 125 passed. Der neue Test fällt ohne den Fix im V2-Fall durch. Der V1-Runner (`gpu_model_runner.py:2402`) ist der einzige Leser des Felds im Baum.
- **#1264** „[Perf] Run the fused GDN speculative metadata launch on Turing too" (Zweig `pr-gdn-metadata-turing` 9e4756ca9 = 2 Commits auf 6a143197e, Worktree `1Cat-vLLM-pr-gdn`, Text `body-gdn-metadata-turing.md`): `is_device_capability(70)` → `is_device_capability_family(70)` an `mamba_hybrid.py` (MTP-Pfad Zeile 128, DFlash2-Pfad Zeile 142; Smallq-Gruppen Zeile 165 bleibt 7.0), beide Fork-Commits zu einem zusammengefasst, zweiter Commit repariert `test_mamba_neutral_pp_update_accepts_int32_slot_indices` (State ohne `_spec_replay`, auf main rot). `test_gdn_metadata_builder.py`: mit PR 116 passed auf V100 (PCI 1) und RTX (PCI 2) ohne Skips; auf main V100 2 failed/114 passed, RTX 2 failed/92 passed/22 übersprungen. Routenbeleg 27B: Logzeile „SM70 MTP shared GDN batch metadata fast path enabled“ nur in den geänderten Boots (Journal 15:14, 15:24, 15:30). Die GSM8K-Referenz des 27B ist nur ein Lauf (der erste scheiterte am Template) — so im Text.
- **Befund zu 1Cat main (6a143197e):** Der CI-Job `pre-commit` (Alle-Dateien-Lauf) ist auf main seit mindestens #1256 rot (alle vier letzten Läufe): `ruff-check` und `mypy` (`gguf_turbomind_moe.py:609` undefinierter Name `tp_slice_packed`, `kv_cache_interface.py:156-158`), `check-layering` (`moe_runner.py` Kopplung 37 → 39 seit #1254). Beide PRs zeigen dasselbe Rot, lokal besteht ihr Diff alle Hooks außer diesem Zähler. Beim Merge von origin/main in `fork-main-v3` schlagen dieselben Tests bei uns an (Gedächtnis `reference_1cat_main_red_tests_and_ci_2026-10-25`). Offen von uns jetzt 22 PRs (Stand der Prüfung 25.10. früh: keine Antwort von 1Cat auf die 20 älteren).
- **Frisches nsys-Profil der GLM-Produktion** (prod-sched, 18:02–18:14, `nsys/glm53-prod-sched-1025/`, Aufnahme 1 = Decode kurz, 2 = ≈ 172k Kontext): Rundenabstand 82,0 ms kurz, 92,3 ms bei 172k; **Lücke Ende letzte Stufe → Anfang Stufe 0 im Median 0,01 ms (vorher 3,4 ms)**. Stufen kurz (ms): S0 (RTX, 14 Schichten) 23,3, S1/S2/S3 (V100, je 7) 10,3/10,3/9,3, S4 (RTX, 10 Schichten + lm_head + Entwurf) 24,4, Übergaben je 0,35…0,45. Größte Posten: S0 MoE 12,8 + fp8_qpn8 5,0; S4 `Kernel2` 9,0 (davon zwei lm_head-Aufrufe je 2,13), MoE 7,7, fp8_qpn8 2,9, `csf32_expand` nur 0,73 (7 Schichten 36, 40–44 → Sechs-Bit-Umstellung ≈ 0,9 %, verworfen); V100-MoE 4,9 je Stufe.
- **Offen (nächster Hebel): GLM-lm_head auf 8 Bit.** Der Kopf ist im Checkpoint MXFP8, wird aber beim Laden zu fp16 aufgelöst (`modelopt.py` `get_quant_method` bedient nur `LinearBase`, nicht `ParallelLMHead`; `dequantize_mxfp8_weight_pairs` in `vllm/models/glm5next/nvidia/model.py`). Auf S4 laufen zwei fp16-GEMMs (Ziel + gemeinsamer Entwurf-Kopf), 1,27 GB je Aufruf statt 0,65 GB → ≈ −2 ms je Runde (≈ 2,4 %) und ≈ 0,6 GiB frei auf der Pool-begrenzenden Stufe. Noch nichts geändert; Plan und Risiken in der Übergabe `.agent-orc/handover.md` (Abschnitt 5.1). Größere Upstream-Pakete erst nach Merge von origin/main in `fork-main-v3`.

**Nachtrag 25.10. 17:45 (CET): DEEPSEEK-V4 UND GLM-5.3 MIT SCHEDULER-FIX FÜR LANGEN KONTEXT IN PRODUKTION (DSv4 `f4faec141` Tag `verified-2026-10-25-dsv4-sched`, GLM `31d73aefa` Tag `verified-2026-10-25-glm53-sched`) — Schrittzeit bei 287k Token DSv4 −12,8 ms (−14,9 %), GLM bei 516k −17,8 ms (−15,5 %); kurzer Kontext unverändert, Texte byteweise gleich.**
- Befund (Engine-Trace, Gedächtnis `project_sched_token_history_2026-10-25`): Der Scheduler kopierte und serialisierte unter PP + V2-Runner in JEDEM Decode-Schritt die komplette Token-Liste der Anfrage (`all_token_ids` in `Scheduler._make_cached_request_data`), weil eine Anfrage unter PP nur jeden `pp_size`-ten Schritt eingeplant wird und deshalb nie „im Vorschritt" war. Gelesen wird die Liste nur vom V1-Runner. Messung des Engine-Core-Schleifendurchlaufs mit dem echten Schritt (Median, DSv4 PP5, `VLLM_SM70_ASYNC_CPU_TRACE=1` mit `EVERY=1`): kurz schedule 0,15 / Versand 0,10 / gesamt 0,37 ms, 178k 0,69 / 2,42 / 3,27 ms, 287k 1,09 / 4,09 / 5,37 ms; je Runde 5 Durchläufe (1 echter + 4 leere), Rundenabstand 56 ms kurz, 80 ms bei 178k, 87 ms bei 287k.
- Änderung (Zweig `sched-v2-no-token-history` in `1Cat-vLLM-glm53-dev2`, gepusht): `and not self.use_v2_model_runner`; Test `test_cached_request_history_is_only_sent_to_the_runner_that_reads_it`, 127 Scheduler-Tests grün. Wirkt nur bei PP-Modellen (DSv4, GLM); das 27B (TP2) wird jeden Schritt eingeplant und profitiert nicht.
- A/B DSv4 P T P T (`ab_dsv4sched_2026-10-25a.log`; weniger ms/Schritt ist besser): 32,7k P 60,1 / 60,8, T 60,3 / 60,5; 178k P 79,1 / 79,6, T 72,5 / 73,0 (−6,6 ms, −8,3 %); 287k P 85,0 / 86,5, T 72,9 / 73,0 (−12,8 ms, −14,9 %); Prefill 8,9k 2,28 s und Decode kurz 54,75 tok/s in allen Armen gleich; `memory.used`-Spitze gleich; 8 Texte T gegen P byteweise gleich. Die tok/s bei 287k (34,4 → 42,4) überzeichnen, weil die Schrittzahl für 400 Token zwischen den Läufen schwankt.
- Umstellung DSv4 16:49: Baum `1Cat-vLLM-dsv4-sched` (Zweig `dsv4-sched-v2` = prod-fork-main 1addd22db + 1 Commit, gepusht, `_C` gleich), der Eintrag setzt `PYTHONPATH` auf den Baum, Caches unverändert; Sicherung `config.yaml.vor-dsv4-prod-sched-2026-10-25`; Kontrolle `prodcheck_2026-10-25_dsv4_sched.log`: Pool 317 261 Token, Spitzen MiB (PCI 0..4) 39 605 / 32 060 / 47 623 / 32 120 / 32 060, Prefix-Cache 66 761 Token 13,92 s → 0,64 s → 0,61 s, Robustheit 5/5 (das Denkfeld wird jetzt ausdrücklich angefordert), 8 Texte byteweise gleich; Langkontext 32,7k 60,6 ms, 178k 73,0 ms, 287k 72,6 ms, 303k (Maximum) 73,2 ms/Schritt (Prefill 79,5 s).
- Umstellung GLM 17:00: Baum `1Cat-vLLM-glm53-prod-sched` (Zweig `glm53-prod-sched` = `glm53-prod-meta` 2ae98d460 + 1 Commit, gepusht), Sicherung `config.yaml.vor-glm-prod-sched-2026-10-25`; Kontrolle `prodcheck_2026-10-25_glm53_sched.log` (17:00:32–17:40:18): Pool 645 277, Spitzen MiB 48 199 / 30 522 / 47 667 / 30 502 / 30 446, 8 Texte byteweise gleich zur Vorabnahme, GSM8K-30 29/30 (Annahme 5,4608, 60,76 tok/s), Robustheit 5/5, Prefix-Cache 29,66 → 4,72 → 4,02 s. Schritt je Kontext (ms; Vorabnahme 14:41/15:00 in Klammern): 31k 85,5 (86,3), 170k 89,7…92,5 (92,0/93,6), 283k 90,9…91,2 (100,4/100,6), **516 196 Token 96,7 (114,5)** bei unverändertem Prefill 251,21 s (251,93 s).
- Offen: nach dem Fix den Trace wiederholen (schedule 1,09 ms bei 287k ist noch kontextabhängig: `get_num_common_prefix_blocks`?), GLM-Wendezeit und DSv4 bei kurzem Kontext neu vermessen.

**Nachtrag 25.10. 15:45 (CET): QWEN3.8-27B-PRODUKTION MIT SCHNELLEREM MTP-METADATENPFAD AUF DEN RTX (806b1b2ee, Tag `verified-2026-10-25-q27-meta`) — Decode +5,1…5,6 %, GSM8K-30 +4,9 %, Texte byteweise gleich, 259k durchlaufen. Rücksprung: Config-Sicherung `config.yaml.vor-q27-prod-meta-2026-10-25`.**
- Ursache (Quelltext vor dem Test gelesen): Der native MTP-Pfad (Eintrag `Qwen3.8-27B-NVFP4-vllm`, `method: mtp`, k = 3, TP2 auf PCI 0/2) hatte nur eine Sperre, `mamba_hybrid.py:128` auf `is_device_capability(70)`; die Richtlinien `shared_mtp_metadata` und `fused_mtp_metadata` sind Standard an, der Cache-Modus ist `align`. Auf Turing baute das 27B deshalb die Metadaten seiner 3 GDN-Cache-Gruppen einzeln. Die vorhandenen Aufnahmen (`nsys/q27-tpo-ce-1023`, TP2) zeigen zwischen zwei Decode-Schritten 1,2 ms (Schritt 32,7 ms) bis 1,9 ms (44,3 ms) Lücke mit demselben wiederholten Kernelblock wie bei GLM. Änderung: Zweig `gdn-metadata-turing` Commit 756620999 (`is_device_capability_family(70)`, gepusht); 116 Tests grün auf RTX und V100.
- A/B P T P T (`ab_q27meta_2026-10-25a.log`, Ergebnisse `ab_q27meta_a/`; P = installierte Produktion Baum `1Cat-vLLM-work` 1addd22db, T = `1Cat-vLLM-q27-meta` 806b1b2ee mit Kopien der Produktions-Caches; mehr tok/s ist besser, weniger s/ms): Decode kurz tok/s P 73,93 / 73,77, T 77,59 / 77,55 (+5,1 %; ms/Token 13,5 / 13,6 gegen 12,9); Decode nach 14k P 74,48 / 75,12, T 78,87 / 78,85 (+5,6 %); Prefill 5,59…5,62 s in allen Armen; GSM8K-30 tok/s P 94,67, T 99,32 / 99,27 (+4,9 %), 28/30 richtig in allen Armen (3 bei 1024 Token abgeschnitten), Annahmelänge 3,3538 überall; `memory.used`-Spitze 48 305…48 309 MiB je RTX in allen Armen; die 8 Qualitätstexte T gegen P byteweise gleich (Token 254 / 138 / 760 / 281 / 151 / 70 / 52 / 86). Das GSM8K von P#1 scheiterte am Template des 27B (`reasoning_effort: max` unzulässig, erlaubt sind xhigh, medium, low): der Client liest die Stufe jetzt je Modell aus `gsm8k_reasoning_effort.json`.
- Umstellung 15:29: Baum `1Cat-vLLM-q27-meta` (Zweig `q27-gdn-meta` = prod-fork-main 1addd22db + 2ae98d460 + 756620999, `_C` gleich zum Produktionsbaum, gepusht), der Eintrag zeigt per `PYTHONPATH` auf diesen Baum und nutzt die Cache-Kopien `~/.cache/{torchinductor,triton-cache,vllm}-q27meta-2026-10-25`; die Produktionsbäume `1Cat-vLLM-work` (DSv4) bleiben unverändert. Kontrolle `prodcheck_2026-10-25_q27_meta.log`: Boot ≈ 2 min, Pool 1 038 640 Token (35,27 GiB frei); Prefix-Cache 68 040 Token 50,33 s → 0,38 s (68 000 gecacht); Robustheit 4/5 — die Prüfung „Denkfeld getrennt" erwartete GLM-Verhalten, der 27B denkt nur mit `enable_thinking: true` (war schon vorher so, Texte der Produktion gleich), die Prüfung fordert das Denken jetzt ausdrücklich an; GSM8K-30 28/30, 99,32 tok/s; Langkontext (ms/Schritt, tok/s): 33k 35,3 / 87,0, 184k Prefill 176,7 s 52,5 / 52,4, 250k Prefill 272,3 s 61,3 / 41,4, 259 552 Token (Maximum) Prefill 287,9 s 62,4 / 42,1 (frühere Produktion 250k laut Notiz 17.10.: 63,2 ms); Texte 8/8 gleich; danach Server bedienbar.
- Offen: GLM-Wendezeit nach dem Fix neu vermessen, DSv4 bei langem Kontext (Lücke 4,4 ms von 78 ms, kurz 0).

**Nachtrag 25.10. 15:05 (CET): GLM-PRODUKTION MIT FUSIONIERTEM GDN-METADATEN-AUFBAU AUCH AUF DER RTX-STUFE 0 (2ae98d460, Tag `verified-2026-10-25-glm53-meta`) — Decode +2,1…2,3 %, Texte byteweise gleich, 516k durchlaufen. Rücksprung 5fef3ad60.**
- Ursache (Gedächtnis `project_round_turn_gap_2026-10-25`): Zwischen dem Ende der letzten Stufe und dem Anfang der nächsten Runde auf Stufe 0 liegen bei GLM im Median 3,4 ms (Rundenabstand 88–98 ms): Host wartet ≈ 1,4 ms auf die Token der letzten Stufe, startet dann ≈ 145 Kleinkernel in 3,9 ms, davon sechsmal derselbe Block aus ≈ 19 Kerneln = der GDN-Metadaten-Aufbau je Mamba-Gruppe (G = 6). Der Ein-Aufruf-Kern (`prepare_dflash2_gdn_group_metadata`, Triton, bitgleich zum Einzelaufbau, Schattenprüfung) war in `mamba_hybrid.py` auf `is_device_capability(70)` gesperrt; Stufe 0 ist eine RTX. Der frühere Arm G (Schalter ohne Gewinn) hatte Stufe 0 deshalb nie berührt.
- Änderung (Zweig `gdn-metadata-turing`, 2ae98d460, gepusht): Gate `is_device_capability_family(70)` (Volta + Turing, je Gerät des Workers); Eintrag mit `speculative_config.sm70_dflash2 {"verify_fastpath":true,"fused_gdn_metadata":true}`; Kerneltests laufen jetzt auch auf Turing; zwei veraltete Routentests (Test-Objekt ohne `gdn_policy`) repariert; Testdatei `tests/v1/attention/test_gdn_metadata_builder.py` 116 grün auf RTX (PCI 2) und V100 (PCI 1). Die Zeile „Fused speculative GDN metadata active for N cache groups (DFlash2)" erscheint im Journal auf allen fünf Stufen (6/5/5/6/6).
- A/B Reihe a (T T P T P, `ab_gdnmeta_2026-10-25a.log`) und Reihe b (P T P T, GSM8K-60 auf jedem Arm, `ab_gdnmeta_2026-10-25b.log`; mehr ist besser bei tok/s, weniger bei ms): Decode kurz tok/s T 36,88 / 36,87 / 36,88 / 36,87 gegen P 36,04 / 36,03 / 35,98 / 36,02 (+2,3 %; ms/Token 27,1 gegen 27,8), Prefill 8 687 Token 4,24…4,30 s in beiden Armen; GSM8K-60 tok/s T 60,82 / 61,00 / 61,20 gegen P 59,68 / 59,98 (+2,1 % im Mittel der Reihe b), Annahmelänge 5,5109 überall, 59/60 richtig; KV-Pool 645 277 und `memory.used`-Spitzen gleich; die 8 Qualitätstexte in zwei T-Boots byteweise gleich zu `validate_glm_prod2`. „Decode nach 8,7k" streut 41…56 tok/s je Boot (nur ≈ 128 Token) und trägt nichts bei.
- Umstellung 14:21 (Peuqui-Regel 23.10.): Baum `1Cat-vLLM-glm53-prod-meta` (Zweig `glm53-prod-meta`, gepusht, `_C` 490e1c9bbbc3), Caches `~/.cache/{torchinductor,triton-cache,vllm}-glm53-prod-meta-2026-10-25`, Sicherung `config.yaml.vor-glm-prod-meta-2026-10-25` (Unterschied zum Vorgänger: Baum, drei Cache-Pfade, `sm70_dflash2`-Block). Kontrolle `prodcheck_2026-10-25_glm53_meta.log` (14:21:48–14:59:52): Pool 645 277, Spitzen `memory.used` MiB (PCI 0..4) 48159 / 30522 / 47877 / 30502 / 30520; Texte 8/8 byteweise gleich zur Vorgängerabnahme; GSM8K-30 29/30, Annahme 5,4608, 60,35 tok/s; Robustheit 5/5; Prefix-Cache 62 372 Token 29,66 s → 4,67 s → 4,02 s. Langkontext (ms/Schritt, tok/s): 31k 86,3 / 45,4; 170k Prefill 78,87 s, 92,0 / 32,9; 283k 133,52 s, 100,4 / 27,6; im zweiten Lauf zusätzlich **516 196 Token: Prefill 251,93 s, 114,5 ms/Schritt, 26,2 tok/s**, danach Denkfeld getrennt und Server bedienbar. Gegenüber der Fünf-Bit-Abnahme (11:45): 31k −1,8 ms, 170k −4,5 ms, 283k −2,0 ms, 516k −4,4 ms je Schritt. Gewichte laden diesmal 287–450 s je Stufe (Seiten im Cache), Server bereit nach ≈ 9 min.
- Offen: Wendezeit nach dem Fix neu vermessen (nsys), 27B-MTP hat denselben Volta-Gate (`mamba_hybrid.py:128`) und in den vorhandenen Aufnahmen Lücken von 1,2…1,9 ms je Schritt mit demselben wiederholten Kernelblock (Test steht aus); DSv4 hat bei 150k Kontext 4,4 ms Lücke je 78-ms-Runde (kurz 0).

**Nachtrag 25.10. 11:45 (CET): GLM-PRODUKTION AUF FÜNF-BIT-SKALEN UMGESTELLT (5fef3ad60, Tag `verified-2026-10-25-glm53-s5`) — Kontrolllauf bestanden: Texte bytegleich, GSM8K-30 29/30, Robustheit 5/5, Maximalkontext 516k durchlaufen. Rücksprung 31f961300 (inzwischen abgelöst, siehe oben).**
- Umstellung 11:01 (Peuqui hatte die Umstellung nach belegter Abnahme freigegeben, Regel 23.10.): `install_glm_prod_s5_entry_2026-10-25.sh`, Config-Sicherung `~/.cache/prod-switch-2026-09-29/config.yaml.vor-glm-prod-s5-2026-10-25`. Der Eintrag `GLM-5.3-Flash-NVFP4-DFlash2-vllm` (gleicher Name) unterscheidet sich von der Sicherung in genau vier Zeilen: Baum `1Cat-vLLM-glm53-prod-s5` (Zweig `glm53-prod-s5`, 5fef3ad60, `_C` 490e1c9bbbc3, gepusht) und die Caches `~/.cache/{torchinductor,triton-cache,vllm}-glm53-prod-s5-2026-10-25` (Kopien der getesteten). Der Baum `1Cat-vLLM-glm53-prod` (31f961300, Tag `verified-2026-10-25-glm53-csf`) bleibt unverändert als Rücksprung: Sicherung über die Config kopieren.
- Kontrolllauf 1 (`validate_glm_prod_s5_2026-10-25.sh`, Beginn 11:01:13, Ende 11:23:48; Log `prodcheck_2026-10-25_glm53_s5.log`, Ergebnisse `validate_glm_prod_s5_2026-10-25/`): Gewichte laden 567–609 s je Stufe (Swap), Available KV cache memory 2,72 GiB, Pool 645 277 Token, Spitzen `memory.used` MiB (PCI 0..4) 48139 / 30522 / 47877 / 30502 / 30520. Qualität: alle 8 Texte BYTEGLEICH zu `validate_glm_prod2_2026-10-25` (31f961300), drei von Hand gelesen (Kuanda wird zurückgewiesen ohne Erfindung, Logik und Code-Fehler korrekt); GSM8K-30 29/30 (Vorgängerabnahme ebenfalls 29/30), Annahmelänge 5,4608; Robustheit 5/5 (Denkfeld `reasoning` getrennt, Werkzeugaufruf, zwei gleichzeitige Anfragen, Abbruch mitten in der Erzeugung, Denken abschaltbar). Prefix-Cache (62 372 Token): erste Anfrage 29,41 s, dieselbe noch einmal 4,55 s (55 296 gecacht), nächste Runde 4,02 s.
- Tempo des Kontrolllaufs (kein A/B, nur Richtung; Vorgänger `validate_glm_prod2`): Prefill 8 687 Token tok/s (mehr ist besser) 2024 / 1949 / 2044 gegen 1947 / 1928 / 1962; Decode kurz tok/s 40,3 / 36,0 / 35,7 gegen 37,5 / 33,6 / 33,3 (ms/Token 24,8 / 27,8 / 28,0 gegen 26,6 / 29,8 / 30,0). Langkontext (ms/Schritt, tok/s): 31k 88,1 ms 52,1; 170k 96,5 ms 52,3, Prefill 78,58 s; 283k 102,4 ms 25,5, Prefill 133,73 s. Das A/B/A/B `s5d` bleibt die Beleggrundlage der Tempo-Aussage (Decode kurz +5,6 %, nach 14k +6,7 %, Prefill −4,2 %).
- Kontrolllauf 2 Maximalkontext (`validate_glm_prod_s5_max_2026-10-25.sh`, Beginn 11:23:56, Server bereit 11:35:31 = 11:35 min, Ende 11:44:40): 170k Prefill 78,67 s, 94,6 ms/Schritt, 38,4 tok/s; 283k 133,85 s, 102,8 ms/Schritt, 29,9 tok/s; **516 196 Token Prefill 251,63 s (≈ 2 051 tok/s), Decode 118,9 ms/Schritt, 25,2 tok/s**; danach Denken weiter getrennt (`reasoning` 135 Zeichen, Antwort `17 × 23 = 391`), Server bedienbar. (Das ttft 712 s der Aufwärmanfrage enthält die Bootwartezeit von llama-swap.) Frühere Produktion laut Anbindungsnotiz: 283k in 145 s, 516k in 273 s, also rund −8 % Prefill (kein A/B).
- Kosten: KV-Pool 645 277 statt 667 683 Token (−3,4 %), der Kontext 524 288 Token bleibt tragbar. Begrenzer bleibt Stufe 4 (7 Schichten mit Skalenspannweite > 31 behalten CSF + Raster).
- Messstörungen (alle ohne GPU, ohne Anfragen an 11435): Agent-Orc 11:01:30–11:02:15 (pytest, ein Kern) und 11:02:30–11:03:15, 11:26:42–11:27:08, 11:38:59–11:39:26 (Deploy mit npm-Build und pip, einige Sekunden mehrere Kerne); sie fielen in Boot und Nachlauf, der Kontrolllauf beurteilt Funktion und Qualität. AIfreds Sandbox-Lauf endete 11:01.
- Wartung: der eingebaute Textvergleich in `validate_glm_prod_s5_*.sh` (und im Vorgänger `validate_glm_prod_2026-10-25.sh`) zeigt gegen die Referenz E512 „gleich: False" ab Zeichen 0 — die Referenz stammt von vor dem Denkfeld-Fix; maßgebliche Referenz ist `validate_glm_prod2_2026-10-25/quality.json` (Skripte angepasst).
- Offen danach: Wendezeit 4,1 ms je Runde, Pool-Hebel (Raster nur ≤ 64 Experten), Upstream-Tag.

**Nachtrag 25.10. 10:45 (CET): GLM Fünf-Bit-Skalen mit Prefill direkt (5fef3ad60) — Vollmodell-A/B/A/B `s5d` bestanden: Prefill −4,2 %, Decode kurz +5,6 %, nach 14k +6,7 %, Texte bytegleich, KV-Pool −3,4 %. (Umstellung erfolgte 11:01, siehe oben.)**
- Lauf `ab_s5_2026-10-25.sh s5d S P S P` (Log `ab_s5_2026-10-25d.log`, Ergebnisse `ab_glm_s5_s5d/`): S = Baum `1Cat-vLLM-glm53-dev2` 5fef3ad60 (`_C` 490e1c9bbbc3: Fünf-Bit-Decode + Prefill in place, gemeinsames Raster wird freigegeben), P = Produktion 31f961300. Prefill 8 687 Token s (weniger ist besser) S 4,33 / 4,26 (Mittel 4,30) gegen P 4,51 / 4,46 (4,49); Decode kurz tok/s (mehr ist besser) S 35,51 / 35,20 (35,36) gegen P 33,35 / 33,60 (33,48); Decode nach 14k S 48,30 / 48,39 (48,35) gegen P 44,23 / 46,36 (45,30). KV-Pool Token S 645 277 gegen P 667 683; GPU-Spitze MiB (PCI 0..4) S 48139/30522/47623/30502/30282 gegen P 47503/30406/47799/29704/30442.
- Qualität (erster S-Arm): alle 8 Texte BYTEGLEICH zu `validate_glm_prod2` (31f961300), GSM8K-60 59/60, Annahmelänge 5,5109, 57,2 tok/s.
- Messstörung: AIfreds sandbox-install (CPU/RAM, keine GPU) lief 09:54–10:23 über S#1 und P#2; gestörte und ungestörte Arme stimmen überein (S 35,51/35,20; P 33,35/33,60), also unerheblich.
- Pool: Stufe 0 hat jetzt 2,72 GiB frei (vorher 2,54), der Pool blieb aber auf 645 277 → begrenzend ist Stufe 4 (letzte RTX): 4 Fünf-Bit-Schichten +16 MiB je Schicht gegen CSF, 6–7 CSF-Schichten (36, 40–44) halten weiter das gemeinsame Raster (453 MiB). Hebel (offen): Raster nur für ≤ 64 Experten und Prefill in Experten-Stücken (gibt ≈ 350 MiB auf Stufe 4 zurück), oder die Pool-Differenz (−3,4 %, 645k bleibt über den 524 288 Token Kontext) hinnehmen.

**Nachtrag 25.10. 09:20 (CET): GLM Fünf-Bit-Skalen (S5) — Vollmodell-A/B/A/B bestanden: Decode kurz +7,1 %, nach 14k +5,2 %, Prefill gleich, Texte bytegleich, KV-Pool −3,4 %. Produktion unverändert (Umstellung steht aus).**
- Zweig `moe-s5-scales` (Fork, 64cca01f4 auf fork-main-v3 31f961300; Baum `1Cat-vLLM-glm53-dev2`, `_C` 0f1125a06df1), A/B `ab_s5_2026-10-25.sh` Lauf `s5c` (Log `ab_s5_2026-10-25c.log`, Ergebnisse `ab_glm_s5_s5c/`), Reihenfolge S P S P, Produktionsarm = 31f961300 unverändert, beide Seiten mit kopierten Compile-Caches.
- Decode kurz tok/s (mehr ist besser) S 36,03 / 35,99 gegen P 33,64 / 33,59 (ms/Token 27,8 gegen 29,7); Decode nach 14k S 45,05 / 45,79 gegen P 44,18 / 42,12; Prefill 8 687 Token s (weniger ist besser) S 4,47 / 4,54 gegen P 4,42 / 4,56; KV-Pool Token S 645 277 gegen P 667 683; Boot s 541 / 552 gegen 645 / 506; GPU-Spitze MiB S 48139/30702/47877/30502/30722 gegen P 47503/30302/47799/29704/30322.
- Qualität (nur im ersten S-Arm): alle 8 Qualitätstexte BYTEGLEICH zur Produktionsvalidierung `validate_glm_prod2`; GSM8K-60 59/60 (nur Frage 12), Annahmelänge 5,5109 (Produktion 5,511), 15 721 Token, 59,77 tok/s.
- Zwei Fehlstarts davor (kein Datenverlust): 07:00 `encode_s5` ValueError bei Spannweite 36 > 31 (Scan des Checkpoints: Schichten 36, 40–44 haben Zeilen > 31, Schicht 43/44 bis 56); 08:01 AssertionError, weil bei vollständig umgewandelten Projektionen `_csf_planes` ein Tupel aus None blieb — behoben (64cca01f4), Klassentest `test_csf_experts_give_the_same_output_as_five_bit_planes` deckt es ab. 7 der 42 MoE-Schichten (36, 40–44) behalten die CSF-Planen und gewinnen nichts.
- Offen vor der Umstellung: Peuqui hat die Linie bestätigt (Empfehlung: erst Optimierungspaket fertig, dann Upstream-Tag). Der Gewinn ist kleiner als die Mikro-Hochrechnung (≈ −10 ms ≈ 11 %): −1,9 ms/Token = −6,7 % Zeit; Gründe: 7 Schichten ohne S5, V100-Kern langsamer als Raster-Kern.

**Nachtrag 25.10. 06:45 (CET): MoE-Kern-Arbeit begonnen (Zweig `moe-scheduled-rtx`, Baum `1Cat-vLLM-glm53-dev2`, 8be953b34, gepusht; `_C` 1a5fa8969213, noch ungemessen — GPUs warten auf AIfreds GPU-Orc-Tests). Produktion unverändert.**
- **Wendezeit der GLM-Runde vermessen** (nsys `glm53-prod-dflash2`, Aufnahme 3): Runde 87,35 ms = Stufen 81,6 + 4 Übergaben × ≈ 0,4 ms + **4,1 ms Wendezeit** nach dem Token-Broadcast der letzten Stufe: Stufe 0 bereitet die nächste Runde mit 119 Kleinkerneln vor (0,36 ms Rechenzeit, 3,8 ms Startlücken, CPU-gebunden); Ursache (Zeitpunkt des execute_model-Aufrufs) offen, braucht CPU-Trace (`VLLM_SM70_ASYNC_CPU_TRACE=1`). Übergaben: 5 getrennte NCCL-Aufrufe je Hop (34/92/9/8/30 µs).
- **Größter Hebel GLM-Decode: CSF-Skalen-Expansion ≈ 9–10 ms/Runde (11 %)** — Kern kann CSF nicht direkt lesen (16,8 % der Blöcke haben Ausnahmen) → neues Skalenformat **S5** (5 Bit/Skala, keine Ausnahmen; Gedächtnis `project_s5_scales_fused_decode_2026-10-25`): beim Laden umkodiert, Decode-Kerne RTX+V100 lesen in place. Gebaut + CPU-Tests grün, GPU-Tests und A/B/A/B stehen aus.
- **Prefill-Kachel-Scheduler** (Gedächtnis `project_moe_scheduled_kernel_2026-10-25`): persistenter m16n8k8-Kern über (Gruppe, 32-Zeilen-Chunk, Spaltenkachel) in L2-teilenden Bändern gegen das 1,45×-Gewichts-Wiederlesen; ungemessen.
- Reihenfolge der GLM-Decode-Hebel (aus dem Profil): S5 (−8…9 ms), Wendezeit (−3…3,5 ms), Übergaben packen (−0,5…1 ms), lm_head/Entwurf 8 Bit (−2…4 ms), MoE-Bandbreite 90 → 96 % (−2…3 ms).

**Nachtrag 25.10. 06:10 (CET): Integrationszweig `fork-main-v3` angelegt (= `glm53-prod` 31f961300, gepusht). Peuqui gibt den Neubau des MoE-Kerns frei.**
- Alle GLM-Zweige (`glm53-decode-opt`, `glm53-mxfp8-qpn8`, `glm53-turing-2026-10-21`, `glm53-flash-fp4local`) sind in `glm53-prod` enthalten, `glm53-csf-expand` per Cherry-Pick; `glm53-prod` liegt linear auf 25df27f15 (Produktionsstand DSv4/27B + 1 Testcommit) — es gab nichts zu mergen. `fork-main` (ee5813de2) ist veraltet (757 Commits hinter dem Produktionsstand), bleibt unberührt.
- Peuqui 25.10.: „Kern neu bauen … sowohl für RTX als auch V100 … wir gehen alle Hebel durch“. Der Experten-Pfad ist ein einziger (`Nvfp4SkinnySm70Experts`, Kern `skinny_moe_qpn_sm70.cu`) für NVFP4 (GLM) und MXFP4 (DSv4) → ein Kern bedient beide. Entwicklung im neuen Worktree auf `fork-main-v3`.
- Parameter (aus den Checkpoint-Köpfen): DSv4-Flash 284,3 Mrd gesamt (Experten 277,0, Rest 7,3), aktiv ≈ 13–14 Mrd; GLM-5.3-Flash 313 Mrd (321 mit MTP-Schicht; Experten 304,4), aktiv ≈ 17 Mrd.

**Nachtrag 25.10. 06:01 (CET): ncu-Profil des RTX-MoE-Handkerns an der echten DSv4-Schicht — Reserve ≈ −30 % MoE, nur mit neuem Kernaufbau. Produktion unverändert.**
- `triton-sm7x/ncu_moe_hand.py`, RTX 8000, 1020 Token, Schicht 5 (Gedächtnis `project_dsv4_moe_hand_ncu_2026-10-25`). Gleichmäßiges Routing: W13 5,60 / W2 3,07 ms (ncu-Takt 1,23 GHz; weniger ist besser), DRAM 71,6 / 66,7 %; Zipf 0,8 (wie das echte Routing): 6,43 / 3,50 ms, DRAM 76,8 / 71,9 %. Belegung 50 % (123 Register). Verkehr gegen den nötigen (W13 2,28 GB, W2 1,14 GB): gleichmäßig 1,18× / 1,20×, schief 1,45× / 1,48× — Gewichts-Wiederlesen der Schwergewichts-Experten.
- Gewinn nur mit Gewichts-stationärem Aufbau (kleine FP4-Kachel im Smem, Schleife über alle Zeilenblöcke des Experten): MoE ≈ −30 %, Stufe ≈ −12 %, Prefill ≈ −8 % End-zu-End, danach muss der V100-Kern nachziehen. Aufwand hoch → wartet auf Peuquis Priorisierung.

**Nachtrag 25.10. 05:58 (CET): DSv4-Chunk-Sweep am Mini-Checkpoint — 2048 bringt höchstens −3 %, 1536 ist langsamer; Chunk 1020/1024 bleibt (Produktion unverändert).**
- Mini8 PP2, A/B/C/A/B/C (`dsv4-mini/mini_chunk1.log`, Einträge `mini_entries_chunk.yaml`, Pool 3500 / 4700 / 5700). Prefill 150k s (weniger ist besser): 1024 15,13 / 15,24 · 1536 15,87 / 15,92 · 2048 14,92 / 14,78; 32k s: 2,94 / 2,98 · 3,08 / 3,08 · 2,90 / 2,88; Speicherspitze RTX / V100 MiB 18029 / 19176 · 18451 / 19498 · 18650 / 19737. Decode 8,3–10,1 ms/Token (Rauschen).
- Heißt: größere Chunks sind keine Reserve — selbst bei freiem V100-Speicher ≤ 3 %. Der große MoE-Posten (RTX-Handkern 13,4 s von ≈ 30 s je Stufe, 9,1 ms je Aufruf gegen 4,7 ms Untergrenze) ist nur mit einem grundlegend anderen Kernaufbau zu holen (Gedächtnis `project_dsv4_stage_levers_2026-10-23`). Nächster Schritt: frisches ncu-Profil des Handkerns an der echten Schicht (Mikrobench `triton-sm7x/bench_moe_skew.py`).

**Nachtrag 25.10. 05:45 (CET): DSv4 — Verdacht „Indexer-Puffer 40 × max_model_len kostet Speicher“ am Mini-Checkpoint widerlegt; nichts an der Produktion geändert (1addd22db bleibt).**
- Mini8 (PP2 V100+RTX, Chunk 1024, Pool 3500, `VLLM_DEBUG_WORKSPACE=1`), A/B/A/B mit der Korrektur `min(40, max_num_seqs)` (`dsv4-mini/mini_ws1.log`): Indexer-Eintrag im geteilten Workspace 387,72 MB gegen 10,67 MB, aber der Workspace ist ein einziger Puffer mit dem Maximum aller Nutzer — `forward_mqa` der Sparse-Attention wächst beim Prefill auf 997,75 MB und bestimmt ihn in beiden Armen. `memory.used`-Spitze (MiB, weniger ist besser) V100 18029 / 18027, RTX 19176 / 19174: kein Unterschied; Prefill 150k s 15,43 / 15,19 / 15,21 (warm, weniger ist besser), Decode 8,8–9,5 ms/Token Rauschen. Greedy-Tokens und -Logprobs gleich.
- Folge: Korrektur bleibt in den GLM-Zweigen (richtig, dort entscheidend); für DSv4 kein Gewinn, keine Umstellung. Gedächtnis `project_dsv4_indexer_buffer_no_gain_2026-10-25`.

**Nachtrag 25.10. 05:35 (CET): GLM-Produktion bis nahe Maximalkontext geprüft (Einheit `validate-glm-prod-max`, Baum 31f961300, Log `validate_glm_prod_max_2026-10-25.log`, Ergebnis `quality_2026-09-27/longctx-glm53-prod-final-max.json`).**
- Langkontext, Greedy, 400 Token Erzeugung, DFlash2 k = 7. Prompt in Token / erstes Token in s (weniger ist besser) / Schrittzeit je Runde in ms (weniger ist besser) / Decode in tok/s (mehr ist besser): 31 320 / (549,3: enthält den Kaltboot) / 93,7 / 43,9 · 169 693 / 83,1 / 102,7 / 51,8 · 283 230 / 141,1 / 109,2 / 28,1 · **516 196 / 265,4 (4:25 min, 1 945 tok/s Prefill) / 123,1 / 26,3**. Gegen den Stand vor dem CUDA-Kern (129,9 ms bei 516k) 5 % kürzere Runde. Danach Denkfeld-Kontrolle: Feld `reasoning` getrennt, Antwort in `content`. Kein Fehler im Log, kein Worker-Abbruch.
- Das Maximum 524 288 Token des Eintrags ist damit nicht nur gebootet, sondern mit einem 516k-Prompt durchlaufen (Pool 667 683 Token, 38,5 % belegt beim Prefill). GPUs danach frei; `Mini:AIfred-Intelligence` um 05:32 freigegeben (Bitte vom 24.10. 18:55 aufgehoben).

**Nachtrag 25.10. 05:15 (CET): nsys-Profil der GLM-Produktion und Chunk-Vergleich — Chunk 512 bleibt.**
- Profil (`nsys/glm53-prod-dflash2`, Auswertung im Gedächtnis `project_glm_dflash2_round_profile_2026-10-25`): Entwurfsrunde 88,7 ms = fünf serielle Stufen (Rechnen S0 25,5 / S1 11,1 / S2 11,2 / S3 10,4 / S4 25,2 ms) + ≈ 5 ms Übergaben, je Schicht ≈ 1,7 ms auf RTX und V100; MoE-Kern 52 % von S0 bei ≈ 90 % der Bandbreite; Prefill-Engpass die RTX-Stufen (S0 6,6 s, S4 5,5 s gegen 3,9 s je V100).
- A/B/A/B Chunk (`…dflash2p`, `…dflash2q`; Produktionscode, `--max-num-batched-tokens`): Prefill 8 687 Token s (weniger ist besser) 256: 6,61 / 6,35 · **512: 4,41 / 4,43 / 4,46 / 4,49** · 1024: 4,52 / 4,52; Pool Token 256: 686 998 · 512: 667 683 · 1024: 624 776; Decode kurz unverändert 33,6 tok/s. → 512 ist das Optimum (kleiner: Pipeline-Overhead je Chunk, größer: −2 % und −43k Token Pool).

**Nachtrag 25.10. 03:30 (CET): GLM-Produktion mit CUDA-Kern und Denkfeld-Fix abgenommen; Tag `verified-2026-10-25-glm53-csf` (31f961300), Zweig `glm53-prod` gepusht, `glm53-csf-expand` gepusht.**
- Validierung `validate-glm-prod2` (Produktionseintrag über llama-swap, Baum `1Cat-vLLM-glm53-prod`): Boot 573 s, Pool 667 683 Token, Spitzen `memory.used` MiB (PCI 0..4) 47503 / 30486 / 47799 / 29786 / 30506; Prefill 8 687 Token 4,46 s; Decode kurz 33,60 tok/s; Prefix-Cache 62 372 Token: 31,29 s → 4,87 s (55 296 gecacht), nächste Runde 4,23 s; GSM8K-30 29/30, Annahme 5,4608, 55,19 tok/s.
- **Denkfeld behoben und am Server belegt:** Standard-Request und Stream liefern das Denken im Feld `reasoning`, die Antwort in `content` (vorher alles in `content`); `enable_thinking: false` trennt weiterhin nichts ab, weil das GLM-Template das Denken nie abschaltet. Robustheitstest **5 von 5** (Denkfeld, Werkzeugaufruf, zwei gleichzeitige Anfragen 23,9 s / 27,1 s, Abbruch und Weiterbetrieb 2,6 s, Denkmodus-Prüfung).
- Alle acht Qualitätstexte inhaltlich gleich zu Arm E (nach Entfernen der Trenner `---`/`</think>` und Leerraum, wegen der Feldaufteilung), Tokenzahlen identisch (773, 1500, 644, 1213, 259, 460, 306, 450).
- Die Langkontext-Stufe der Validierung brach ab (Sonde kannte das Stream-Feld `reasoning` nicht; repariert 03:25). Langkontext der Produktionsbasis: Arm H (dev2, identischer Code) 94,0 / 101,7 / 109,2 ms bei 31k / 170k / 283k; nahe Maximum (516k) zuletzt mit E/G/D gemessen (129,9 ms).

**Nachtrag 25.10. 03:15 (CET): CUDA-Kern für die CSF-Skalen-Expansion abgenommen und in den Produktionsbaum übernommen.**
- A/B/A/B `…dflash2n` (Arme E = Dev-Baum mit Triton-Expansion, H = dev2 mit `csf32_expand_sm70.cu`; beide mit Produktionskonfiguration, Chunk 512, `--max-model-len 524288`): Decode kurz tok/s (mehr ist besser) E 32,32 / 32,28, **H 33,64 / 33,61 (+4,1 %)**; Prefill 8 687 Token s (weniger ist besser) E 4,59 / 4,53, **H 4,43 / 4,43 (−2,8 %)**; Decode nach 8,7k Kontext E 42,68 / 37,35, H 41,97 / 45,95 (verrauscht); GSM8K-60 (nur H) 55,72 tok/s gegen 53,35 tok/s (E aus `…dflash2j`), 282,1 s gegen 294,7 s (−4,3 %) für dieselben 15 721 Tokens; Langkontext Schrittzeit je Runde ms E 96,4 / 104,4 / 119,1, H 94,0 / 101,7 / 109,2 (31k / 170k / 283k), Zeit bis zum ersten Token s E 16,7 / 85,5 / 144,8, H 16,3 / 83,3 / 141,3 (−2,5 %).
- **Parität:** alle acht Qualitätstexte (1500 Token) byteweise gleich zu E, alle 60 GSM8K-Antworten mit derselben Tokenzahl und demselben Ergebnis (59/60, nur Frage 12), Annahmelänge exakt gleich (5,510869565).
- Produktionsbaum `1Cat-vLLM-glm53-prod`: vier Commits aus dev2 per Cherry-Pick (`d975ae5f3` Tests, `db216c203` CUDA-Kern, `ea42af1be` Doku, `31f961300` Ausnahmen im Kern), `_C` d2ec8b995892 und die neu gebauten Bibliotheken aus dev2 kopiert; Validierung (`validate-glm-prod2`, inkl. Denkfeld- und Robustheitsprüfung) läuft. Tag erst nach Abnahme.

**Nachtrag 25.10. 03:10 (Uhrzeit CET nach der Umstellung 02:10): GLM-Produktionseintrag — Robustheitstest 4 von 5, Denkfeld-Fehler gefunden und per Konfiguration behoben.**
- Robustheitstest (`prod_robustness_probe.py`, Eintrag `GLM-5.3-Flash-NVFP4-DFlash2-vllm`): Werkzeugaufruf ok (`get_weather {"city": "Hamburg"}`), zwei gleichzeitige Anfragen ok (24,8 s und 28,0 s, die zweite wartet), Abbruch mitten in der Erzeugung (135 Zeilen) und danach normale Antwort nach 2,6 s ok.
- **Befund:** Ohne `chat_template_kwargs` im Request kam das Denken samt `</think>` im Feld `content` an (Feld `reasoning` leer). Ursache: der Fork setzt serverweit `default_chat_template_kwargs = {"enable_thinking": false}` (`vllm/entrypoints/openai/cli_args.py:97`, aus 1Cats Qwen3.8-Beitrag #403); damit wählt `glm45` (= `DeepSeekV3ReasoningWithThinkingParser`) die Identity-Variante und trennt nichts. Das GLM-Template hängt `<think>` immer an (kennt `enable_thinking` nicht): `enable_thinking: false` im Request schaltet das Denken NICHT ab, es schaltet nur die Trennung aus. Mit `enable_thinking: true` oder `thinking: true` trennt der Parser sauber (Feld `reasoning`, `content` nur die Antwort; auch gestreamt zu prüfen).
- **Behebung:** `--default-chat-template-kwargs '{"enable_thinking":true}'` im Produktionseintrag (Eintragsdatei `glm53_prod_entry_2026-10-25.yaml` und installierte Config; Sicherung `config.yaml.vor-glm-reasoning-2026-10-25`). Die Modellausgabe ändert das nicht, nur das Parsen. **Nachweis am laufenden Server steht aus** (nächster Produktions-Boot: `reasoning_debug_probe.py` und `prod_robustness_probe.py`). Hinweis für die AIfred-Anbindung: Denken lässt sich beim GLM-Template nicht abschalten.

**Nachtrag 25.10. 02:30: GLM-5.3-Flash — PRODUKTIONSEINTRAG `GLM-5.3-Flash-NVFP4-DFlash2-vllm` ABGENOMMEN (Validierungs-Boot über llama-swap, Baum `1Cat-vLLM-glm53-prod` = 9c3e09130, Tag `verified-2026-10-25-glm53-dflash2`, Zweig `glm53-prod` gepusht).**
- Boot 8:07 min (Gewichte 486 s auf Stufe 0), Pool 667 683 Token, Spitzen `memory.used` MiB (PCI 0..4) 47515 / 30606 / 47809 / 29908 / 30628.
- **Alle acht Qualitätstexte (1500 Token) byteweise identisch zu Arm E** des Haupt-Vergleichs (gleicher Code, gleiche Konfiguration, kopierte Compile-Caches); GSM8K-30: 29/30, Annahmelänge 5,4608 (E: 5,4608, deterministisch), 53,17 tok/s; Prefill 8 687 Token 4,60 s; Decode kurz 32,31 tok/s, nach 8,7k 41,90 tok/s; Schrittzeit je Runde 99,6 / 102,3 / 113,2 ms bei 31k / 170k / 283k Prompt.
- **Prefix-Cache funktioniert mit Mamba-Hybrid und Entwurf** (`prefix_cache_probe.py`, 62 372 Token Verlauf): erste Anfrage Zeit bis zum ersten Token 32,06 s; dieselbe Anfrage 4,97 s (55 296 Token aus dem Cache, 6 Blöcke zu 9 216); nächste Runde (gleicher Verlauf, andere Frage) 4,31 s. Granularität 9 216 Token (Block = Mamba-Seite).
- Offen: AIfred-Anbindung (Name des Modells, Kontextlänge 524 288, Denkmodus), Peuquis Freigabe; Bau und Messung des CSF-Expansionskerns (dev2).

**Nachtrag 25.10. 02:10: GLM-5.3-Flash — Baseline ohne Entwurf gemessen: DFlash2 ist bei gleicher Genauigkeit 2,29-mal schneller (GSM8K-60). Produktionseintrag installiert, Validierungs-Boot läuft.**
- Arm D (kein Entwurf, 13,7,7,7,11, sonst wie E; Lauf `…dflash2m`, nach dem Backup nachgeholt): KV-Pool 1 167 414 Token (E: 667 683, die letzte Stufe trägt keinen Entwurf); Prefill 8 687 Token 4,26 s (2 038 tok/s; E 4,54 s, der Entwurf kostet +6,6 %); Decode kurz 24,02 tok/s (41,6 ms/Token), nach 8,7k Kontext 23,73 tok/s (42,1 ms/Token); GSM8K-60: **59/60**, 23,26 tok/s (16 028 Tokens); Schrittzeit je Token bei 31k / 170k / 283k / 516k Prompt: 43,4 / 49,2 / 56,0 / 69,6 ms (14,4 tok/s bei 516k); GPU-Spitzen MiB (PCI 0..4) 43339 / 30292 / 47511 / 30316 / 29552.
- Vergleich E gegen D (Einheiten tok/s, mehr ist besser): GSM8K-60 53,35 gegen 23,26 (**×2,29**, bei gleicher Genauigkeit 59/60), Decode kurz 32,3 gegen 24,0 (×1,34, Kurzprompt mit niedriger Annahme), nach 8,7k 44,1 gegen 23,7 (×1,86), Langkontext-Sonde 41,8 / 29,4 / 25,2 / 24,8 gegen 23,0 / 20,3 / 17,9 / 14,4 (×1,8 / 1,45 / 1,41 / 1,72). Kosten: Prefill +6,6 %, Kontext 667k statt 1 167k Token.
- Produktion GLM: Eintrag `GLM-5.3-Flash-NVFP4-DFlash2-vllm` in `~/.config/llama-swap/config.yaml` (Gruppe main, Sicherung `config.yaml.vor-glm-prod-2026-10-25`), eingefrorener Baum `1Cat-vLLM-glm53-prod` (Zweig `glm53-prod`, Commit 9c3e09130, Bibliotheken aus dem Dev-Baum, `_C` c6f6b90fc7ef), Triton-Kopie `~/.cache/triton-sm7x-glm-prod-2026-10-25`, Entwurf lokal `/home/mp/models/GLM-5.3-Flash-DFlash2-Drafter-1.2B-BF16-release-7d74cdd`, Caches `*-glm53-prod-2026-10-25` (Kopien der getesteten); Skripte `make_glm_prod_tree_2026-10-25.sh`, `install_glm_prod_entry_2026-10-25.sh`, `validate_glm_prod_2026-10-25.sh`. Der alte Eintrag `GLM-5.3-Flash-NVFP4-MTP-vllm` (TP2×PP2, 8k) bleibt unangetastet.
- Mini-Fenster: Borg-Systembackup sonntags 01:00 (liest die Systemplatte), Auto-Reboot Mo/Mi/Fr 04:30, Zeitumstellung 25.10. 03:00 (siehe Gedächtnis `reference_mini_cron_backup_reboot_windows`).

**Nachtrag 25.10. 01:30: GLM-5.3-Flash — DFlash2 auf PP5 besteht den GSM8K-Maßstab der Referenz (59/60, Annahmelänge 5,51); G (qualifizierte Verifikations-Schalter) bringt keinen messbaren Gewinn. Produktion unverändert.**
- Haupt-Vergleich `…dflash2j` (Dev-Baum 9c3e09130, Chunk 512, `--max-model-len 524288`, Einbettungs-Offload; Arm D fiel durch meinen nvcc-Lauf aus und wird nachgeholt). A/B/A/B E, G, E, G, Einheiten: Decode kurz tok/s (mehr ist besser) E 32,28 / 32,25, G 32,74 / 32,94; Decode nach 8,7k Kontext E 44,05 / 44,48, G 42,65 / 43,98; Prefill 8 687 Token s (weniger ist besser) E 4,56 / 4,54, G 4,56 / 4,53. G ist im Kurztest +1,8 %, nach 8,7k −2 %, im GSM8K +2,2 % — kein einheitlicher Gewinn, Texte weichen stärker ab (nicht bitgleich zu E) → **E bleibt, G nicht übernehmen** (KISS, nichts Unbelegtes).
- GSM8K-60 (temperature 0, Max reasoning, 1024 Token): E **59/60**, Annahmelänge 5,511, Positionsraten 0,920/0,813/0,719/0,622/0,554/0,471/0,411, 53,35 tok/s (Rundenzeit 103,3 ms); G 59/60, 5,483, 54,53 tok/s (100,6 ms). Einzige falsche Frage in beiden: Nr. 12 (mehrdeutig, dieselbe wie im Referenz-Audit). Referenz-Gate Annahme ≥ 4,85, Referenz 5,53 und 59/60: erfüllt.
- Langkontext (Schrittzeit je Runde ms, weniger ist besser; Prompt 31k / 170k / 283k / 516k): E 96,4 / 104,4 / 119,1 / 129,9; G 94,2 / 100,3 / 110,7 / 127,1; Prefill 1 880–1 990 tok/s bis 516k (ttft 273 s bei 516 196 Token).
- Qualität (1500 Token, von Hand gelesen, Arm E): Viertakt, 84 km/h, Kaunda-Zurückweisung ohne Erfindung, Logik, `+ 1`-Fehler samt Leerlistenhinweis, zwei Sätze Photosynthese, drei Sätze Rayleigh: korrekt; die Primzahl-Antwort steckt bei 1500 Token noch im Denkteil.
- GPU-Spitzen `memory.used` MiB (PCI 0..4): 47515 / 30408 / 47809 / 29712 / 30452. STT-Suite seit 25.10. 00:21 neu (`/gpu/release` statt `/unload`), belegt keinen GPU-Speicher.

**Nachtrag 24.10. 23:30: GLM-5.3-Flash — DFlash2 auf PP5 bootet mit 524 288 Token Kontext, Annahmelänge 5,46–5,61 (Gate 4,85), 51–54 tok/s im GSM8K. Produktion unverändert.**
- Voraussetzung waren drei Speicher-/Hardware-Funde, alle im Dev-Zweig `glm53-decode-opt` (gepusht bis 9c3e09130): MLA-Profil-Simulation von `kv_b_proj` entfällt für Sparse-Implementierungen (4342ad6b6), Indexer-K-Puffer an `min(40, max_num_seqs)` gebunden (9c3e09130), Einbettung per UVA in den Host (16d886e8d). Grenze: `persistent_topk` (RTX: 72 SMs × 8 909 Einträge) begrenzt die Max-Länge auf ≈ 641k; Test-Einträge `--max-model-len 524288`.
- Arm E (RTX zuletzt, 0,1,4,3,2 / 14,7,7,7,10, FA2-Entwurf): KV-Pool 667 683 Token; Prefill 8 687 Token 4,55 s; Decode kurz 32,33 tok/s, nach 8,7k 40,36 tok/s; GSM8K-30: 28/30, Annahmelänge 5,461, Positionsraten 0,917…0,407, 51,64 tok/s; Schrittzeit je Runde 96,7 / 102,8 / 111,6 ms bei 31k / 170k / 283k Prompt (Prefill 1 870–1 990 tok/s auch bei 283k).
- Arm F (V100 zuletzt, 0,1,3,2,4 / 14,7,7,11,6, `FLASH_ATTN_V100`-Entwurf): KV-Pool 597 105; Decode kurz 37,15, nach 8,7k 45,25 tok/s; GSM8K-30: 28/30 (dieselben Fragen 12 und 17 falsch), Annahmelänge 5,614, 54,31 tok/s; Schrittzeit 100,0 / 105,0 / 114,1 ms. Letzte Stufe V100 hat nur ≈ 0,8 GB Luft (Spitze 31 934 MiB). Kein klarer Vorteil gegenüber E (Schrittzeit bei langem Kontext minimal schlechter, Pool −10 %).
- GSM8K 12 (12 statt 13 Jahre: bekannte Mehrdeutigkeit) und 17 (LaTeX `57{,}500` → Referenz-Regex liest 500: Auswertungsfehler, Client trennt seit 23:25 `{,}`/`\,` ab); Vergleich gegen Lauf ohne Entwurf steht aus.
- Offen: Arm G (E + qualifizierte Verifikations-Schalter), dann A/B/A/B ohne Entwurf gegen E mit GSM8K-60, Qualität und Langkontext; CSF-Expansionskern (dev2, im Triton-Interpreter byteweise gleich) auf der GPU messen.

**Nachtrag 24.10. 22:15: GLM-5.3-Flash — DFlash2 läuft auf PP5; KV-Kontext, Sparse-MLA-Buchhaltung und Einbettungs-Offload. Produktion unverändert (GLM hat noch keinen Produktionseintrag).**
- Versuch 5 (Dev-Baum, 14,7,7,7,10, k = 7, Draft-Attention `FLASH_ATTN` FA2, Draft-KV `auto`) bootete in 8:05 min: Decode kurz 32,40 tok/s (30,9 ms/Token) gegen 23,58 (42,4 ms) ohne Entwurf, Decode nach 8,7k Kontext 42,78 tok/s, Prefill 4,58 s (ohne Entwurf 4,34 s), Annahmelänge je Runde 2,7–4,4; ein Boot, kein A/B/A/B, Texte noch nicht gelesen. Referenz der Design-Doku (TP4/PP2, GSM8K, temperature 0): Annahmelänge 5,53, Gate ≥ 4,85, 59/60 richtig — unsere Kurzprompts sind damit nicht vergleichbar; Maßstab ist `~/.cache/bench-scripts/gsm8k_api_client.py` (60 Fragen, Daten `data/gsm8k/`).
- KV-Befund: mit k = 7 braucht jede Anfrage 6 Mamba-Gruppen × (2+k) = 54 feste Pool-Blöcke (Gruppenzahl global, erzwungen von Stufe 3 mit 1 MLA : 6 KDA), auf Stufe 0 (15,29 MB je Block) nur 0,85 GiB frei → Einzelkontext ≈ 37k statt ≈ 900k. Rechenmodell `scratchpad/kv_partition_model.py`.
- URSACHE der „festen Aktivierungsspitze“ von 1,07 GB je Karte gefunden: der Profil-Lauf simuliert für MLA die Ausgabe von `kv_b_proj` über den Kontext (`chunked_prefill_workspace_size` × 64 Köpfe × 512 × 2 B = 1 GiB bei Max-Länge 16k, 4 GiB ab 64k); Sparse-Implementierungen laufen nur über `forward_mqa` und brauchen das nie. Boot mit `--max-model-len 262144` scheiterte daran mit OOM im Profil-Lauf der letzten Stufe. Fix `4342ad6b6` (lokal, `glm53-decode-opt`): Simulation nur für nicht-sparse Implementierungen.
- Einbettung (1,18 GiB) per UVA in den gepinnten Hostspeicher: `--cpu-offload-gb 1.4 --cpu-offload-params embed_tokens`, `Glm5NextModel` schickt `embed_tokens` durch `get_offloader().wrap_module` (`16d886e8d`, lokal). Rauchtest RTX/V100 bitgleich, im CUDA-Graph; 8 Token +20 µs, 512 Token +1,24 ms. Stufe 0 lud danach 43,19 statt 44,37 GiB, Stufe 4 42,21 statt 43,4 GiB.
- Regel „Vorab-Quellprüfung vor jedem Boot“ (Peuqui): Projekt-CLAUDE.md, Werkzeug `~/.cache/bench-scripts/scan_arch_gates.sh`. Die SM70-Beschleuniger des DFlash2-Pfads (sparse Zielverifikation, Kontext-Graph/Tail, Greedy-Verify) greifen nur bei `== (7, 0)`; auf der RTX-Letztstufe läuft der exakte allgemeine Pfad.
- Boot-Falle: Swap-Sturm (17 GB Swap belegt) ließ das Laden von 6 auf 12 min wachsen; Orchestrator beendet nach einem Worker-Fehler jetzt auch die Qualitäts- und Langkontext-Stufen (sonst lud llama-swap das Modell neu).
- Läuft: Unit `ab-glm-dflash2g` (Arme E512 = RTX zuletzt, F512 = V100 zuletzt `CUDA_VISIBLE_DEVICES=0,1,3,2,4`, Partition 14,7,7,11,6, Draft-Attention `FLASH_ATTN_V100`; `--max-model-len -1` = Auto-Anpassung; Qualität + Langkontext-Sonde), Log `ab_glm_dflash2_g_2026-10-24.log`.

**Nachtrag 24.10. 01:35: DSv4-A/B woa3 (`dsv4-wo-a-grouped` + Tuning-Einfrieren, a082b8d19) gegen Produktion f21d1c564 durch. Produktion unverändert.**
Vorgeschichte: 24.10. 00:16 Stromausfall mitten in der ersten woa3-Reihe (Ursache: 4-A-Glassicherung in einem Zwischenstecker vor Mini + eGPU-Netzteilen,
von Peuqui entfernt, Volllast wieder frei); Neustart 00:41 (fünfte Karte 0a:00.0 fiel beim ersten Treiber-Probe vom Bus, kam per pciehp sofort zurück),
Reihe komplett neu 00:48:35–01:31:05 (42:30 min), Kaltlauf nur Boot + Greedy, dann Prod/Fork/Prod/Fork. Log `ab_woa3_2026-10-24.log`, Abbruch-Log `…abgebrochen-0016.log`.
Fork-Arm: `--kernel-config '{"triton_sm7x_tensor_cores":true,"sm70_fp8":{"native":{"fp8_tune_small_shapes":true}},"sm70_runtime":{"freeze_tuning_after_warmup":true}}'`.
- **Decode** (Schritt ms, weniger ist besser / tok/s aus dem Log, mehr ist besser; Prod a/b → Fork a/b): lang 66,9/67,8 ms → 63,2/63,2 ms (44,5/43,8 → 47,0/50,5 tok/s,
  Annahme/Runde 2,97/2,96 → 2,97/3,19); prosa 59/59 → 55/55 ms (55,4/55,5 → 55,7/55,7 tok/s — Schritt kürzer, tok/s gleich: nicht aufgeklärt); code 62/62 → 58/58 ms
  (72,6/72,7 → 80,7/80,8 tok/s); edit 67/67 → 63/63 ms (84,8/84,5 → 90,3/89,7 tok/s); 178k 81,8/82,6 → 78,9/78,2 ms (43,9/45,2 → 47,3/47,2 tok/s);
  287k 88,2/88,6 → 84,5/85,1 ms (36,5/35,2 → 36,9/36,4 tok/s).
- **Prefill** (s, weniger ist besser): 178k 41,23/41,13 → 41,10/41,13; 287k 73,70/73,69 → 73,72/73,75 (gleich). 35,7k, kalt nach Boot: Prod in allen vier Läufen 7,0 s;
  Fork in BEIDEN Läufen die ersten zwei 9,2 und 8,4 s, danach 7,0/7,0 s — „Tuning nach dem Warmup einfrieren" (Journal: „0 measured records") behebt es NICHT; Triton-JIT-Warnungen
  in beiden Armen identisch (13 Kernel), also nicht die Ursache. Ursache offen.
- **Speicher** (MiB je Karte, Spitze Messung, weniger ist besser): V100 +6 (32098 → 32104; 32138 → 32144), RTX gleich (39573 / 47625).
- **Qualität** von Hand gelesen: 5 von 8 Antworten nicht wortgleich zur Produktion (motor „schiebt" statt „drückt", prime andere, richtige Funktion, zug „41/12 h (oder 3,4167 h)",
  code_bug mit Zahlenbeispiel, english anderer Schlusssatz), alle inhaltlich richtig und gleichwertig (84 km/h, +1 entfernt, Rayleigh); kuanda (zurückgewiesen), logik, summary
  wortgleich. Greedy: Fork 1 von 3 identisch zur Referenz, die anderen weichen je an einer Stelle ab (Punkt nach „number", „Also Fahrzeit =" statt „Also:"), Fork a = Fork b wortgleich.
  Erwartbar: eine gruppierte GEMM statt acht einzelner summiert in anderer Reihenfolge.
- **Entscheidung:** nicht umgestellt — Decode besser, aber die ersten zwei langen Prefills nach jedem Boot +2,2/+1,4 s. Offen: Ursache suchen oder den einmaligen Boot-Zuschlag
  gegen −6 % Schritt (code +11 % tok/s) abwägen (Peuqui).
Nebenbefund: Qwen3VL-30B-Einträge nach dem Mount-Ausfall von `/mnt/speicher` vom Autoscan entfernt, 01:31 per Patch zurück (`bench-scripts/qwen3vl30b_restore/`).

**Nachtrag 24.10. 19:20: GLM-5.3-Flash — MXFP8 bleibt 8 Bit im QPN8 (Zweig `glm53-mxfp8-qpn8`, Fork gepusht: 768d1a31b, df65c5ab1, c213a336e). Produktion unverändert (GLM hat noch keinen Produktionseintrag).**
- **Befund:** Der QPN8-MXFP8-Python-Kern (4417a4c04) hatte keinen nativen Unterbau (`fp8_qpn8_prepare_sm70` kannte nur Kanal- und 128×128-Blockskalen). Außerdem schaltete die KDA-Schicht
  die Quantisierung im Konstruktor ab, Phase 1 wirkte daher nur auf die dichten MLPs.
- **Umsetzung:** dritter Skalenmodus [K/32,N] fp16 mal 256 als Template-Parameter `RowGroupScales` (Default false, vorhandene Pfade unverändert): Prepare, Dequantisierung, GEMV M ≤ 8 (Split 8/12/16);
  Turing-Tensorkern-GEMM `fp8_qpn8_mma_sm75` mit denselben Skalen für M 9–512; Exponentenbereich 95–134 (Zweierpotenz mal 256 in fp16 exakt bis 2^-24; belegt am Checkpoint: q/k_proj haben 0,02 %
  der Blöcke bei 102–104, Dequantisierung bitgleich zum Lade-Entpacken, V100 und RTX). Python: MXFP8 in `quantized_layers` → `ModelOptMxFp8LinearMethod`, `dequantize_mxfp8_weight_pairs(keep_quantized=)`
  mit Prädikat aus den gebauten Modulen, KDA teilt q/k/v (MXFP8) von b/f_a/g_a (BF16), solange die exakten fp16-Pfade (TP4/TP8, per Umgebung) nicht aktiv sind.
- **A/B/A/B (19:10–19:50, `ab_glm_mxfp8_2026-10-24/` Arm A512#1 und `ab_glm_mxfp8_2026-10-24b/`, Log `ab_glm_mxfp8_2026-10-24b.log`, Skript `run_ab_glm_mxfp8_2026-10-24.sh`,
  Client `glm_ab_client.py`; Mess-Prompt 8 687 Token, Decode 192 Token greedy, A = 0b8b98c4f mit gleichem `_C`, B = c213a336e):** Decode kurz A 17,39/17,38 tok/s (57,5 ms/Token) gegen B 19,97/19,96
  tok/s (50,1 ms/Token) = **+14,8 % tok/s, −12,9 % ms/Token**; Decode nach 8,7k Kontext 17,25/17,26 gegen 19,73/19,75 tok/s (+14,4 %); Prefill 4,25/4,21 s gegen 4,33/4,34 s (**+2,5 % Zeit**, mit
  dem Tensorkern-Pfad der RTX; V100-Stufen entpacken noch je Chunk). KV-Pool 41 506 → 119 057 Token (Chunk 512), 31 675 → 109 226 (Chunk 1024). **Chunk 1024 ist langsamer als 512** (Prefill A 4,76 s,
  B 4,89 s; Decode gleich) → Chunk 512 bleibt, 256 offen (weniger PP-Blase, weniger Aktivierungsspeicher). Speicherspitzen je Karte (MiB, PCI 0–4) B512: 44 867/30 164/47 053/30 674/29 706 und
  44 097/29 910/47 053/29 956/29 546; A512: 44 977/30 362/47 195/30 264/30 422 und 45 399/30 602/47 739/30 604/30 422.
- **Messung vorab (Einzelläufe nsys, GLM PP5 13,7,7,7,11):** KV-Pool 41 506 → 119 057 Token (verfügbarer KV-Speicher der engsten Stufe 2,81 → 4,38 GiB); Gewichte je V100 27,91 → 27,2–27,3 GiB,
  RTX 42,41/44,69 → 40,84/43,75 GiB; Decode-Rechenzeit ohne NCCL (128 Token, Summe der Stufen) 7 294 → 6 397 ms (−12,3 %); Decode kurz 7,93 → 7,08 s; Prefill 14 038 Token 7,55 → 8,11 s
  (Entpacken je Chunk; der MMA-Pfad c213a336e senkt das auf der RTX). Kern gegen cuBLAS-fp16 auf echten Gewichten: Decode 0,64–0,70×, ncu RTX 89–92 %, V100 78 % der DRAM-Spitze (Kern ausgereizt).
  Qualität: acht Fragen nach jeder Stufe von Hand gelesen, in Ordnung (Texte weichen vom Ausgangslauf ab: andere Rundungsreihenfolge der dichten MLPs/Projektionen).
- **Fehler von mir:** Während der A/B-Reihe habe ich den Mess-Baum bearbeitet (CSF-Umbau, 19:02); Arm B512#2 lief damit und wurde verworfen, Reihe neu gestartet; Entwicklung läuft jetzt im Worktree
  `1Cat-vLLM-glm53-dev` (Zweig `glm53-decode-opt`). Regel im Gedächtnis (`feedback_no_edits_in_measured_tree_during_ab`).
- **Decode-Anatomie (V100, KDA-Schicht 951 µs):** CSF-Entpacken 153 µs (latenzgebunden: 192 bzw. 16 Programme), Gruppierung 86 µs (≈ 19 kleine Torch-Kerne), Router-GEMVs 36, Kombination 26, KDA-Elementweise 43;
  MLA-Schicht ≈ 1,3 ms mit ca. 400 µs fp16-GEMVs (o_proj 181, q_b 100). Weg: CSF-Parallelisierung, Routing-Kernel, MLA q_b/o_proj als QPN8-Block-FP8 (Code im Dev-Baum, GPU-Test steht aus).
- Zurückgestellt: lm_head als MXFP8 (Spec-Decode-Pfade lesen `lm_head.weight`), V100-Tensorkern-Prefill für Zeilengruppenskalen, M 9–16 in der V100-Schleife.

**Nachtrag 24.10. 15:30: Platz aufgeräumt (Peuqui: „räum die Platzfresser auf, sofern sie nicht mehr genutzt werden“): Systemplatte 54 → 107 GB frei (88 % belegt).**
- Gelöscht (jeweils vorher: kein Verweis in der llama-swap-Config, kein laufender Prozess, `readlink -f` im erwarteten Ordner): 166 Triton-Experiment-Caches `~/.cache/triton-cache-sm7x-*` (31,6 GB, Skript
  `cleanup_triton_experiment_caches_2026-10-24.sh`), die Fork-Arm-Quellcaches `vllm-routes-2026-10-23`, `vllm-routes1024-2026-10-23`, `torchinductor-routes-2026-10-23`, `triton-cache-routes-2026-10-23`,
  `triton-cache-prodcheck-2026-10-23`, `triton-mhc-sm7x`, `vllm-mini-routes-2026-10-23` (4,9 GB; die Kopien `*-tpo-2026-10-23` und `*-prod-2026-10-24` bleiben), nsys: alle 86 `*.qdstrm`-Zwischendateien (2,1 GB) und
  die durch spätere Profile derselben Einträge überholten Ordner bis 18.10. (20 Stück; übrig 20 Ordner, 5,0 GB), Bibliotheks-Sicherungen von vor drei und mehr Umstellungen in `~/.cache/prod-switch-2026-09-29/`
  (`_C-vor-2026-10-18-plewindow`, `_C-vor-2026-10-20-qpn8turing`, `_C-vor-2026-10-21-moegrid`, `aot-27b-vor-2026-10-21`, `flash_attn_v100-vor-2026-10-18`; 2,5 GB; übrig `so-vor-2026-10-23-routes`,
  `so-vor-2026-10-24`, `so-vor-2026-10-24-tfreeze`), drei veraltete Worktrees `1Cat-vLLM-bisect`, `1Cat-vLLM-sm75`, `1Cat-vLLM-qsa-turing` (je HEAD auf einem Remote-Zweig; nur `flash_attn_v100/` war nicht verfolgt).
- Bleibt: `~/.cache/vllm` und `~/.cache/torchinductor` (Standard-Cache der Einträge ohne eigenes `VLLM_CACHE_ROOT`: Flash-Next, GLM, Qwen3-0.6B), `huggingface` (25 GB), `ccache`, `triton-build-home`,
  `vllm-upstream-pr` (fester Checkout für Upstream-PRs, davon 9 GB `.venv`), `triton-sm7x`, `flash-attention-sm75`, `1Cat-vLLM-glm53` und die PR-Worktrees `1Cat-vLLM-pr-*`.
- Erinnerung: Der Autoscan von `llama-swap.service` räumt Einträge und Symlinks auf, wenn `/mnt/speicher` beim Dienststart fehlt (so am 24.10. 00:28) — dagegen hilft `RequiresMountsFor=/mnt/speicher` (Systemeinstellung, braucht Peuqui).

**Nachtrag 24.10. 14:00: DSv4 nach der Umstellung neu vermessen (Stufenprofil) und Chunkgröße gesweept — Chunk 1020 bleibt. Produktion unverändert (1addd22db).**
- **Stufenprofil** `profile_stages_ds_2026-10-24.log`, `nsys/ds-tfreeze-1024/` (150 029-Token-Prefill, drei Aufnahmen): Prefill 33,87 s (am 23.10. 03:35 mit der alten Produktion 65,4 s), Decode lang 128 Token in 4,46 s,
  kurz 2,31 s. Rechenzeit je Stufe ohne NCCL-Wartezeit (s; weniger ist besser): S0 RTX 31,7, S1 V100 28,9, S2 V100 29,5, S3 V100 29,3, S4 RTX 31,6; NCCL-Wartezeit 2,0 / 6,2 / 5,7 / 8,7 / 2,5. Die RTX-Stufen bremsen
  (≈ 8 % über den V100) — ein Hebel nur auf den V100 (z. B. V100-wo_a fp16, −1 s je V100-Stufe, +270 MB VRAM) verkürzt den Prefill daher kaum und ist gestrichen.
- **Familien** (Anteil an der Stufen-Rechenzeit): Skinny-MoE 40–43 % (13,5 / 11,5 / 11,5 / 11,6 / 12,0 s); `_prefill_index_scores_kernel` 2,9–3,7 s (9–12 %, wächst mit dem Kontext überproportional);
  fp16-GEMMs der Projektionen 2,6–2,8 s (≈ 9 %); `_selected_scores` + `_selected_pv` zusammen ≈ 2,9–3,1 s (≈ 9 %); fp8-Dequant vor cuBLAS 0,71 s (V100) / 1,2 s (RTX) (2–4 %, in jedem Chunk wiederholt);
  `_sink_softmax` 0,56–0,73 s, mHC-Kerne 0,9–1,3 s.
- **Chunk-Sweep** (`prefill_probe_2026-10-24.log`, Tag ppv12…ppv17, Prefill 35,7k, erste vier Prompts): `--max-num-batched-tokens 1536` mit Pool `--num-gpu-blocks-override 4700` bootet, der Prefill braucht aber
  **7,8 / 7,7 / 7,7 / 7,7 s statt 7,0 s** (Zeit je Token und Chunk +4,6 % trotz weniger Gewichtslesen; größere Pipeline-Blase); 2048 mit Pool 5700 bootet, stirbt dann mit **OutOfMemory** (V100-Spitze 32 408 von 32 768 MiB
  vor dem Fehler). Ohne größeren Pool scheitert schon der Boot: Der feste Pool von 3500 Blöcken (0,62 GiB) reicht nicht für 307 200 Token Kontext, Bedarf wächst mit dem Chunk (SWA-Fenster + Chunk): 0,8 GiB bei 1536,
  0,99 GiB bei 2048; `--gpu-memory-utilization 0.97` ändert daran nichts (Budget 2,1 GiB, aber Prüfung gegen den Pool). **Chunk 1020 (max-num-batched-tokens 1024) bleibt.**
- **Werkzeug-Notiz:** `probe_series_2026-10-24.sh` nimmt die Ersetzung im Fork-Eintrag als fünfte Spalte der Variantendatei (`alt=>neu;;alt2=>neu2`); seit der Umstellung muss `KC_OLD` die neue Produktions-Kernel-Config sein.

**Nachtrag 24.10. 12:40: PRODUKTION UMGESTELLT auf 1addd22db (`tuning-freeze-native`; Peuqui 23.10. ~22:00: nach Abnahme selbst umstellen; 24.10. „lösung 3,
wir machen es richtig auch wenn es aufwendiger ist“).**
- **Fix** (Commit 1addd22db, gepusht, Tag `verified-2026-10-24-tuning-freeze`): Der letzte Prefill-Chunk hat n mod 1020 Token (Chunks sind 1020 Token); ist das ≤ 64, wurde die
  wo_a-Form beim ersten Auftreten im Serving vermessen. Ursache, dass das Einfrieren nie wirkte: `sm70_awq_warmup` lief ohne aktuelle vLLM-Config (Worker ruft
  `compile_or_warm_up_model` außerhalb des Kontexts), also in der Standard-Policy-Partition, die die Layer nie benutzen — im Trace keine einzige Warmup-Zeile, Export 0 Einträge.
  Jetzt: Warmup in `set_current_vllm_config(worker.vllm_config)`; neuer nativer Op `sm70_gemm_freeze_tuning` markiert Gerät+Partition als final, Dense- und MoE-Auswahl liefern dann
  nur noch kReuse (Plan der nächstgrößeren gemessenen Form, sonst Heuristik), nie kMeasure. Export/Import-Umweg und eager-MoE-Reuse aus e156df3dc entfernt. Journal:
  „tuning frozen after warmup: 14 measured shapes final“ je V100-Stufe (vorher 0); Warmup misst M = 1, 2, 4, 6, 8, 16, 32, 48, 64, 128 (39 Messungen), im Serving keine einzige.
- **24 Promptlängen** (Seeds 6200–6223): alle 7,0–7,1 s (vorher 6 von 24 langsam, +1,4 … +3,7 s).
- **A/B/A/B** `ab_tfreeze_2026-10-24.log` (Prod a/b → Fork a/b): Prefill 35,7k 7,00/7,00 → 6,97/7,00 s, 178k 41,07/41,12 → 41,13/41,13 s, 287k 73,60/73,56 → 73,58/73,62 s; Decode-Schritt (ms)
  lang 66,9/67,2 → 63,0/63,2, prosa 59/59 → 55/55, code 62/62 → 58/58, edit 67/67 → 63/63, 178k 81,3/82,2 → 78,9/78,5, 287k 88,3/88,6 → 84,4/84,6; tok/s code 72,7/72,6 → 78,4/78,5, edit 85,1/84,8 →
  89,3/89,9, lang 46,9/46,6 → 49,8/48,3, prosa 55,4/55,5 → 53,1/53,1 (anderer Text: 464 statt 497 Token, Annahme 2,93 statt 3,27); Speicher V100 −36/−16 MiB, RTX gleich.
- **Warum die Greedy-Annahme bei Prosa niedriger war:** Der gruppierte Pfad allein (Tuning aus) ist bitgleich zur Produktion (gleicher Text, 497 Token, 3,27); das Tuning wählt im gruppierten
  GEMM andere Kernel/Split-K-Aufteilungen (der dichte Pfad ist durch „preserve default splits“ geschützt, der gruppierte nicht) → andere Rundung → anderer Greedy-Text (471/490/464 Token, Annahme 3,08/3,02/2,93).
  **Annahme-Reihe** `ab_tfacc_2026-10-24.log` (AIfreds Sampling, Runden 6–17, Prod gegen Fork, `accept_compare.py`): Annahme/Runde prosa 2,77 → 2,78, english 2,90 → 2,87, code 4,59 → 4,60, edit 5,67 → 5,68;
  gepaarte Differenz je Anfrage +0,028 ± 0,025 / −0,041 ± 0,063 / +0,015 ± 0,049 / +0,004 ± 0,007 (alle |t| ≤ 1,1); tok/s 44,3 → 47,1 / 45,4 → 47,2 / 70,9 → 74,9 / 81,5 → 85,8 (+4,0 … +6,2 %), Schritt −5…−6 %.
- **Qualität** von Hand gelesen: alle 8 Antworten richtig; kuanda weist zurück („keine Informationen über Henri Kuanda“) und schlägt zusätzlich Kenneth Kaunda vor (stimmt faktisch, Coandă nicht genannt) → bestanden.
- **Umstellung** `prod_switch_2026-10-24b.sh`: `prod-fork-main` f21d1c564 → 1addd22db (Fast-Forward), `_C` 58faedd96eeb (übrige 11 Bibliotheken bytegleich; alte in `~/.cache/prod-switch-2026-09-29/so-vor-2026-10-24-tfreeze/`),
  nur die zwei DSv4-Einträge (Haupt, Coding-K7): `--kernel-config '{"triton_sm7x_tensor_cores":true,"sm70_fp8":{"native":{"fp8_tune_small_shapes":true}},"sm70_runtime":{"freeze_tuning_after_warmup":true}}'`; Config-Sicherung
  `config.yaml.vor-2026-10-24-tfreeze`; Caches unverändert. **Kontrolle** `prodcheck_2026-10-24_tfreeze.log`: 27B Greedy 3/3 identisch, Prefill 29k 19,1–19,3 s, 184k 173,6 s, 250k 267,7 s, Decode 38 ms, RTX 48 285 MiB
  (wie zuvor); DSv4 Greedy 1/3 gegen die alte Referenz (erwartet), neue Referenz `fm2-pc24b-ds-prodneu-122620.greedy.json` in `greedy_refs.sh` (wortgleich zum Kaltlauf und beiden A/B-Fork-Armen), Prefill 7,0 s (35,7k),
  41,09 s (178k), 73,60 s (287k), Decode 55/58/63 ms, Antworten mit denselben Tokenzahlen wie der abgenommene Fork-Arm.
  **Rücksprung:** `verified-2026-10-24-tp-prefill-overlap` (f21d1c564) + Bibliotheken `so-vor-2026-10-24-tfreeze` + `config.yaml.vor-2026-10-24-tfreeze`.
- **Offen:** Flash-Next (eingefroren) nicht probegestartet — sein V100-Warmup läuft jetzt im Config-Kontext und misst in der richtigen Partition. Die 13 veralteten Tests in `test_sm70_warmup.py` (warmup.envs entfernt,
  `native_policy`-Schlüsselwort) und die zwei in `CONFIGURED_OPERATORS` fehlenden Ops (`fp8_qpn8_mma_sm75_out`, `gguf_grouped_prefill_gemm_sm70_out`) sind
  in 25df27f15 behoben (gepusht; Produktion bleibt auf 1addd22db, die Änderung ist ohne Laufzeitwirkung): test_sm70_warmup 27 passed (vorher 13 failed),
  test_sm70_native_policy 91 passed (vorher 1 failed).

**Nachtrag 24.10. 08:35: Ursache der zwei langsamen ersten 35,7k-Prefills im Fork-Arm gefunden (Sonden-Reihen 06:37–08:28, Log `prefill_probe_2026-10-24.log`, Skripte
`probe_series_2026-10-24.sh` + `run_ab_probe_2026-10-24.sh`, Varianten `probe_variants_*.tsv`). Produktion unverändert (f21d1c564), Fork-Config nicht festgelegt.**
- **Ursache:** Mit `sm70_fp8.native.fp8_tune_small_shapes` misst TurboMind jede neue Form des wo_a-Prefills im Serving, bei ihrem ersten Auftreten (kleine Rest-Zeilenzahl am
  Ende des Prompts, nicht im Warmup). Fork-Baum mit Produktions-Config (Tuning aus): alle Prefills 7,0 s; woa3-Config (Tuning an): wieder 9,2/8,4/7,0/7,0 s (jetzt drei Mal reproduziert).
  Code, Compile-Caches und Triton-JIT (13 Kernel in beiden Armen gleich) sind es nicht.
- **Grenz-Bisektion** (`VLLM_SM70_FP8_DENSE_TUNE_MAX_M`, 4 Prompts, 1. bis 4. Prefill in s): Grenze 64: 9,2/8,4/7,0/7,0; 32: 7,0/8,4/7,0/7,0; 16 und 8: alle 7,0.
- **24 Prompt-Längen** (Seeds 6200–6223, `lengths.py`): Kontrollarm Grenze 64: 6 von 24 langsam (+1,4 … +3,7 s), Rest 7,0–7,1 s. Die langsamen sind genau die Prompts, deren letzter Chunk
  r = Länge mod 1024 so liegt, dass r − c zwischen 1 und 64 liegt (Anpassung: c = 884 … 894), und nur beim ersten Auftreten dieses Werts (35732 zwei Mal: erst 8,5 s, dann 7,1 s).
  Das Fenster ist rund 64 von 1024 Längen breit, trifft also etwa jede 16. Anfrage, bis alle Werte einmal vorkamen (≈ 64 × 1,4 … 3,7 s je Boot). Mod 64/128 allein erklärt es nicht.
- **Grenze 16 als KernelConfig-Feld** (`sm70_fp8.native.fp8_dense_tune_max_m`, 24 Längen): 23 von 24 Prefills 7,0–7,1 s; ein Prompt (35711, r = 895, kleines M im gruppierten Pfad,
  nicht im Warmup) 12,8 s. Der gruppierte wo_a-Pfad misst ≤ 16 Tokens je Gruppe über die MoE-Tuninggrenze und deckt im Warmup nur die Graph-Größen ab.
- **Einfrieren wirkt nie:** `_freeze_tuning_plan` exportiert den Plan und importiert ihn zurück; der Export liefert auf den V100-Stufen 0 Einträge → nichts wird importiert
  (`has_imported_cache` bleibt falsch, es wird weiter im Serving gemessen). Die Commits e156df3dc/a082b8d19 sind damit wirkungslos.
- **Decode** (Schritt ms, a/b gemittelt; weniger ist besser): Produktion lang 67,4 / prosa 59 / code 62 / edit 67 / 178k 82,2 / 287k 88,4 → Fork Tuning aus 64,8 / 57 / 60 / 65 / 79,8 / 85,9 →
  Fork Tuning an 63,2 / 55 / 58,5 / 63 / 78,0 / 84,4 → Fork Grenze 16 (Umgebung) 63,2 / 56 / 58 / 63 / 78,6 / 83,8. tok/s code 72,7 / 74,9 / 80,4 / 77,0; edit 84,7 / 87,1 / 89,8 / 89,9.
  Der gruppierte Pfad allein bringt ≈ 3 %, das Tuning noch 2–3 % dazu.
- **Offen / Vorschlag:** kein Messen im Serving (Tuning nur im Warmup, danach kReuse/Standard für ungesehene Formen): beseitigt die Stalls UND die Abhängigkeit der Kernelwahl von
  der Anfragereihenfolge; alternativ alle Formen M 1 … 64 im Warmup vermessen (Boot +≈ 2 min). Die wirkungslosen Einfrier-Commits dabei zurückbauen.

**Nachtrag 23.10. 22:50: PRODUKTION UMGESTELLT auf f21d1c564 (`tp-prefill-overlap`; Peuqui ~22:00: nach Abnahme selbst umstellen).**
`1Cat-vLLM-work` prod-fork-main a1ac0c89d → f21d1c564 (Fast-Forward); `_C` cfd80940a7ba aus `1Cat-vLLM-fork-main` (übrige 11 Bibliotheken
bytegleich; alte in `~/.cache/prod-switch-2026-09-29/so-vor-2026-10-24/` mit MD5SUMS); Config-Sicherung `config.yaml.vor-2026-10-24`;
Skript `~/.cache/bench-scripts/prod_switch_2026-10-24.sh`. llama-swap: 27B `--kernel-config '{"triton_sm7x_tensor_cores":true,
"tp_prefill_overlap_min_tokens":1024,"host_reduce":{"copy_engine_max_bytes":20971520}}'`; 27B und DSv4 (Haupt + Coding-K7) auf
Produktionskopien der abgenommenen Compile-Caches (`vllm-/torchinductor-/triton-cache-prod-2026-10-24`, aus `*-tpo-2026-10-23`);
DSv4-Kernel-Config unverändert. Kontrolle `prodcheck_2026-10-24_tpo.log`: 27B Greedy identisch, Prefill 29k 19,1–19,3 s, 184k
174,24 s, 250k 269,16 s, Decode wie zuvor, Speicher 48 285 MiB je RTX; DSv4 Greedy identisch, 35,7k 7,0 s, 178k 41,15 s, 287k 73,82 s,
Decode 59/62/67 ms; Qualitätsantworten beider Modelle wortgleich zur alten Produktion. Tag `verified-2026-10-24-tp-prefill-overlap`.
Rücksprung: `verified-2026-10-23-routes` + Bibliotheken `so-vor-2026-10-24` + Config `config.yaml.vor-2026-10-24`.
DSv4-wo_a-Zweig (`dsv4-wo-a-grouped` fd5e8a647): A/B `ab_woa_2026-10-23.log` Decode −4…−6 % (lang 67,1 → 63,4 ms, Code 72,7 → 80,8 tok/s),
aber erste zwei 35,7k-Prefills nach dem Boot 9,2/8,4 statt 7,0 s (TurboMind misst FP8-Formen ≤ M 64 im Serving-Pfad) → nicht umgestellt;
Fix „Messplan nach dem Aufwärmen einfrieren“ in Arbeit.

**Nachtrag 23.10. 21:25: 27B-Prefill-Zweig `tp-prefill-overlap` f21d1c564 abgenommen (A/B/A/B gegen Produktion a1ac0c89d). Produktion unverändert.**
Vier Commits auf a1ac0c89d (Fork, gepusht): 88d25b8bd Überlappung (KernelConfig `tp_prefill_overlap_min_tokens`: reine Prefill-Batches
als zwei verschränkte Hälften in Threads, Allreduce der einen Hälfte auf einem Comm-Stream; Align-Modus teilt 801/799, damit beide
Hälften den GDN-Zustandsplatz des Chunk-Endes nutzen); c1816294c `host_reduce.copy_engine_max_bytes` (Allreduce großer Nachrichten
über Kopier-Engines + cuStreamWrite/WaitValue32, bitgleich zu NCCL; NCCL-LL bremste daneben laufende Kerne um 5–37 %); afe87abd0
Split-KV in `paged_prefill_attention_sm75` nach Wellen (1 CTA/SM: Hälften brauchten 4 statt 3 Wellen); f21d1c564 NVFP4-Entpackkachel
auf Turing 16 Gruppen (2,2× schneller). Fork-Arm: `--kernel-config '{"triton_sm7x_tensor_cores":true,"tp_prefill_overlap_min_tokens":1024,
"host_reduce":{"copy_engine_max_bytes":20971520}}'`, Caches als Kopien der Produktions-Caches (`*-tpo-2026-10-23`).
Reihe `~/.cache/bench-scripts/ab_tpo_2026-10-23.log` (ab 20:14, fm-kalt + A/B/A/B), Prefill s (weniger ist besser) prod-a/fm-a/prod-b/fm-b:
29k 33,02/19,20/33,05/19,20 (−42 %); 184k 269,05/174,34/269,21/174,38 (−35 %); 250k 402,27/269,06/402,47/269,29 (−33 %). Decode gleich
(lang 29k 57,3–57,6 tok/s / 38 ms; 184k 54,3 ms = 50,7 tok/s; 250k 62,2–62,4 ms; Prosa 74,6–75,0, Code 114,8–115,6, Edit 119,1–119,9 tok/s),
Annahme 2,18/2,19. Greedy in allen 5 Läufen identisch; Qualität 7/8 wortgleich zur Produktion, „zug“ ab Zeichen 909 anders formuliert,
beide richtig (84 km/h), je Arm wortgleich (deterministisch). Speicher-Spitze je RTX 48 285 statt 47 979 MiB (+306).
Profile: `nsys/q27-tpo-1023` (NCCL-Überlappung, 100k 118 s), `nsys/q27-tpo-ce-1023` (Kopier-Engines, 95,6 s, Leerlauf 0,4 s).
Restposten: Gewichts-Entpacken je Hälfte doppelt (FP8-Entpacken ~400 GB/s), Umstellung offen (Peuqui).

**Nachtrag 23.10. 18:05: PRODUKTION UMGESTELLT auf a1ac0c89d (Peuqui 17:3x „Ja, stell auf Produktion um“).**
`1Cat-vLLM-work` prod-fork-main 79e07bfef → a1ac0c89d (Fast-Forward, 21 Commits); 12 native Bibliotheken aus `1Cat-vLLM-fork-main`
(alte in `~/.cache/prod-switch-2026-09-29/so-vor-2026-10-23-routes/` mit MD5SUMS); sm7x-Triton als feste Kopie
`~/.cache/triton-sm7x-prod-2026-10-23` (libtriton 81ff027de656 = Baum cf50c58c44); llama-swap: DSv4 (Haupt + Coding-K7) und 27B mit
PYTHONPATH=Triton-Kopie, `--kernel-config '{"triton_sm7x_tensor_cores":true}'`, Caches `torchinductor-/triton-cache-routes-2026-10-23`,
`vllm-routes1024-2026-10-23`; DSv4 zusätzlich 1024er-Chunks, Pool 3500, `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64` (Config-Sicherung
`config.yaml.vor-2026-10-23-routes`, Skript `~/.cache/bench-scripts/prod_switch_2026-10-23.sh`). Kontrolle
`prodcheck_2026-10-23_routes.log`: DSv4 178k 41,07 s, 287k 73,67 s, Decode 82,3/89,1 ms, Greedy und 8 Antworten wortgleich zum
Fork-Arm; 27B 184k 268,9 s, 250k 402,2 s, Greedy identisch; keine Journal-Fehler. Tag `verified-2026-10-23-routes`; Greedy-Referenz
DS ersetzt (`greedy_refs.sh`, alt `.vor-2026-10-23`). Rücksprung: `verified-2026-10-21-moegrid` + Libs + Config-Sicherung.
Offen: Flash-Next (eingefroren) läuft ebenfalls auf dem neuen Baum (Handkerne, ohne Schalter), nicht probegestartet.

**Nachtrag 23.10. 17:30: Schlussreihe bestanden — Routen-Zweig a1ac0c89d gegen Produktion 79e07bfef.**
Reihe `~/.cache/bench-scripts/ab_final_2026-10-23.log` (Skript `run_ab_final_2026-10-23.sh`, Start `start_ab_final_2026-10-23.sh`,
Tabelle `ab_table.py <log> fin-ds-|fin-q27-`), 15:11–17:22, Fork-Kaltlauf nur Boot + Greedy, dann Prod/Fork/Prod/Fork.
- **DSv4** (Fork: 1024er-Chunks, Pool 3500, Logits-Budget 64): Prefill 35,7k 12,55/12,50 → 7,00/7,00 s (2851 → 5101 tok/s),
  178k 79,16/79,14 → 41,08/41,06 s (2255 → 4346 tok/s, −48 %), 287k 144,74/144,64 → 73,57/73,55 s (1984 → 3902 tok/s, −49 %);
  Decode-Schritt lang 69,0/68,4 → 66,6/66,6 ms (44,0/46,7 → 46,6/46,8 tok/s), Prosa/Code/Edit 61/63/69 → 59/62/67 ms, 178k
  83,5/85,2 → 81,8/82,5 ms, 287k 90,0/90,3 → 88,7/88,1 ms; Annahme/Runde 3,04/3,19 → 3,11/3,11. Speicherspitze RTX +340/+380 MiB
  (S4 47 625 MiB), V100 −20…−60 MiB. Qualität 8/8 von Hand (Zug 84 km/h, Kuanda zurückgewiesen), Fork a/b wortgleich.
- **Qwen3.8-27B**: Prefill lange Prompts 35,40/35,42 → 33,05/33,05 s (−6,6 %), 184k 358,58/358,60 → 269,09/269,18 s (−25 %),
  250k 566,01/565,83 → 402,41/402,34 s (−29 %); Decode und Annahme gleich (lang 37,9 → 38,0 ms, 184k 54,2 → 54,3 ms, 2,18 →
  2,19); Greedy in allen Läufen identisch zur Referenz, alle 8 Antworten wortgleich zur Produktion; Speicher gleich.
- Keine Fehler im Journal. Umstellung braucht: sm7x-Triton-Baum als stabile Kopie, PYTHONPATH + `--kernel-config
  '{"triton_sm7x_tensor_cores":true}'` in den Einträgen, DSv4 1024/3500/Budget 64, native Bibliotheken aus `1Cat-vLLM-fork-main`.

**Nachtrag 23.10. 14:30: Routen-Zweig mit 1024er-Chunks speicherfest, Einzellauf Vollmodell. Produktion unverändert (79e07bfef).**
Zweig `triton-sm7x-routes` = 1f9de3af9 (gepusht). Neu seit 08:15: 64009b8dd/00d06e31c/1f9de3af9 Volta-Triton-MoE (Lastausgleich
über Zeilenblöcke in drei Stufen, Blockfindung im Kern), d77726c11 zwei seit e1cb50fd9 rote Workspace-Tests repariert,
cb8272ee1 Indexer gibt die Logits jedes Teilstücks vor dem nächsten frei, 993f69f5d Testfall schiefes Routing, c80e83f8a PP-Send
eines eager Schritts überlappt den nächsten Schritt.
- **Konfiguration für die Schlussreihe:** `--max-num-batched-tokens 1024`, `--num-gpu-blocks-override 3500` (SWA braucht
  Fenster + Chunk je Anfrage), `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64` (Mini: −220 MiB V100, Tempo gleich).
- **Einzellauf Vollmodell once1024e** (c80e83f8a, `~/.cache/bench-scripts/once1024e_2026-10-23.log`): Prefill 35,7k 7,18 s,
  178k 41,98 s, 287k 74,92 s (once1024c mit alter MoE-Fassung: 8,50 / 44,90 / 78,11; Prod-A/B: 12,5 / 79,1 / 144,5); Decode
  178k 81,0 ms (48,3 tok/s), 287k 86,7 ms (34,9 tok/s); V100-Spitze 32 098 MiB (Luft 396, Prod 336); Antworten in Ordnung.
- **Stufenprofil** (`nsys/ds-routes1024e-1023/`, Auswertung `~/.cache/bench-scripts/nsys/stage_ops.py`): 150k 36,9 s, Rechenzeit
  je Stufe 29,6–30,8 s, RTX-Stufen geben den Takt vor (MoE-Handkern 13,4 s, GEMMs 5,9, Sparse 3,4, Indexer 2,9, QPN8-Entpacken
  1,2). Verworfen bzw. zurückgestellt (Messungen in `project_dsv4_stage_levers_2026-10-23` im Gedächtnis): Triton-MoE auf RTX,
  Handkern-Blockliste/RB8/L2-Reihenfolge, FP8-Triton-GEMM, fp16-Prefill-Kopie auf Turing (S4-Speicher).

**Nachtrag 23.10. 08:15: Routen-Zweig gegen Produktion — DSv4 abgenommen, 27B-A/B läuft. Produktion unverändert (79e07bfef).**
Fork-Zweig `triton-sm7x-routes` = 7b8fb5387 (gepusht; Nachrichten-Korrektur per Force-Push, Inhalt = 3b20a9b82): Turing-MoE
039c1b6af, Volta-MoE 7ee89582f, Turing-Prefill-Attention f9ac81b6b, Turing-Indexer 7d83b7032, Triton-Index-Scorer 7458c6257 und
heute 7ea6a683a (MoE-Top-k-Summe fusioniert), 5a11342ea (mHC-Prenorm auf Tensorkernen), dee5a6e48 (Dequant-Gather 2048 Worker,
bitgleich), 7b8fb5387 (Sparse-Prefill: scores-/PV-GEMM lesen die Zeilen über die Indizes, V100 bitgleich zu cuBLAS). Laufzeit
mit sm7x-Triton (`triton-sm7x/python` vorn im PYTHONPATH) und `--kernel-config '{"triton_sm7x_tensor_cores":true}'`.
- **DSv4 A/B/A/B** (`~/.cache/bench-scripts/ab_routes_2026-10-23.log`, Skript `run_ab_routes_2026-10-23.sh`, Tabelle per
  `scratchpad/ab_table.py`): Prefill 35,7k 12,53/12,50 → 8,45/8,45 s (2851 → 4225 tok/s, −32 %), 178k 79,10/79,01 → 49,66/49,65 s
  (2256 → 3594 tok/s, −37 %), 287k 144,53/144,52 → 87,08/87,11 s (1986 → 3296 tok/s, −40 %); Decode-Schritt lang 68,2/68,0 →
  66,0/66,4 ms (45,6/45,8 → 46,2/47,9 tok/s), 178k 83,6/82,9 → 81,6/81,6 ms, 287k 89,2/89,5 → 87,8/87,6 ms; Annahme/Runde
  3,10/3,11 gegen 3,05/3,19; Speicherspitze je Karte −242 bis −284 MiB. Qualität: 8/8 in beiden Fork-Läufen von Hand richtig
  (Zug 84 km/h, Kuanda zurückgewiesen), Greedy-Texte inhaltlich richtig, nur Wortwahl anders. Kaltboot-Prüfung: alle neuen
  Triton-Kerne mit `mma.sync` im Cache (`mhc/check_tc_kernels_in_cache.py`).
- **Stufenprofil Routen-Zweig** (`nsys/ds-routes-1023/`, Log `profile_stages_routes_2026-10-23.log`): 150k-Prefill 43,7 s
  (Prod 03:44: 65,4 s). Stufen ausgeglichen, je 40,5–41,8 s Kernzeit; NCCL-Warten V100 4–5 s (vorher 16–17 s). Rangliste je
  Stufe: MoE RTX 18,8 / V100 16,4 s (40–46 %), QPN8-FP8 RTX 5,9 s, GEMM-Familie V100 8,4 s (wo_a TurboMind 2,0, cuBLAS wq_b u. a.
  2,1, wo_b u. a. 3,0, QPN8-Entpacken 1,35), Sparse-GEMMs 2,7–3,5 s, Indexer-Scores 2,9–3,6 s.
- wo_a V100 Entpacken + gebatchtes cuBLAS statt TurboMind (`mhc/bench_wo_a_v100.py`): M 64–256 −48 bis −50 %, aber M 500–512
  nur −8 bis −12 % (≈ 0,16 s je V100-Stufe), M 1024 −17 %. Nicht eingebaut, Entscheidung Peuqui (hängt an den 1024er-Chunks).
- 122 Fehlschläge in `tests/quantization/test_sm70_fp4_mainflow.py` (119) und `test_sm70_mxfp4_moe.py` (3) sind 1Cat-seitig:
  Dateien und geprüfter Code identisch zu 1Cat main dbc1f4f8f; 356b89b4b entfernte `_DFLASH_NVFP4_TRACE_ARMED`, das eingefrorene
  Fixture nutzt es noch.

**Nachtrag 22.10. 09:00: Handkerne in Triton vereinheitlichen (Peuqui 08:50) — Schalter eingebaut, Plan.**
Vorgabe: Handkerne in Triton vereinheitlichen, möglichst wenig Parameter, Volta UND Turing, atomar, modular, wenig Irrwege;
erst alles umsetzen, dann gemeinsam testen. Fork-Zweig `triton-sm7x-routes` (auf `turing-kernels-2026-10-21` 7d83b7032,
jetzt gebaut: `_C` 9f65e857ccb3, Prüfbaum `1Cat-vLLM-sm75` darauf; beide Zweige gepusht).
- 28fc41221: `kernel_config.triton_sm7x_tensor_cores` (Vorgabe aus, im Compile-Hash) + `vllm/triton_utils/sm7x.py`
  `triton_sm7x_tensor_cores(kernel_config, device)` als einzige Abfrage der Routen; prüft je Architektur per
  Compile-only-Probe (16×16 fp16 `tl.dot`, `mma.sync` im PTX) und bricht mit Stock-Triton ab. Echt geprüft: Stock-Triton →
  Abbruch auf RTX und V100, sm7x-Triton → True. Tests `tests/kernels/test_triton_sm7x_tensor_cores.py` 8/8 mit beiden.
- Bestandsaufnahme (Explore, 22.10.): Tensorkern-Handkerne in den Produktionspfaden — Block-FP8-Linear 4 Wege
  (`fp8_qpn8_gemm_sm70` M ≤ 8 m8n8k4, `fp8_qpn8_mma_sm75` M 9–512, Dequant+cuBLAS, TurboMind s884 Volta; DSv4, GLM),
  NVFP4-Linear `nvfp4_qpn2_gemm_sm70` M ≤ 32 auf RTX mit m8n8k4 (halbe Rate; 27B), Skinny-MoE FP4 m8n8k4/m16n8k8 (DSv4,
  GLM), `paged_prefill_attention_sm75` + FA2-sm75 (27B), `indexer_prefill_scores_sm75` / cuBLAS+Epilog (DSv4, GLM).
  Ohne MMA, bleiben: Top-k, Router, Host-Reduce/Allreduce, mHC-FMA, GDN-Decode; GDN-Prefill TileLang.
- Reihenfolge der Familien: (1) Indexer-Prefill (Entwurf `triton-sm7x/bench_idx.py`; RTX braucht Compiler-Hebel
  Register-Regel), (2) quantisierte Linear-GEMM W8A16/W4A16 mit Decodern Block-FP8, MXFP8 (GLM Variante C), NVFP4 — ersetzt
  die vier FP8-Wege und QPN2, (3) MoE-Experten FP4 gruppiert (größter Zeitanteil), (4) Attention paged Prefill/Decode/Verify
  für d 128/256 auf beiden Karten, (5) Sparse-MLA und GDN-Prefill nur messen. Daneben Compiler: Volta-GEMM-Abstand.
- **10:20 Familie 1 fertig** (Fork 43ecd2ac8 Entscheidung als `KernelConfig.use_triton_sm7x_tensor_cores()` wegen
  Schichtenregel, 7458c6257 Triton-Indexer-Prefill für beide Karten; gepusht). Triton-Baum 685842d596: Registerbudget
  224 (Operand + schleifengetragener Zustand) statt 64er-Grenze — RTX-Indexer 5,55 → 4,77 ms, GLM-Sparse-fusioniert RTX
  13,72 → 11,03 ms, FA unverändert, `test_core -k dot` gleiche Listen. Produktionsfunktion gegen heutigen Weg (Summe
  4,8k–76,8k Keys, 512 Token, ms): V100 64 Köpfe 46,94 → 28,87 (−38,5 %), 32 Köpfe 23,96 → 17,18 (−28,3 %); RTX 64 Köpfe
  23,97 → 24,21 (+1,0 %), 32 Köpfe 12,53 → 13,12 (+4,7 %; bis 19,2k Keys schneller, darüber 2–7 % langsamer); Fehler
  gleich dem heutigen Weg. Kacheln: RTX 2048 Score-Elemente je Warp, V100 je Kopfzahl (`_score_tile`); Sweep
  `~/.cache/bench-scripts/triton-sm7x/sweep_idx_table_*.json`, Nachmessung `confirm_idx_final_*.log`. Nebenbei: die
  Kopfzahlen-Tests aus 7d83b7032 liefen nie auf GPU und waren rot (Referenz ohne fp16-Rundung) — repariert.
  Für die Aufräumphase vorgemerkt: `indexer_prefill_cublas` (führt mit dem Feld nur noch zu einem FMA-Weg).
- **12:50 Triton `test_core -k dot` repariert (Peuqui: auch Upstream-Fehler beheben):** jetzt RTX 287/0, V100 287/0
  (vorher 70 bzw. 71 Fehlschläge). Triton-Baum ed24adfaaa int8-FMA-Erweiterung (Absturz `arith.extf` auf i8, auch in
  Triton main), 3e70421440 **Volta-MMA-Fragmentplätze aus dem Registerindex — bei Ausgaben unter 8 Zeilen/Spalten rechnete
  MMAv1 falsch (2×4: Abweichung 10,5 statt 1e-6); frühere sm7x-Läufe auf V100 mit so kleinen Dot-Kacheln sind verdächtig,
  der Indexer nicht (Kacheln ≥ 16)**, 455ca34f4a FMA mit fp16/bf16-Akkumulator summiert in fp32, 78e9487850 Batch-Dots auf
  Turing über MMAv2 (Batch-Versatz in den Turing-Aufrufern), d902b6c272 fp8-Test überspringt nach `metadata.shared`.
  Leistung unverändert (FA, Indexer, GLM-Sparse auf beiden Karten). Bundle erneuert. Skripte: `run_dot_tests.sh`,
  `run_budget.sh` (Regressionsprüfung), `repro_small_dot.py` (mit `-P` starten, nicht `-I`: `-I` ignoriert PYTHONPATH).
- Aufräumen 22.10. (Peuqui-Freigabe): ~39 GB Test-Caches, HF-Testmodelle, alte Triton-Kopie, Backup 15.10., verwaiste
  Parakeet-Blobs gelöscht; GLM-Diagnose-Checkpoints (95 GB) nach `/mnt/speicher/models/glm53-debug-checkpoints/`.
  Systemplatte 98 % → 82 % (157 GB frei).
- Regeln je Familie: ein Modul + ein Commit, Kacheln je Architektur als gemessene Konstanten, kein Autotuning zur Laufzeit,
  Abnahme Fehler ≤ heute und Tempo ≥ heute auf V100 UND RTX (CUDA-Graph-Mikrobench), alte Kerne erst nach der gemeinsamen
  Testreihe entfernen. Sicherung Triton: Bundles `triton-sm7x-tensor-cores-2026-10-22.bundle` (bis 433472b167) und
  `triton-sm7x-upstream-2026-10-22.bundle` auf `/mnt/speicher/backup/`, beide geprüft.

**Nachtrag 22.10. 08:40: Triton-A/B abgebrochen — weder 27B noch DSv4 haben einen Triton-Kern mit `tl.dot` im Pfad.**
Peuqui 08:35: „briche es ab, wenn wir keine Triton-Vergleichswerte bekommen können, und fixe das erstmal“; danach: **erst
sämtliche Optimierungen umsetzen, dann gemeinsam testen** (spart Läufe). Log `~/.cache/bench-scripts/ab_triton_2026-10-22.log`,
GPU-Protokoll 27B `gpu_ab_triton_2026-10-22-q27.csv`, DSv4 `gpu_ab_triton_2026-10-22.csv`. Arme: Produktion 79e07bfef
(Stock-Triton 3.6) gegen `-pv-vllm` mit `/home/mp/.cache/triton-sm7x-v2` (433472b167) und eigenen Caches.
- 27B TP2 (RTX): pv-kalt, prod-a, pv-a vollständig, prod-b beim Claude-Neustart 07:42 abgebrochen. prod-a / pv-a: Prefill
  184 134 Token 358,68 / 358,64 s, danach 54,1 ms/Schritt und 51,2 Token/s; 249 992 Token 565,88 / 566,15 s, 62,3 / 62,4 ms,
  40,8 Token/s; Prosa 75,7–75,9 / 75,7–75,8 Token/s bei 32–33 ms. Qualitätsantworten prod-a und pv-a bytegleich.
- DSv4 PP5 (ab 07:49 als systemd-User-Einheit): pv-kalt, prod-a, pv-a, prod-b gemessen, Abbruch 08:35 im Langkontext von
  prod-b. prod-a / pv-a / prod-b: Prefill 178 480 Token 79,25 / 79,20 / 79,22 s, 83,6 / 83,9 / 84,0 ms/Schritt (Token/s
  40,4 / 44,0 / 44,4 je nach Annahme); 287 039 Token (prod-a / pv-a) 144,74 / 144,83 s, 90,1 / 90,0 ms, 33,8 / 34,9 Token/s;
  Prosa in allen Armen 46,8–47,0 Token/s bei 61 ms.
- Ursache, an Quelle, Journal und Cache belegt: 27B — Attention FA2 nativ, GDN-Prefill TileLang (FlashQLA-SM70), GEMMs
  QPN8/NVFP4 nativ; Triton nur Inductor-Fusionen, Sampler, Conv1d, GDN-Decode-Update. DSv4 — Indexer-Prefill cuBLAS +
  Triton-Epilog, Indexer-Decode „cuBLAS route“, Sparse-MLA-Decode „batched matmul“, Prefill BMM + Triton-Softmax. Der
  sm7x-Triton-Cache nach dem DSv4-Kaltlauf: 103 Kerne, keiner mit `tl.dot` (`~/.cache/bench-scripts/triton_dot_kernels.py`,
  AST-Abgleich Quelle gegen Cache); von 72 gleichnamigen Kernen sind 64 im Befehlsteil bytegleich mit Stock-Triton, 8 nur
  umgeordnet (`triton_compare_ptx.py`). Die `tl.dot`-Kerne im Produktions-Cache (`_paged_index_logits_relu_kernel`,
  `_sm70_sparse_paged_fp8_kernel` u. a.) stammen aus älteren Routen.
- Folgerung: sm7x-Triton wirkt erst, wenn Routen auf Triton-Tensorkern-Kerne umgestellt werden. Vorgehen: jede Route als
  eigener Schalter, je Schritt nur Kerntests und Mikrobench im CUDA-Graph, am Ende je Modell ein A/B/A/B.
- Claude-Neustart beendet auch `setsid`-Jobs → lange Läufe als `systemd-run --user`
  (`~/.cache/bench-scripts/start_ab_triton_ds_2026-10-22.sh`). Mikrobench-Skripte der Triton-Arbeit gesichert unter
  `~/.cache/bench-scripts/triton-sm7x/` (vorher nur im `/tmp`-Scratchpad).

**Nachtrag 22.10. 04:25: Triton mit Tensorkernen auf Turing — Frage „Triton heute / Triton mit Tensorkernen / Handkern“
beantwortet (Peuqui 21.10. spät: „das will ich echt beantwortet haben“).** Eigener Triton-Baum
`/home/mp/Projekte/vllm-research/triton-sm7x` (v3.6.0 = Torch-Pin, Zweig `sm7x-tensor-cores`, lokal, nicht gepusht), Bau-venv
`~/.venv/triton-build` (pybind11, setuptools, wheel, ninja, lit — mit Freigabe), LLVM unter `~/.cache/triton-build-home`, Bau
`scratchpad/triton/build_triton.sh` (Vollbau 4:20 h mit -j4, danach ninja inkrementell). Produktions-venv unberührt; Tests
laden den Baum über `PYTHONPATH=…/triton-sm7x/python`. Zwei Patches: ba18facf27 (sm_75-Sperre aus #5066 aufheben — die
Turing-Absenkung `m16n8k8` lag gepflegt im Baum; bf16/tf32/3D bleiben FMA) und 3519c6abea (Pipeliner auf sm_75, ohne cp.async
über Register). Messungen RTX 8000 (Skripte und Logs `scratchpad/triton/`):
- GEMM fp16 (TFLOPS, mehr ist besser): FMA 3,0–7,5; Tensorkerne 7,9 / 34,0 / 75,6 / 69,4 bei M = 16 / 128 / 512 / 4096
  (cuBLAS 7,3 / 34,3 / 71,8 / 82,1) → Triton = cuBLAS bis M 512, große Formen 82–85 %.
- Flash-Attention-Prefill 27B-Form (12/2 Köpfe, d 256, 2048 Queries): FA2 von Hand 32k 25,14 ms (31,8 TFLOPS); klassischer
  Triton-FA-Kern FMA 561,9 ms (1,4), mit Tensorkernen + Pipelining 19,78 ms (40,4) → **Triton 21 % schneller als FA2**
  (8k: 5,92 gegen 6,52 ms). vLLMs `unified_attention` (BLOCK_M 16, für Decode gebaut): FMA 877 ms, TC 77,5 ms.
- DSv4-Indexer-Scores (512 × 64 Köpfe): Handkern 7d83b7032 4,57 ms (68,8 TFLOPS) gegen Triton-TC 5,51 ms (56,8) bei 37 500
  Keys (1,21×), 1,04–1,12× bei 1k–4k. Ursache laut TTGIR: Triton liest das schleifeninvariante Q jede Runde neu per ldmatrix
  aus dem Shared Memory (Turing: halbe Smem-Bandbreite je SM) → Compiler-Hebel „invariante Dot-Operanden in Registern halten“.
- GLM-Sparse-MLA (T 512, 64 Köpfe, 2048 Keys): Blockroute cuBLAS 10,2 ms; alter Triton-Kern FMA 180 ms (Prod-Kachel 734 ms),
  mit TC 20,0 ms (Prod-Kachel 40,1 ms). Der Kern ist vom Aufbau schwach (16 Keys je Schritt) — Grenze gerechnet 2–3 ms.
- Korrektheit: Triton `test_core.py -k dot` auf RTX: 221 bestanden, 70 Fehlschläge — exakt dieselben 70 wie mit unverändertem
  Triton (66× `test_dot3d` int8/fp16-FMA, 4× fp8 mit 128 KB Smem > 64 KB). test_matmul/test_pipeliner laufen.
**05:15: Volta läuft auch (bb909d9c5c, dazu allgemeine Reduktionskorrektur a47131f3b5; lokal).** MMAv1 über Linear Layouts
(`voltaMmaTile`, Absenkung `DotOpToLLVM/MMAv1.cpp` auf `mma.m8n8k4`), Prefetch + Register-Pipelining auch für sm_70. Dabei zwei
echte Triton-Fehler behoben, die nur Layouts mit verstreuten Lane-Bits treffen (Volta: Zeilen auf Lane-Bit 0/2/4, Spalten 1/3):
Warp-Reduktion und `delinearize` nahmen zusammenhängende Bits an → Online-Softmax falsch. V100-Messungen:
- GEMM fp16 (TFLOPS): FMA 3,9–8,6; Volta-TC 8,1 / 30,1 / 50,2 / 57,8 bei M 16 / 128 / 512 / 4096 (cuBLAS 8,1 / 44,3 / 78,7 /
  83,5) → ~70 % von cuBLAS bei großen Formen (B K-major +4 %, Pipelining/Prefetch ±0) — Ursache offen.
- Flash-Attention 27B-Form 32k: Triton-TC 24,58 ms (32,5 TFLOPS), FMA 319 ms, handgeschriebener dichter `flash_attn_v100`
  75,4 ms (10,6) → Triton 3× schneller; Abweichung 1,5e-5 (Referenz-Check `check_fa_v100.py`).
- DSv4-Indexer: Triton-TC 0,72–0,86× der Produktions-cuBLAS-Route (37 500 Keys 6,58 gegen 9,13 ms), Fehler gleich (1,8e-4)
  → das ist der geplante „Volta-Indexer“, ohne Handkern.
- GLM-Sparse-MLA T 512: Blockroute 9,56 ms, alter fusionierter Kern mit TC 25,4 ms (Aufbau schwach, s. o.).
- Tests: V100 `test_core -k dot` 220 bestanden / 71 Fehlschläge, alle 71 auch mit unverändertem Triton (das hat 97); RTX nach
  der Reduktionskorrektur identische Fehlerliste. RTX test_matmul/test_pipeliner: 131 bestanden, 8 Fehlschläge = 128 KB Smem
  in einem AMD-Test (Hardwaregrenze 64 KB).
**05:50: GLM-Gesamtmessung der Blockroute (422184292, unverändertes Triton) und Register-Regel 433472b167.**
- GLM-5.3 PP5, Profil-Skript wie 21.10. 22:16 (`glm53_profile_blocked_2026-10-22.log`, nsys `nsys/glm53-blocked/`):
  Prefill 14 038 Token **68,72 → 10,75 s** (204 → 1306 Token/s, 6,4×); 14k-Prompt + 128 Token 38,81 → 12,57 s; kurzer
  Prompt + 128 Token 7,93 → 7,88 s. Neue Spitze im Prefill: `_csf32_expand_kernel` 29 % (RTX) bzw. 50 % (V100) der
  Rechenzeit, dann Skinny-MoE 24–28 %. Decode (kurz): Stufen rechnen 1,1–2,0 s von ~7 s, Rest PP-Wartezeit; auf den RTX-Stufen
  ist cuBLAS-fp16-GEMV der entpackten MXFP8-Gewichte ~50 % → FP8-GEMV (Variante C, spart ~5 GiB) als Decode-Hebel.
- 433472b167: vor sm_80 bleiben schleifeninvariante Dot-Operanden ≤ 64 Register außerhalb der Schleife (ReorderInstructions
  zog sie hinein → Q jede Runde neu aus dem Smem). RTX-FA 32k 19,78 → 14,42 ms (55,4 TFLOPS, **1,7× FA2 von Hand**);
  Indexer bräuchte 128 Register (ohne Grenze gleichauf mit Handkern, aber GLM-Sparse-Kern −18 %) → Option je Kern offen.
- Neuer fusionierter Triton-Sparse-MLA-Kern (`scratchpad/triton/glm_sparse_fused.py`): korrekt, aber 13,7 ms (RTX) /
  20,9 ms (V100) gegen Blockroute 10,3 / 9,5 → nicht übernommen (Q über Warps kopiert, BK 16 smem-gebunden).
**06:20: GLM mit sm7x-Triton (Eintrag `glm53_test_entry_sm7x_2026-10-22.yaml`: PYTHONPATH auf die eingefrorene Kopie
`~/.cache/triton-sm7x-v2`, eigener TRITON_CACHE_DIR) und CSF-Fix 0b8b98c4f (gepusht).** Peuqui 06:00: AIfred bleibt gestoppt,
Karten frei, alles durchziehen.
- Qualität (`glm53_boot_text_sm7x_2026-10-22.log`, Antworten `quality_2026-09-27/glm53-text-quality.json`, Lauf 12 gesichert
  als `…-run12-2026-10-21.json`): erste Antwort wortgleich mit Lauf 12, alle acht Fragen von Hand gelesen und richtig (Zug
  84 km/h, Logik, Code-Bug, Kuanda zurückgewiesen, Zusammenfassung wortgleich). Decode 17,3–17,6 Token/s, KV 41 506 Token,
  Speicherspitzen wie Lauf 12. Boot 465 s (kalter Triton-Cache).
- Profil (Einzelläufe, keine Tempo-Aussage ohne A/B/A/B): Prefill 14k 10,75 s (Stock) / 11,75 s (sm7x), Decode lang
  12,57 / 12,33 s, kurz 7,88 / 7,86 s; Rechenzeit RTX-Stufen 8,69/8,84 → 8,02/8,29 s (KDA-Kerne aus der Spitze), V100-Stufen
  gleich — dort bestimmt `_csf32_expand_kernel` (50 %) die Zeit.
- CSF: Grid lief über S = Token × top_k = 4096 Gruppenzeilen statt min(S, 288 Experten) — derselbe Fehler wie gestern im
  Skinny-MoE-Grid; dazu ein Programm je Kachelzeile statt je 512-Byte-Kachel. Raster bytegleich, Test um „mehr Slots als
  Experten“ erweitert (19/19 auf V100 und RTX). Einzelkern V100 w13 1,03 → 0,90 ms (alle Slots), 0,94 → 0,06 ms (8 von 288).
  Gesamtprofil (`glm53_profile_csf_2026-10-22.log`, Einzellauf): Prefill 14k **10,75 → 8,20 s** (1306 → 1712 Token/s; seit
  21.10. abends 68,72 s → 8,4×), 14k + 128 Token 12,57 → 11,39 s, kurz 7,88 → 7,96 s. CSF V100 3776 → 250 ms, Rechenzeit
  V100-Stufen 7,2–7,5 → 3,7–3,9 s, RTX 8,7/8,8 → 6,7/6,5 s → jetzt binden die RTX-Stufen (13 und 11 Schichten gegen 7);
  Umverteilung braucht VRAM auf den V100 → zusammen mit Variante C (MXFP8 8 Bit, ~5 GiB).
- Triton-A/B für 27B und DSv4 läuft seit 06:27 (`ab_triton_2026-10-22.log`): `run_ab_triton_2026-10-22.sh` (Modus prodpv, Variante mit eigenen Triton-, vLLM-
  und Inductor-Caches, damit nichts in die Produktions-Caches gelangt).
- 27B mit sm7x-Triton (Kaltlauf des A/B): Greedy dreimal „identical“ zur Produktionsreferenz.
- **Entscheidung Peuqui ~06:45: Triton-Basis bleibt 3.6 (Torch-Pin), kein Port auf Triton main.** ~07:20: erst alles
  ausreizen, bis die eigenen Patches auf Stand sind und nichts mehr herauszuholen ist — dann sortieren und Triton upstream
  UND 1Cat anbieten (RFC zuerst, Texte vorher zeigen). Der Zweig unten liegt bis dahin geparkt.
- Upstream (Peuqui 06:40: „Wir machen das einfach“ — Triton anbieten, parallel Issue/RFC): Triton-Diskussion zu #5066:
  Beiträge für Pre-Ampere-MMA willkommen, „unlikely to accept complex performance related patches“. Offene PRs bei Triton:
  437 (140 Entwürfe), Alter Median 63 Tage, ältester 760. `main` ist 2049 Commits weiter: Reduktion dort schon LL-nativ mit
  Lane-Masken (unser a47131f3b5 entfällt), Verifier lehnt Volta inzwischen aktiv ab (Lit-Test `invalid-attributes.mlir`),
  `instrShape`→blockTileSize, CTA→CGA. Worktree `triton-sm7x-upstream`, Zweig `sm7x-upstream` (lokal): Turing + Pipelining +
  Volta portiert (Konflikte gelöst, Warp-Politik als `getMmaWarpsPerCTA` mit V1/V2, Verifier + Lit-Test angepasst), NICHT
  gebaut (neues LLVM `cmake/llvm-info.json`, Vollbau nach dem A/B). Register-Regel (433472b167) bleibt im Fork.
- MXFP8-W8A16-Triton-Kern (`scratchpad/triton/mxfp8_w8a16.py`): korrekt; V100 Decode 0,73–1,18× cuBLAS-fp16, Prefill
  M 512 1,6× langsamer → GEMV-Variante ohne tl.dot geschrieben, Test im nächsten GPU-Fenster. Variante C setzt für den Prefill
  ein Triton mit Tensorkernen voraus → hängt an der Produktionsentscheidung zum sm7x-Triton.
Nächste Schritte: Triton-A/B 27B + DSv4 auswerten → Entscheidungsvorlage sm7x-Triton für Peuqui; danach MXFP8-GEMV,
Volta-GEMM-Abstand (ncu, 8-Warp-Kacheln), Upstream-Bau + Tests + englische PR-Texte (vor dem Senden Peuqui zeigen).

**Nachtrag 21.10. 12:50: Turing-Kernpaket begonnen (Peuqui: „eigene Kerne für Turing, die genau optimiert sind, die
wichtigsten für unsere Modelle, generisch für zukünftige Generationen“). sm_75-A/B DSv4: kein Unterschied (Prefill ≤ 0,2 %,
Texte aller fünf Läufe bytegleich) — erwartet, `HMMA.884` bleibt auf Turing halbratig; der sm_75-Bau ist aber die Grundlage
der Turing-Kerne und geht mit dem ersten Kern in Produktion.**
- **Grundsatz:** Gewichtslayout je Karte. Auf Karten ab 7.5 packt `qpn_prepack` die Experten beim Laden in m16n8k8-Ordnung,
  Volta behält m8n8k4 (reine Permutation, gleiche Größe, keine zweite Kopie; jede Schicht liegt auf einer Karte). Weiche einmal
  je Worker (`qpn_fragment_order(current_device_index)`), an das Op als `fragment_order` übergeben. Rollentausch: Gewichte
  sind der 16-zeilige A-Operand, Token der 8-breite B-Operand (keine Polsterverschwendung bei schmalen Experten). Gemeinsamer
  Header `csrc/sm70_turbomind/ops/mma_fragments_sm70.cuh` (E2M1-Decoder, m16n8k8, ldmatrix, Turing-Packordnung) ersetzt die
  Kopien in `nvfp4_qpn4_sm70.cu` und `fp8_qpn8_mma_sm75.cu`.
- **Reihenfolge:** (1) frisches nsys-Profil DSv4 + 27B auf 79e07bfef (Rangliste der RTX-Kerne nach Indexer-Epilog, Softmax,
  Grid); (2) Skinny-MoE Decode + Prefill (DSv4 MXFP4, GLM NVFP4/CSF, Flash-Next) — Zweig `turing-kernels-2026-10-21` im
  Baubaum `1Cat-vLLM-fork-main` auf 5028a3fc4, Kern `skinny_nvfp4_moe_m16n8k8` geschrieben, noch ungebaut; Mikrotest
  `scratchpad/turing/moe_turing_bench.py` (Anker `_C` bitgleich zu m8n8k4-Ordnung, m16n8k8 gegen m8n8k4 und fp32-Referenz,
  CUDA-Graph-Zeiten); (3) dichte QPN-Kerne (NVFP4/MXFP4, Paar-Kern) für 27B und GLM; (4) DSv4-Eigene (QSA-Indexer nativ, HC)
  nach Profilgewicht; (5) 27B-FA (wmma läuft seit 18.10. als HMMA.1688, aber ~20 von 90 TFLOPS) und Triton ohne Tensorkerne.
  Nicht: GGUF, DFlash2 (nicht in Produktion). Zugelassen bleibt das Backend auf 7.0 und 7.5 (nur dort getestet).
- **Erwartung ehrlich:** MoE auf der RTX ist nicht rein tensorgebunden (315 von 613 GB/s); m16n8k8 halbiert die MMA-Zeit,
  zusätzlich entfällt das Aktivierungs-Staging. Gewinn wird gemessen, nicht versprochen. Texte gegenüber dem alten RTX-Pfad
  nicht bytegleich (nur Summationsreihenfolge im Tensorkern), Abnahme über Qualitätsfragen.
- **GLM-Erststart** (Speicher mit/ohne Bildteil für AIfred-Intelligence) wird in eine Phase gelegt, in der nur Code entsteht.
- **13:30 Nachtrag — MoE-Kern fertig** (Peuqui 12:47: sm_75-A/B abgebrochen, „wir optimieren Turing jetzt komplett fertig,
  dann testen“). Zweig `turing-kernels-2026-10-21` = 039c1b6af (gepusht), Prüfbaum `1Cat-vLLM-sm75` darauf, `_C`
  37bf4e91c91e (`build_turing_2026-10-21.sh`). Durchläufe `scratchpad/turing/v{1..4}_*.log`, `final_{rtx,v100}.log`:
  Turing-Konfiguration Split 8 (K < 2048: 4), NT 2 Spaltenkacheln je CTA, RB 4 Zeilenblöcke im Prefill / 1 im Decode, eine
  Gruppe vorausladen (tiefere Ringe und NT 4 nicht besser). RTX µs je Aufruf alt → neu: DSv4-512 w13 6555 → 4303, w2
  3271 → 2238 (V100 4933/2412); GLM-512 w13 8566 → 5316, w2 4205 → 2760; Flash-Next-748 −40/−44 %; Decode ±1 %
  (RTX/V100 = Bandbreitenverhältnis 1,2). Alte Ordnung bitgleich zu Prod-`_C` (alle 12 GEMMs), Turing-Ordnung ≤ 6,3e-4 vom
  Ausgabemaximum, fp32-Abstand gleich. Tests `pytest_turing_moe2_2026-10-21/` 136 grün / 13 übersprungen.
  nsys DSv4 fm (`nsys/ds-stages-turing-1021`, 150k): Prefill 55,7 s (gestern 90,7 s vor Indexer/Softmax/Grid/Turing-MoE),
  alle Stufen 53–55 s Kernzeit, MoE je Aufruf RTX 3,17 ms / V100 3,68 ms; Aufteilung 10,8,8,8,9 bleibt optimal → weitere
  DSv4-Gewinne brauchen auch die V100-Seite (MoE dort 32 %). 27B: FA2-sm75 Prefill d=256 gemessen 22,5 TFLOPS
  (`scratchpad/turing/fa_bench.py`), Split-KV-Kern ohne Q-in-Registern → eigener Turing-Attention-Kern ist der 27B-Hebel.
- **14:05 Nachtrag — Turing-Prefill-Attention** f9ac81b6b (`csrc/sm70_turbomind/ops/paged_prefill_attention_sm75.cu`, Op
  `paged_prefill_attention_sm75`, FLASH_ATTN-Weiche `_use_turing_prefill`: SM75 der eigenen Karte, d=256, fp16-KV, kausal, ohne
  Fenster/Softcap/Sinks, ab `flash_attn_turing_prefill_min_query_len` = 65 Query-Token). Aufbau: 128 GQA-gepackte Zeilen je CTA
  (8 Warps × 16, Q in Registern), K/V-Kacheln 32 Schlüssel doppelt gepuffert (64 KB), nächste Kachel in zwei Registerhälften
  vorgeladen, 32-Bit-Offsets, Seitengröße als Template (16/32/64), O-Umskalierung übersprungen bei Faktor 1. Weg dorthin
  (`scratchpad/turing/attn/`): v1 64 Zeilen × 2 CTAs 39,7 TFLOPS; ncu zeigte L2-Treffer 98 %, DRAM 1 % → nicht bandbreiten-,
  sondern latenzgebunden (Stalls: feste Latenz 2,8, Smem 1,4, global 1,2 je Befehl); Rechenobergrenze ohne Laden 83 TFLOPS.
  Ergebnis RTX, 27B-Ranggrößen, ms je Aufruf FA2 → eigen: 2048 Token 32k 35,3 → 13,1, 150k 165,8 → 61,5 (61 TFLOPS); 512
  Token 150k 52,5 → 20,0; 96 Token 24,6 → 19,8; 64 Token FA2 5,3 vs 19,9 (FA2 teilt den Kontext) → Schwelle 65. Fehler gegen
  fp32-Referenz gleich FA2 in allen Fällen (q=1, kv=1/17, Batch aus 5, Seiten 16/32/64).
- **14:20 Nachtrag — 27B-Profil mit Turing-Attention** (`nsys/q27-stages-turing-1021`, fm f9ac81b6b): 150k-Prefill 207,9 s
  (gestern 267,9 s, −22 %), `paged_prefill_attention_kernel` 46,8 s statt FA2-splitkv 110 s → Weiche greift im Betrieb.
  Neue Rangliste je RTX: NCCL-Allreduce 46 % (95,9 s), cuBLAS-GEMMs 20,6 %, NVFP4-Entpacken 4,8 %, FP8-Entpacken 1,2 %.
  Größter 27B-Hebel jetzt Kommunikation (Überlappung / eigener 2-Rang-Host-Allreduce, siehe Gedächtnis).
- **GLM-Zweig auf Turing** `glm53-turing-2026-10-21` = 1ddebbbd7 (Merge von glm53-flash-fp4local auf f9ac81b6b, im Baum
  `1Cat-vLLM-glm53`, Turing-`_C` kopiert): `qpn_prepack` mit `scales=None` + Ordnung; CSF-Ausweitung schreibt über
  `qpn_scale_entries` (Inverse der Skalentabelle aus `_fragment_tables`, ersetzt `_qpn_lane`); CSF-Test in beiden Ordnungen.
  Bootskript für den ersten Start mit Speichermessung: `glm53_boot_2026-10-21.sh text|image`.
- **15:40 Nachtrag — Volta-MoE und GLM-Inbetriebnahme.** Volta übernimmt die Turing-Struktur (7ee89582f, `_C` c869d134c3ee im
  Prüfbaum): NT 2 Spaltenkacheln, Split 8 (16/10 nur wo 8 nicht teilt), RB 2 Prefill / 1 Decode; `nacc` 2 (ohne Aufrufer)
  entfernt. V100 µs alt → neu (`scratchpad/turing/volta2_v100.log`, ohne Nebenlast): DSv4-512 w13 4979 → 4374, w2
  2441 → 2395; GLM-512 6878 → 5954, 3567 → 3218; Decode 0,80–0,97. Erster Volta-Lauf (`volta1`) streute wegen paralleler
  Testsuite und hatte eine selbst eingebaute Decode-Regression (+18 %, Ladereihenfolge) — behoben.
  GLM erster Start: Fehlerkette, je Fix mit Test auf `glm53-turing-2026-10-21`: (1) 3856a7b67 MLA-Prefill-Auswahl band die
  Flash-V100-Laufzeit vor dem Binden (1Cat-Upstream-Code); (2) 434b350c2 Direct-I/O kannte U16/U32 nicht (CSF-Seitenbasen);
  (3) 5cc9779e1 CSF-Teile wurden nach Umschreiben des Namens nicht erkannt; (4) 08fbcdf68 ausgenommener LM-Head bekam
  `UnquantizedLinearMethod`, die im Fork LinearBase-Attribute braucht → `None`/Embedding-Methode; (5) 7104b7d46 + 0cac9351d
  MLA-Kontextpuffer: „8 Anfragen“ bzw. „4 Seiten“ bei Hybrid-Seiten 8576 Token → 2,1 GiB Profilierungspuffer je Stufe
  (Speicherschnappschuss `PROFILE_MEMSNAP_PATH`, Pfad muss unter `~/.cache` liegen: llama-swap hat `PrivateTmp`), jetzt
  ≤ max_num_seqs × max_model_len. Stand davor je Stufe (GB): V100 Gewichte 29,97 von 33,05, KV −1,65; PP4 47,96 von 49,23,
  KV −1,14; PP0 +1,34. SM70-Graph-Reserve = gemessene Aktivierungsspitze (`get_sm70_cudagraph_memory_reserve`, Override
  `VLLM_V2_CUDAGRAPH_MEM_MIB`). Testeintrag jetzt GMU 0,98. Zwischenfall 14:45: zwei Bootskripte gleichzeitig → Config 52 s
  leer, wiederhergestellt; Skript jetzt mit flock, eindeutigem Backup, Signal-Trap und Abbruch vor den Qualitätsfragen bei
  gescheitertem Boot. **Sechster Start 15:39 (0cac9351d, GMU 0,98): Speicher passt** (KV V100 je ~+1,05 GB, PP0 +3,02,
  PP4 +0,55; 41 506 KV-Token; Aktivierungsspitze 1,15 GB), dann Fehler 6 bei der Graph-Aufnahme auf PP0 (RTX):
  `sparse_attn_indexer_kpool.py:347 assert q_quant.dtype == torch.float16`. Übergabe in HANDOVER.md (21.10. 15:55).
- **16:40 Nachtrag — Fehler 6 behoben, vorbestehende Testfehler behoben, neuer DSv4-Hebel.** 37143bf1d: der Erzeuger der
  GLM-Indexer-Query fragte exakt SM 7.0 und quantisierte auf der RTX nach FP8, der Op erwartet fp16 auf allen Karten vor Ampere
  → beide fragen `is_pre_ampere_cuda_platform()` (Wert im Konstruktor). e51b3b877 merged 7ee89582f (Volta-MoE) in den GLM-Zweig,
  `_C` c869d134c3ee kopiert. 076e37e67: die drei vorbestehenden Testdateien (auch auf 1Cat main rot) an den Code angepasst —
  `test_pp` (Diagnosekanal fehlte beim Bau ohne Konstruktor), `test_sm70_modelopt_nvfp4` (patchte das nicht mehr gefragte
  `should_prepare_turbomind`), `test_sm70_glm53_modelopt_nvfp4` (Skinny-Zulassung festgelegt). GLM-Liste 23 Dateien grün
  (`pytest_glm53merge_2026-10-21/`; eine Datei lief mit Zwischenstand, einzeln auf RTX + V100 grün), Volta/Attention-Tests
  7ee89582f grün. `run_pytest_per_file.sh`: relativer `-o`-Pfad brach nach `cd` in den Baum → `realpath`.
  **Siebter GLM-Start (16:20):** Graph-Aufnahme auf allen Stufen bestanden, dann kompilierte jede Stufe beim ersten Durchlauf
  Triton-Kerne für sm_75 (PP0 4 min) → llama-swap brach nach 15 min ab (der `healthCheckTimeout` je Eintrag wirkt nicht, nur
  der globale 900 s). Triton-Cache gefüllt, achter Start 16:37 läuft.
  **DSv4-Engpass sind die RTX-Stufen** (`nsys/ds-stages-turing-1021`, Kernzeit ohne NCCL): RTX 50,9 / 51,8 s, V100 47,0 / 47,5 /
  48,4 s → jede RTX-Einsparung bis ~3,4 s wirkt direkt. RTX-Posten außer MoE: Indexer-Scores über cuBLAS (`s1688gemm` 4,07 s) +
  Kopfsumme (`_relu_weight_headsum` 2,80 s) = 6,9 s, FP8-QPN8 5,9 s (Formen bei 512 Token: wqa_wkv 4096→1536 41 TFLOPS,
  wq_b 1024→32768 58, wo_b/Shared-Expert →4096 56, Indexer-wq_b 1024→8192 46). V100 dichtes FP8 = Entpacken (1,5 s) + cuBLAS.
  **Fusionierter Indexer-Scorer für Turing** (Zweig `turing-kernels-2026-10-21`, uncommittet, `indexer_prefill_scores_sm75.cu`,
  Op `indexer_prefill_scores_sm75`, Weiche `_turing_fused_prefill_scores` in `deepseek_v4/sm70/indexer.py`, 32/64 Köpfe):
  je Warp ein Token × 32 Köpfe Q in Registern, Schlüsselkachel 64 e4m3 → fp16 in Smem (doppelt), m16n8k8, Scores auf fp16
  gerundet wie der cuBLAS-Weg, ReLU × Gewicht, Kopfsumme in Registern + Shuffle-Reduce-Scatter, nur [Token, Keys] fp32 in den
  Speicher (statt 64 MiB Zwischenpuffer je 1024 Keys). 196 Register, kein Spill. Prüfstand `scratchpad/turing/idx/`, Sweep-
  Prüfstand FP8-QPN8 `scratchpad/turing/qpn8/` (10 Kachelvarianten) — beide warten auf freie GPUs.
- **19:45 Nachtrag — GLM-Zeichensalat: Ursache gefunden und behoben (58e0e6cde, gepusht).** Achter Start (16:37) bootete in
  531 s (Speicherspitzen MiB Boot 0=45419 1=30600 2=47275 3=30584 4=30382, 41 506 KV-Token, 17,5 tok/s), Antworten auf allen
  8 Fragen Unsinn. Eingrenzung: Mini-Checkpoints der ersten 4/8/20 Schichten (Byte-Kopie, `~/.cache/glm53-mini*`): 4 Schichten
  = transformers-Referenz (Top-10 gleich, Logprobs ±0,01), V100 = RTX, eager = kompiliert, PP2 und Präfix-Caching sauber.
  Diagnose-Boot (eager, `VLLM_DFLASH_DEBUG_TARGET_LAYER_TRACE=1`): keine nicht-endlichen Werte, aber MLA-Decode-Ausgabe exakt 0
  in allen 11 MLA-Schichten. 20-Schichten-Nachbau PP5 (`0,1,4,3,2`): Schicht 11/15/19 betroffen, Indexer liefert 28 gültige
  Top-k, Metadaten gleich, aber KV schon nach dem Prefill null, weil `fused_qkv_a_proj`/`q_b_proj`/`o_proj` null (nie geladen).
  Ursache: FP32-Blockskala steht in manchen Shards vor dem FP8-Gewicht; `dequantize_mxfp8_weight_pairs` hielt das Gewicht bis
  Stromende zurück, `AutoWeightsLoader` ruft das Sprachmodell je Präfix-Lauf einzeln auf, der Paarpuffer verwarf das halbe Paar
  still. Fix: Paarstufe gibt Skala und Gewicht immer direkt hintereinander aus und läuft im obersten `load_weights`; Abbruch bei
  unvollständigem Paar; PP-Prüfung in den FP8-Paarladern. Nachbau danach: alle Projektionen geladen, KV gefüllt, Direct-I/O = mmap.
  Gemessen nebenbei (freie RTX): fusionierter Indexer-Scorer gleiche Genauigkeit wie cuBLAS-Weg (max. Fehler gegen fp64 identisch),
  −54 bis −59 % (37 500 Keys 11,0 → 4,5 ms); FP8-QPN8-Sweep: keine Kachelvariante schlägt Produktion (cuBLAS auf fp16 wäre 1,5×,
  bräuchte aber eine fp16-Kopie ~1,3 GB je RTX-Stufe → nicht verfolgt). Neunter Start mit Fix läuft.
- **22:20 Nachtrag — GLM-5.3 rechnet korrekt (85b95af2c, gepusht).** Der Paar-Fix allein änderte nichts (Antwort byte-gleich);
  Perplexität 21 036 auf deutschem Text. Modulweise gegen transformers fp32 mit vLLMs eigenen Eingängen: CSF-Entpacker 42/42
  byte-gleich, MoE 42/42 (rel. ≤ 1,9e-2, Kosinus ≥ 0,99999), KDA im Vollmodell 34/34 falsch (Kosinus 0,10–0,89), im Mini richtig.
  Gewichtsvergleich aller Decoder-Parameter gegen den Checkpoint im Worker (`scratchpad/glm/glm_weight_check.py`): KDA b/f_a/
  g_a/f_b/g_b, MLA `kv_b_proj`, Indexer `wq_b` leer — alle in `tensors/native-QB.safetensors` (Unterordner); der Lader globbte
  nur den obersten Ordner, ohne Fehler. Die Mini-Ausschnitte hatten die Datei nach oben kopiert und waren darum richtig.
  Fix im Lader (`indexed_shards_in_subfolders`, Abbruch bei nicht geladenen Index-Shards ohne eigene Muster). Danach
  (Sonde, PP5 13,7,7,7,11, GMU 0,98): 1 090 Parameter gleich, Perplexität **1,98**, „Die Hauptstadt von Frankreich ist“ →
  „ Paris. Paris ist die größte Stadt…“. Zwölfter Start über llama-swap: erste Antwort nach 326 s „…</think>Paris“; 8 Fragen
  gelesen: Zug 84 km/h, Logik David/Ben, Code-Bug +1 mit Leerliste, Zusammenfassung zwei korrekte Sätze, Englisch Rayleigh +
  Weg, Kuanda zurückgewiesen (bestanden); Motor und Primzahl inhaltlich richtig, an 600 Token im Denken abgeschnitten.
  Decode 17,2–17,6 tok/s (≈ 57–58 ms/Token, ohne Spekulation), KV 41 506 Token. **Für AIfred-Intelligence (Textvariante,
  GMU 0,98, 16k):** Spitzen memory.used MiB Boot+erste Antwort 0=45419 1=30342 2=47295 3=30546 4=30382, Qualitätsfragen
  0=44577 1=29934 2=46895 3=29916 4=29796 (Karten 0/2 RTX 48 GB, 1/3/4 V100 32 GB); Bildvariante steht noch aus.
  Testeintrag-Vorlagen jetzt mit `--enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm45` (laut README).

**Nachtrag 21.10. 10:35: sm_75-Bau der eigenen Kernfamilie gebaut und getestet, A/B DSv4 + 27B läuft; Flash-Next liegt auf
/mnt/speicher; GLM-5.3 Weg B als Fork-Zweig (4417a4c04), Tests grün bis auf vorbestehende Fehler. Produktion unverändert 79e07bfef.**
- **sm_75** (Zweig `sm75-native-sass-2026-10-21` = 79e07bfef + 2f70712b0 + 5028a3fc4, Prüfbaum `1Cat-vLLM-sm75` (umbenannt aus
  moegrid), Bau `build_sm75_2026-10-21b.out`, 09:45–09:48): erster Bau scheiterte an `nvcc fatal: Unsupported gpu architecture
  'compute_70;75'` — `cmake_parse_arguments` hält ein gequotetes „70;75“ als ein Element, daher ungequotet übergeben (5028a3fc4).
  Cubins danach: `_C` 73 sm_70 + 56 sm_75 (vorher 1), alle neun Zusatzbibliotheken (`_h3_*`, `_sm70_*`, Sampler) sm_70 + sm_75;
  `_moe_C`, `_C_gguf`, `_C_stable_libtorch`, `cumem_allocator`, `spinloop` bytegleich zu Prod (Marlin und Routen unberührt).
  Tests (`pytest_sm75_2026-10-21/`, 154 Kerntest-Dateien je Prozess, GPU 0 RTX + 1 V100): 145 grün, 9 mit Fehlschlägen; 8 davon
  auf Prod identisch (`pytest_sm75prod_2026-10-21/`: trtllm_kvfp8, vit_fp8_quant, silu_mul_fp8 ×2, sm70_mtp_lossless,
  sm70_gdn_ba_verify, sm70_gemm_workspace, flash_v100_compact_pages); `test_sm70_flash_v100_anchored_swa.py` läuft nur im
  Prüfbaum (Prod überspringt: das veraltete Wurzelverzeichnis `1Cat-vLLM-work/flash_attn_v100/` vom 05.10. verdeckt im
  Baum-cwd das Paket) und scheitert auf der RTX mit „Kernel supports only Volta GPUs“ — Test ohne Geräteauswahl. Produktion lädt
  das richtige Paket (llama-swap cwd `/`, venv löst auf `flash-attention-v100/flash_attn_v100` vom 18.10. auf).
  A/B `ab_sm75_2026-10-21.log` ab 10:32 (MODELS `ds q27`, fm mit eigenem Compile-Cache `~/.cache/vllm-sm75`, weil
  `vllm-forkmain` alte 27B-Graphen mit split 16 halten kann). Peers vorher gefragt: ViroSpore und AIfred-Intelligence ohne Bedarf.
- **Flash-Next verschoben** (`move_flashnext_2026-10-21.log`, 09:26–09:57): 24 Dateien (124 GB) nach
  `/mnt/speicher/models/Qwen3.8-Flash-Next-180B-A4B-NVFP4-MTP-nvidia-fc694b5`, jede gegen ihren Blob-Hash geprüft, Snapshot-Links
  umgebogen, SSD-Blobs gelöscht (nur `.gitattributes` blieb, der Glob überspringt Punktdateien). SSD 48 → 171 GB frei (81 %).
- **GLM-5.3 Weg B** (Zweig `glm53-flash-fp4local` 4417a4c04 auf 79e07bfef, gepusht; Worktree `1Cat-vLLM-glm53`, umbenannt aus
  qpn8turing, Prod-Bibliotheken kopiert): Spiegel `~/.cache/claude-wip/2026-10-19/glmfork` (ganze Dateien auf Basis 4651800f7)
  per `git merge-file` gegen Basis eingespielt, ohne Konflikt, Prod-Änderungen seit 19.10. erhalten. pre-commit nachgezogen: mypy
  (CSF-Ausnahmen als Dict, Protokoll `CsfScaleConsumer` statt Backend-Name `SM70_SKINNY` in `modelopt`), Architektur-Hook
  (Indexer nutzt `is_pre_ampere_cuda_platform` direkt, Kommentare ohne Generationsnamen), alle neuen Fähigkeitsabfragen auf das
  eigene Gerät (`residual.get_device()` bzw. `current_device_index`). Tests (GPU 2 RTX + 3 V100): CSF 13, Skinny 77, mHC/KDA/KPool/
  glm5next/ModelOpt/Prozessor grün; vorbestehend auch auf 79e07bfef: `test_pp.py` (2, `_pp_aux_dump` bei `__new__`-Modell),
  `test_sm70_glm53_modelopt_nvfp4.py` (1) und `test_sm70_modelopt_nvfp4.py` (3, je ohne vLLM-Config-Kontext). `test_kda.py`
  braucht beim ersten Lauf ~10 min Triton-Autotuning (danach 4,9 s).
- **Reparaturpaket vorbestehender Testfehler (offen):** die sechs GLM/ModelOpt-Tests oben, `anchored_swa` (Geräteauswahl), das
  veraltete `flash_attn_v100/`-Wurzelverzeichnis im Prod-Baum durch Symlinks ersetzen (wie in den Prüfbäumen).

**Nachtrag 21.10. 09:00: Grid-A/B bestanden, Produktion seit 08:45 = 79e07bfef (Freigabe Peuqui), Kontrolle DSv4 + 27B
bestanden, Tag `verified-2026-10-21-moegrid`. Flash-Next eingefroren (Peuqui 21.10.); sm_75-Bau der eigenen Kernfamilie folgt.**
- **Kontrolle** (`prodcheck_2026-10-21_moegrid.log`, 08:46–09:22): DSv4 Greedy und alle 8 Qualitätsantworten byte-gleich zum
  fm-Arm der Grid-A/B; Langkontext 33k / 178k / 287k: Prefill 12,34 / 79,05 / 144,26 s, Schritt 65,7 / 82,6 / 89,4 ms (53,7 /
  43,1 / 35,2 tok/s). 27B (Graphen neu kompiliert, Split-Regel wirkt): Greedy 3/3 identisch zur Referenz; tok/s (mehr besser)
  Prosa 74,2–74,5 → 75,4–75,6, Code 114,3–114,9 → 115,9–116,1, Bearbeitung 118,8–119,1 → 120,7 (Schritt 33 ms); 184k 54,2 ms /
  50,7 tok/s, 250k 62,4 ms / 40,7 tok/s, Prefill 250k 565,99 s (gleich). Von 8 Qualitätsantworten 7 byte-gleich zur Kontrolle vom
  20.10.; die Zug-Aufgabe ist anders formuliert, gleich richtig (41/12 h, 287 · 12/41 = 84 km/h, beide an derselben Längengrenze
  abgeschnitten) — neuer Compile-Artefaktsatz, die Codeänderungen berühren die 27B nicht (0314585ac betrifft nur den Blockweg mit
  max_split_k ≥ 32). Speicherspitzen 27B 0=48031 2=48031 MiB (Messung).
- **DSv4-A/B** (`ab_moegrid_ds_2026-10-21.log`, 07:41–08:43, prod 4da0bcfa4 gegen fm 79e07bfef, A/B/A/B nach fm-Kaltboot;
  Prefill s, weniger besser): 32k 14,66/14,66 → 12,32/12,33; 178k 112,73/112,71 → 79,03/79,00 (1583 → 2259 tok/s, −29,9 %);
  287k 222,29/222,16 → 144,76/144,25 (1292 → 1986 tok/s, −35,0 %); 35,7k-Langprompts 15,1–15,2 → 12,4–12,6. Gegen e1cb50fd9
  aus `ab_dsv4sm_2026-10-21.log` (12,94 / 82,17 / 149,73 s): −4,8 / −3,8 / −3,5 % = Grid-Fix allein. Decode (ms weniger, tok/s
  mehr besser) wie e1cb50fd9: kurz Prosa 62 → 61 ms (47,2 → 46,9–47,0 tok/s), Code 65 → 63 (67,4–67,7 → 71,6–71,7), Bearbeitung
  70 → 69 (80,4–80,9 → 82,2–82,8); 35k 70–71 → 68–69; 178k 87,3–87,5 → 83,5–83,8; 287k 93,2–93,5 → 89,6–90,4. **Texte:** Greedy
  und alle 8 Qualitätsantworten in allen fm-Boots byte-gleich zu den fm-Boots von e1cb50fd9 (Grid-Fix Ende-zu-Ende bitgleich),
  Prod in allen vier Prod-Boots byte-gleich; Langkontexttexte streuen in beiden Armen, angelesen zusammenhängend und gleichwertig.
  Speicherspitzen (MiB) fm 0=39193 1=32158 2=47285 3=32158 4=32158 = e1cb50fd9.
- **Flash-Next PP4** (`ab_moegrid_2026-10-21.log`, 06:49–07:40, Prefill s): 29k ~7,6 → 6,7–7,2; 184k 71,4/71,4 → 65,0/68,9;
  250k 79,9/81,3 → 60,1/71,8; Decode gleich (62–64 / 67 ms). Beide Arme langsamer als die Kontrolle vom 20.10. (56,4 s bei 184k):
  3.300–3.700 memory.high-Treffer und Swap an der PLE-Plattenstufe. TP2×PP2 übersprungen (Kette um 07:40:50 nach pp4-fm-b
  beendet, Config = Backup, keine Restprozesse).
- **Umstellung 08:45** (Freigabe Peuqui 21.10. „Umstellung frei“): ff `prod-fork-main` 4da0bcfa4 → 79e07bfef (gepusht), `_C`
  2a78916c2e7f (alte bec73f532fe6 in `~/.cache/prod-switch-2026-09-29/_C-vor-2026-10-21-moegrid/`); die 27B-Caches mit
  eingebranntem split 16, laut Journal des Prod-Boots vom 20.10. 20:49 geladen (`torch_aot_compile/a64204a2a77f…`,
  `7e4353dce08f…`, Compile-Cache `f753253985`), nach `~/.cache/prod-switch-2026-09-29/aot-27b-vor-2026-10-21/` verschoben (die
  übrigen split-16-Ordner gehören zu Varianten-Einträgen). Kontrolle `prodcheck_2026-10-21_moegrid.log` (Modus `prodonce`,
  MODELS `ds q27`). Rücksprung: Tag `verified-2026-10-20-qpn8-turing` + alte `_C` + AOT-Ordner zurück.
- **Flash-Next eingefroren** (Peuqui 21.10.): keine Optimierung und Messungen mehr; Schwerpunkt DSv4, als Nächstes GLM-5.3-Flash.
  Gewichte (124 GB) gehen nach `/mnt/speicher/models/Qwen3.8-Flash-Next-180B-A4B-NVFP4-MTP-nvidia-fc694b5` (Skript
  `move_flashnext_to_hdd_2026-10-21.sh`: Kopie, Prüfung gegen die Blob-Hashes, dann Snapshot-Links umbiegen und SSD-Blobs
  löschen; llama-swap-Einträge bleiben bootfähig). Fork-Code und die PRs #1234–#1237 bleiben.
- **sm_75 für die eigene Kernfamilie** (Peuqui 21.10. „Sm75 müssen wir freischalten“; Zweig `sm75-native-sass-2026-10-21` im
  Bau-Baum, noch nicht gebaut): `TORCH_CUDA_ARCH_LIST="7.0;7.5"` allein wäre falsch — die SM70-TurboMind-Familie ist in CMake
  fest auf `"7.0"` geschnitten (bekäme kein sm_75), und ein gemischter Marlin-Bau lässt die Volta-Marlin-Kerne weg
  (`MARLIN_SM70_ARCHS AND NOT MARLIN_OTHER_ARCHS`). Stattdessen bleibt die Liste 7.0, und eine Variable `SM70_FAMILY_ARCHS`
  („7.0;7.5“) gilt für TurboMind-Ops, Ring/Host-Reduce, Sampler und die acht Zusatzbibliotheken (h3, QSA, Router, Exact-Reduce,
  Sparse-Attention). Geprüft: die SM75-Zweige in den TurboMind-Headern geben nur `ldmatrix`/`m16n8k8`-Hilfen frei, die die
  sm70_884-Kerne nicht rufen; `sm70_grouped_long` (Header mit `#error` außer sm_70) hängt an `_vllm_fa2_C` und bleibt sm_70.

**Nachtrag 21.10. 07:00: Annahme von e1cb50fd9 über 18 Runden innerhalb der Streuung (Englisch −1,7 ± 1,2 Punkte) →
Umstellung entscheidet Peuqui; Skinny-MoE-Grid auf min(Plätze, Experten) begrenzt (79e07bfef, bitgleich, Kern −8 bis
−47 %), A/B läuft. Produktion unverändert 4da0bcfa4.**
- **Annahme e1cb50fd9, Runden 6–17** (`ab_dsv4sm_accept2_2026-10-21.log`, 06:11–06:34, ein Boot, RUN_TAG `sm2-`) gegen Prod
  4da0bcfa4 Runden 6–17 (`ab_qpn8split_accept2_2026-10-20.log`). Aus den Rohzählern über 18 Runden (Akzeptanz %, mehr besser):
  Prosa 36,21 → 35,49, Englisch 37,34 → 35,72, Code 71,52 → 71,94, Bearbeitung 93,34 → 93,32. **Die Runden 0–5 sind gegen Prod
  vorbelastet:** 4da0bcfa4 kam am 20.10. nach genau diesen Seeds in Produktion (Prosa 37,13 gegen 23e34b03c 35,41; e1cb50fd9
  35,23). Frische Runden 6–17 (Differenz je Runde ± Standardfehler, Punkte): Prosa −0,16 ± 0,35, Englisch −1,64 ± 1,23, Code
  +0,02 ± 1,75, Bearbeitung −0,06 ± 0,13 → innerhalb der Streuung; Englisch (kleinste Stichprobe, 4655 Token in 12 Runden)
  liegt als einzige Kategorie in beiden Hälften niedriger (−1,4 / −1,7). Zum Vergleich 5669da106: Prosa, Englisch und Code
  über 18 Runden identisch zu Prod (Prompts ≤ 2048 Token wählen alle Keys, Texte byte-gleich), Bearbeitung 93,23.
- **Skinny-MoE-Grid** (79e07bfef, Zweig `skinny-moe-grid-2026-10-21` = e1cb50fd9 + dies, gepusht; Worktree `1Cat-vLLM-moegrid`,
  umbenannt aus dem erledigten `1Cat-vLLM-lookahead`; `_C` 2a78916c2e7f, Bauskript `build_moegrid_2026-10-21.sh`): Der grouped
  QPN-Kern startete je Routing-Platz eine Grid-Zeile (S = Token × Top-k), Arbeit haben höchstens E Gruppen — DSv4 T512 3072
  Zeilen für ≤ 256 Gruppen, Flash-Next T748 7480 für 512; der ncu-Bericht vom 22.09. zeigt 393.216 Blöcke je w13-Aufruf, ~92 %
  lesen nur `goff` und enden. Grid-y jetzt min(S, E) (statisch, CUDA-Graph-tauglich); Decode (S < E) startet wie bisher. 1Cat
  main hat dieselbe Zeile (PR-Kandidat). CUDA-Graph-Mikrobench (Scratchpad `moegrid/moe_grid_bench.py`: Kernquelle mit nur der
  Grid-Zeile geändert gegen die Produktions-`_C`, beide sm_70-SASS, synthetische Gewichte, gleichverteiltes Routing; µs je
  Aufruf, weniger besser; alle Ausgaben bitgleich):

  | Form | RTX w13 | RTX w2 | V100 w13 | V100 w2 |
  |---|---|---|---|---|
  | DSv4 T512 (E256, Top-6) | 7070 → 6506 | 3546 → 3250 | 5524 → 5004 | 3004 → 2442 |
  | Flash-Next PP T748 (E512, Top-10) | 3800 → 3297 | 2682 → 2002 | 3127 → 2567 | 2557 → 1634 |
  | Flash-Next TP2 T748 (inter 320) | 1961 → 1653 | 2113 → 1329 | 1663 → 1275 | 1977 → 1052 |
  | Flash-Next T2048 | 9367 → 7990 | 6593 → 4841 | 7552 → 6038 | 6378 → 3727 |
  | Decode T6 | gleich | gleich | gleich | gleich |

  Tests `tests/kernels/moe/test_skinny_sm70_moe.py` 77 passed (V100 und RTX) mit der neu gebauten `_C`, pre-commit grün; die
  gebaute `_C` im Mikrobench gegengeprüft (so schnell wie die Variante).
- **Nebenbefund sm_75-SASS:** Die Produktions-`_C` enthält 73 sm_70-Cubins und 1 sm_75 (`TORCH_CUDA_ARCH_LIST=7.0`), die RTX
  führen also fast alle eigenen Kerne als sm_70-SASS aus. Dieselbe MoE-Quelle mit sm_75-SASS ist auf der RTX 1–4 % schneller
  (Decode Flash-Next w2 10 %), auf der V100 gleich. Kandidat: `_C` für `7.0;7.5` bauen (generisch, alle eigenen Kerne), eigene A/B.
- **A/B ab 06:49** (`ab_moegrid_2026-10-21.log`, MODELS `pp4 tp2 ds`, prod 4da0bcfa4 gegen fm 79e07bfef, A/B/A/B nach fm-Kaltboot).
  Flash-Next nutzt keine QPN8-FP8-Linears → fm unterscheidet sich dort von Prod nur durch den Grid-Fix; DSv4-fm zusätzlich
  gegen fm e1cb50fd9 aus `ab_dsv4sm_2026-10-21.log` (Texte müssen byte-gleich sein).
- Upstream 21.10.: 1Cat main unverändert seit 13.10. (6f3557c97); neu #1242 (Flash-Next GGUF IQ3_S auf 4× V100-16GB) und #1243
  (DSv4.1 EXL3 auf 8× V100), beide nicht unsere Pfade. AIfred-Dienst weiterhin gestoppt (kein 06:45-Job).

**Nachtrag 21.10. früh (Morgenbericht): DSv4-Kandidat 5669da106 bestanden (Prefill 150k −16,7 %, 250k −22,2 %, Texte und
Annahme gleich) → Umstellung entscheidet Peuqui; Sparse-Softmax e1cb50fd9 obendrauf (Prefill-Durchgang RTX −47 %), A/B:
Prefill 150k −27,1 %, 250k −32,6 % gegen Prod (gegen 5669da106 −12,5 / −13,5 %), Schritt 1–4 ms kürzer, Texte gelesen gleichwertig, Annahme in 6 Runden gemischt (Prosa −1,9, Code +1,6 Punkte) → vor einer Umstellung 18 Annahmerunden; Profile aller Einträge ausgewertet. Produktion unverändert 4da0bcfa4, Config gleich Produktion.**
- **Split-Regel ohne split 32** (0314585ac, Zweig `qpn8-fp8-turing`; Archiv-Tag `archive-qpn8split32-2026-10-21` auf
  6c0ef8efb): split 32 senkte die DSv4-Annahme in 8 von 8 Vergleichen (Prosa 37,1 → 35,6 / 35,8 → 35,4 %, Code 71,6 → 70,5 /
  71,5 → 70,4 %) ohne Schrittgewinn → entfernt; Regel 2 (split 8, 27B +1,4–1,8 %) bleibt.
- **DSv4-Indexer-Prefill-Epilog** (5669da106, Zweig `dsv4-prod-next-2026-10-21` = 0314585ac + Epilog): las die FP16-Score-Kachel
  mit 2 Keys je Thread (RTX 105, V100 184 GB/s); 8 Keys je Thread 562 / 782 GB/s. A/B `ab_dsv4idx_2026-10-21.log` (00:10–01:15,
  prod 4da0bcfa4 / fm 5669da106, A/B/A/B; Prefill s, weniger besser): 32k 14,66/14,66 → 14,16/14,15; 150k 112,79/112,76 →
  93,94/93,96 (1582 → 1900 tok/s); 250k 222,35/222,50 → 173,07/173,14 (1291 → 1658 tok/s). Schritt gleich (kurz 62/65/70 ms
  = 47,2/67,5/80,4–81,1 tok/s; 150k 87–88 ms; 250k 93–94 ms). Greedy und alle 8 Qualitätstexte in allen 5 Boots byte-gleich;
  Langkontexttexte streuen schon prod-a gegen prod-b, alle gelesen: gleichwertig. Speicherspitzen gleich.
  Annahme (`ab_dsv4idx_accept_2026-10-21.log`, fm Runden 0–17 gegen Prod 0–5 + 6–17 gewichtet; Akzeptanz %, mehr besser):
  Prosa 36,23 → 36,2, Englisch 37,33 → 37,3, Code 71,53 → 71,5, Bearbeitung 93,37 → 93,2 (Streuung zwischen Bäumen am selben
  Commit 93,2–93,3); Tokenzahlen exakt gleich. → **bestanden**.
- **Sparse-MLA-Softmax** (e1cb50fd9, Zweig `dsv4-sparse-softmax-2026-10-21` = 5669da106 + dies): im Profil lagen 820 von
  1434 µs je 128-Token-Durchgang in sechs elementweisen Torch-Ops um die zwei BLAS-Aufrufe (Broadcast-`masked_fill_` über die
  gesammelten Schlüssel allein 395 µs). Neu: Gather schreibt Nullen für unbenutzte Plätze, ein Triton-Kern für scale, Maske,
  Sink, FP32-Softmax und FP16-Ausgabe; Puffer 140 → 110 MiB. CUDA-Graph-Mikrobench (µs, weniger besser): Prefill W640 RTX
  1438,3 → 755,7, V100 1178,7 → 632,0; W2176 RTX 4666,8 → 2367,7, V100 3760,3 → 1983,5; Decode C4 V100 146,5 → 96,5. Fehler gegen
  FP64 gleich, 99,2–99,8 % bitgleich, Rest ≤ 3e-5. Tests grün (V100 29, RTX 17 + 12 übersprungen), pre-commit/mypy grün.
  A/B `ab_dsv4sm_2026-10-21.log` (prod 4da0bcfa4 / fm e1cb50fd9): 02:26–03:29, A/B/A/B nach einem ungezählten Kaltboot; Prefill s, weniger besser (tok/s mehr besser): 32k 14,67/14,66 →
  12,94/12,94 (−11,8 %, 2228 → 2525 tok/s); 150k 112,71/112,70 → 82,20/82,14 (−27,1 %, 1584 → 2172 tok/s); 250k 222,26/222,19 →
  149,73/149,72 (−32,6 %, 1292 → 1917 tok/s). Gegen 5669da106 aus dem A/B 00:10 (14,16 / 93,95 / 173,1 s): −8,6 / −12,5 / −13,5 %.
  Schritt (ms, weniger besser; tok/s aus dem Log): kurz Prosa 62 → 61 (47,2 → 46,9–47,0 tok/s), Code 65–66 → 63 (66,9–67,5 →
  71,6–71,8 tok/s, Annahme/Runde 4,41 → 4,54), Bearbeitung 70 → 69 (80,7–81,4 → 82,3–82,8 tok/s); 35k-Prosa 70–72 → 68–69;
  150k 86,8–86,9 → 84,5–84,9; 250k 93,6–93,8 → 90,4–90,8. Texte: je Arm in allen Boots byte-gleich (Greedy 3, Qualität 8),
  zwischen den Armen alle verschieden (neue Reduktionsreihenfolge im Softmax); alle gelesen: Motor, Primzahl (fm überspringt
  gerade Zahlen, Beispiele richtig), Zug 84 km/h, Kuanda zurückgewiesen (fm nennt zusätzlich Kenneth Kaunda als mögliche
  Verwechslung, nichts erfunden → bestanden), Logik, Code-Bug, Zusammenfassung zwei Sätze, Englisch Rayleigh: gleichwertig.
  Langkontexttexte streuen in beiden Armen (auch prod-a gegen prod-b), gelesen gleichwertig. Speicherspitzen Messung (MiB) fm
  0=39193 1=32158 2=47285 3=32158 4=32158 gegen prod 0=39233 1=32178 2=47345 3=32178 4=32178 (20–60 MiB weniger).
  Annahme (`ab_dsv4sm_accept_2026-10-21.log`, fm Runden 0–5 gegen Prod 0–5; Akzeptanz %, mehr besser): Prosa 37,1 → 35,2,
  Englisch 37,6 → 36,3, Code 71,6 → 73,2, Bearbeitung 93,3 → 93,3; Tokenzahlen verschieden (12487 / 2265 / 2789 / 11100), weil
  die Texte abweichen. Sechs Runden reichen für ±2 Punkte nicht (split 32 fiel in 8 von 8 Vergleichen, hier gemischt) →
  **Tempo klar besser, Annahme offen: 18 Runden vor der Umstellung.**
- **Profile** (`nsys/{ds-stages-1020,pp4-stages-1021,tp2-stages-1021,q27-stages-1021}`, je ~150k-Prefill; Anteil an der
  Kernzeit der Stufe):
  - DSv4 PP5 (90,7 s): RTX-Stufen Engstelle (V100 warten 24,5–26,1 s); Skinny-MoE 36 %, Indexer-Epilog 16 % (behoben),
    Sparse-Attention ~19 % (Hilfsschritte behoben).
  - Flash-Next PP4 (43,2 s): MoE 35–47 % auf allen Stufen (Häppchen 748 Token); Engstelle V100-Stufe 2 mit 15 Schichten
    (wartet 2,5 s, RTX-Stufen 10,3 / 13,4 s). 11,10,15,12 stammt aus dem 29k-Sweep vom 15.10.; für langen Kontext lohnt ein
    eigener Sweep (Speichergrenzen siehe 15.10.).
  - Flash-Next TP2×PP2 (83,9 s): MoE 27–34 %, Allreduce 28–30 % (7,9 MB je Aufruf, 3,9 ms).
  - 27B TP2 (267,9 s): `flash_fwd_splitkv_kernel` 40,4 % (108 s, grob 20 TFLOPS bei Kopfdim 256), Allreduce 35,6 % (95 s).
  - RTX/V100 je Aufruf (~1,3 = Bandbreite): Ausreißer nur kleine Triton-Kerne ohne Auslagerung (STACK 0): hc_combine_norm
    1,59, qsa_lexicographic_topk 1,48, hc_gate_mix 1,48, qnorm_rope 1,47, inverse_rope 1,38 — je ≤ 2 % Stufenzeit.
- **NCCL-Allreduce ist über die Umgebung ausgereizt** (Mikrobench je Nachrichtengröße, RTX-Paar 0,2 und V100-Paar 1,3): ab
  1 MB 2,1 GB/s Nutzlast je Rang, gleich für PROTO Simple/LL, Puffer 1/4 MB; 4–16 Kanäle +3–4 %. Karten an PCIe Gen3 x4.
  `NCCL_SHM_USE_CUDA_MEMCPY=1` hebt große Nachrichten auf 2,6 GB/s (+23 %), verdoppelt aber den Decode-Allreduce (27B 4×5120:
  57,6 → 103–108 µs) und gilt je Prozess → verworfen. Hebel nur strukturell: Überlappung oder eigener Host-Allreduce.
- **Skinny-MoE mit 32 statt 16 Zeilen je Gewichtsladung (RB 4)**: auf V100 1,10–1,35× langsamer (DSv4 und Flash-Next, 512–2048
  Token), bitgleich → das Neulesen der Gewichte ist nicht die Bremse. Vermutung: je Block nur 32 Ausgabespalten, die
  Aktivierungen werden je Spaltenkachel neu gelesen (w13 bei 512 Token ~3,2 GB L2-Verkehr je Aufruf gegen 2,28 GB Gewichte).
  Marlin-MoE als Ersatz scheidet aus (Decode 37 % langsamer, zweites Layout = doppelter Speicher).
- **Rangliste nächster Hebel (Vorschlag):** 1. Umstellung auf 5669da106 (Tempo und Annahme bestanden) oder gleich e1cb50fd9, wenn dessen 18 Annahmerunden halten (vorher die 27B-AOT-Ordner `a64204a2a77f…`,
  `7e4353dce08f…` und Compile-Cache `f753253985` verschieben, Kontrolle `run_prodcheck_qpn8split_2026-10-21.sh`); 2. Prefill-
  Pfad im Skinny-MoE mit breiteren Spaltenkacheln, auf Turing m16n8k8 (größter Posten in DSv4 und Flash-Next); 3. 27B-Langkontext-
  Attention auf Turing (FA2 splitkv, d 256); 4. TP-Allreduce überlappen; 5. PP4-Aufteilung für langen Kontext; 6. die kleinen
  Triton-Kerne. PR-Angebote an 1Cat für Indexer-Epilog und Sparse-Softmax (unser Code) auf Peuquis Ansage.

**Nachtrag 20.10. 21:20: Produktion seit 20:12 = 4da0bcfa4 (QPN8-Turing-Kern M 9–512), Kontrolle bestanden, Tag
`verified-2026-10-20-qpn8-turing`; Split-Regel 6c0ef8efb an der 27B +1,4–1,8 % Decode, DSv4-A/B dazu läuft.**
- Umstellung nach Peuquis Freigabe: ff `prod-fork-main` 23e34b03c → 4da0bcfa4, `_C` bec73f532fe6 (alte 57721a8c440d in
  `~/.cache/prod-switch-2026-09-29/_C-vor-2026-10-20-qpn8turing/`). Kontrolle `prodcheck_2026-10-20_qpn8.log` (20:13–21:11,
  Modus `prodonce`): Flash-Next PP4/TP2 und 27B greedy identisch, alle acht Qualitätstexte byte-gleich zur Kontrolle vom
  Morgen (`sw-`); DSv4 greedy 2/3 anders als die Referenz, aber Greedy und Qualitätstexte byte-gleich zu allen drei fm-Boots
  des A/B 2 (dort händisch gelesen), Antworten noch einmal gelesen, alle bestanden. Langkontext wie bisher (DSv4 250k 222,47 s
  Prefill, 92,9 ms / 32,8 tok/s; 27B 250k 565,94 s, 62,8 ms / 40,5 tok/s).
- Erste `memory.used`-Spitzen (MiB je Karte, Index nach PCI-Bus, 0 und 2 RTX mit 49152, 1/3/4 V100 mit 32768; Messphase):
  DSv4 PP5 0=39233 1=32178 2=47345 3=32178 4=32178; Flash-Next PP4 0=43325 1=31536 2=22885 3=31564; TP2×PP2 0=46739
  1=31666 2=46739 3=31666; 27B TP2 0=47979 2=47979.
- 27B-A/B der Split-Regel (`ab_qpn8split_2026-10-20.log`, 18:15–20:11, prod 23e34b03c → fm 6c0ef8efb mit eigenem Compile-Cache;
  tok/s mehr, ms weniger besser): Prosa 74,2–74,5 → 75,6–75,7, Code 114,3–114,9 → 116,4–116,9, Bearbeitung 118,8–119,1 →
  120,6–121,0 tok/s (Schritt 33–34 → 32–33 ms); 184k 54,6–54,7 ms / 50,7 tok/s → 54,2 ms / 51,1–51,2 tok/s, 250k 62,8–62,9 ms /
  40,4–40,5 tok/s → 62,4 ms / 40,7 tok/s; Prefill gleich (250k 565,86 → 565,82–566,04 s). Greedy und Texte in allen Boots
  byte-gleich.
- AOT-Falle belegt: Die Inductor-Artefakte unter `torch_aot_compile/<Schlüssel>` tragen die Split-Literale (z. B.
  `turing_fp8_qpn8_linear.default(…, 5120, 8, 2, False)`), der Schlüssel enthält keinen Code-Hash. Die Produktions-27B in
  `~/.cache/vllm` hat split 16 eingebrannt → bei der Umstellung auf 6c0ef8efb ihre AOT-Ordner beiseiteschieben (verschieben,
  nicht löschen), sonst wirkt die Regel dort nicht.
- DSv4-A/B prod 4da0bcfa4 gegen fm 6c0ef8efb ab 21:15 (`ab_qpn8split_ds_2026-10-20.log`); die Regel ändert dort wq_a und wkv
  (split 32) auf allen Stufen.

**Nachtrag 20.10. 17:20: QPN8-Turing — Decode-Vorteil war Messartefakt; Weiche jetzt M ≤ 8 gepackter Kern, M 9–512 neuer
Kern (4da0bcfa4); DSv4-A/B: Schritt gleich, Prefill −0,5 %, Qualität gleich; Annahmeprüfung läuft, nicht in Produktion.**
- KORREKTUR: Alle Operator-Messungen bis 16:00 (auch „Operator im Wechsel gemessen“ im Nachtrag 09:10 und die Aussage „v4
  im Decode 0,3–3 % schneller“ im Commit 40cea0e5b) setzten CUDA-Events um EINZELNE Aufrufe und maßen den Python-Dispatch
  mit. Im CUDA-Graph (`qpn8proto/graph_eval.py`, 20 Aufrufe je Graph, neu/alt, weniger besser): M 1–8 1,01–1,28 auf 10 von
  13 Formen (DSv4 wq_a/wq_b/idx_wq_b/wo_b/shared_w13/shared_w2/main_proj, 27B qkv/in_proj/gate_up), 0,78–1,02 auf wkv/o_proj/
  down; M 16–64 0,16–0,60. Daher 4da0bcfa4: M ≤ 8 wieder der gepackte m8n8k4-Kern auf Volta UND Turing, Turing M 9–512 der
  neue Kern, darüber Dense + cuBLAS; Test `test_turing_decode_keeps_the_packed_gemm` (bitgleich zum gepackten Kern).
- v3 (zwei K-Schritte Vorladen) verworfen: BM16 +1,1–1,6 %, BM32 +3,5 % langsamer (Register 54→64 / 72→82). v4 = Skala mit
  den Codes laden (40cea0e5b): bitgleich zu v2 in 840 Konfigurationen, im Graph BM16/32/64 gleich (±2 %), BM128 0,879–0,926.
- DSv4-A/B 1 mit 40cea0e5b (`ab_qpn8turing_ds_2026-10-20.log`, 14:40–15:49): Decode-Schritt +1 ms (Code 65 → 66, Bearbeitung
  70 → 71 ms), Prefill −0,5 % → nicht umgestellt.
- DSv4-A/B 2 mit 4da0bcfa4 (`ab_qpn8turing_ds2_2026-10-20.log`, 16:02–17:10, prod → fm; ms und s weniger, tok/s mehr besser):
  Schritt Prosa 62–63 → 62, Code 65 → 65, Bearbeitung 70 → 70 ms, Langprompt 35,7k 70,0–70,4 → 70,4–70,5 ms; Prefill 32k
  14,76–14,77 → 14,63–14,66 s, 150k 113,40–113,41 → 112,71–112,74 s (1574 → 1583–1584 tok/s), 250k 223,59 → 222,42 s (1284 → 1291
  tok/s). tok/s der festen Greedy-Prompts: Prosa 48,3 → 47,2 (Annahme je Runde 3,02 → 2,94), Code 73,5–73,6 → 67,6–67,7 (4,78
  → 4,41), Bearbeitung 80,7–81,2 → 80,4–80,9 — andere Textverläufe, weil der Prefill M 9–512 anders rundet (im A/B 1 lag fm
  bei Prosa vorn: 50,8 gegen 48,3); Langprompts je 8 Anfragen 45,27 → 44,56 und 43,50 → 42,35 tok/s bei einer Streuung von
  38,2–50,3 innerhalb von prod. Texte je Arm über die Boots byte-gleich; zwischen den Armen 7 von 8 Antworten und Greedy 2/3
  anders, händisch gelesen alle richtig und gleichwertig. Rechengenauigkeit (`qpn8proto/precision_ds.py`, DSv4-Formen, M 9–512):
  neuer Kern 2,05–2,09e-4 gegen FP64, Rekonstruktion + torch.mm gleich oder bis 1,57× schlechter.
- Annahme bei AIfreds Sampling (Temperatur 1,0, top_k 40, min_p 0,1; je Arm ein Boot, 48 Anfragen; `run_ab_qpn8turing_accept_
  2026-10-20.sh 4da0bcfa4 accept`, Log `ab_qpn8turing_accept_2026-10-20.log`, 17:17–17:44; prod → fm, mehr besser): Prosa
  Akzeptanz 35,4 → 37,1 %, Annahme je Runde 2,77 → 2,86, 42,0 → 43,3 tok/s; Englisch 38,2 → 37,6 %, 2,91 → 2,88, 43,1 → 42,7;
  Code 72,0 → 71,6 %, 4,60 → 4,58, 67,3 → 67,2; Bearbeitung 93,5 → 93,2 %, 5,68 → 5,66, 77,6 → 77,3; Schritt gleich (66,0/
  67,5/68,4→68,2/73,2→73,3 ms). Texte ohne Schleifen, alle 12 Umbenennungen vollständig, Stichproben gelesen gleichwertig.
  → Tempo UND Qualität mindestens gleich. Umstellung vorbereitet (ff `prod-fork-main` → 4da0bcfa4, `_C` bec73f532fe6 statt
  57721a8c440d, sonst keine nativen Unterschiede), um 17:48 vom Auto-Modus-Klassifizierer abgelehnt und nicht ausgeführt;
  Produktion unverändert 23e34b03c. Kontrolle nach der Umstellung: Modus `prodonce`, MODELS="ds pp4 tp2 q27".
- Split-Sweep des gepackten Kerns im CUDA-Graph (`qpn8proto/graph_sweep.py`, RTX GPU 2, M 1–8; beste/heutige Wahl, weniger
  besser): DSv4 wq_a 0,85–0,90 und wkv 0,79–0,90 mit split 32 statt 16, sonst 0,97–1,00 (DSv4 < 0,2 % je Schritt); 27B-FP8-
  Formen o_proj/out_proj 0,78–0,90 und down_proj 0,73–0,87 mit split 8 statt 16 (down M=4 90,6 → 77,2 µs), sonst gleich. Die
  Split-Tabelle `_SM70_FP8_QPN8_CONFIGS` ist geräteunabhängig und auf V100 vermessen.
- 18:20: Ursache und Regel. Ein CTA deckt 32 Spalten mit split_k Warps (32·split Threads); Turing 1024 Threads/SM → split 16
  = 2 CTAs/SM = 144 Plätze, N = 5120 (160 CTAs) läuft eine zweite Welle mit 16 CTAs; V100 2048 → 320 Plätze. Gegensweep V100
  und Prüfformen (`graph_sweep_gpu1.json`, `probe_sweep_gpu1/2.json`): split 32 bei CTAs ≤ SMs und K ≥ 4096 auf beiden Geräten
  bis 21 % (RTX) / 28 % (V100) schneller, höchstens 2 % langsamer; split 8 bei Turing-Schwanzwelle (2 Wellen, Rest < SMs/2)
  3–27 % schneller, auf der V100 in gleicher Lage 18–24 % LANGSAMER. Commit 6c0ef8efb (`qpn8-fp8-turing`, nur Python):
  `fp8_qpn8_occupancy_split_k` in `sm70_turbomind.py`, genutzt vom Blockweg (max 32) und vom Weg je Tensor (max 16, wegen der
  M-9–32-Kerne). Die Produktions-27B rechnet alle Attention-Projektionen FP8 je Tensor → o_proj/out_proj (K 3072, N 5120) bekommt
  split 8 (gerechnet ~0,3 ms/Schritt); Fehler gegen FP64 unverändert 4,1–4,9e-4. Tests RTX 113/10, V100 96/27, CPU 33 passed,
  pre-commit + mypy grün. A/B 27B prod gegen fm 6c0ef8efb ab 18:15 (`ab_qpn8split_2026-10-20.log`, fm mit eigenem
  `VLLM_CACHE_ROOT=~/.cache/vllm-qpn8split`, weil der AOT-Cache ohne Code-Hash sonst alte Graphen mit split 16 lädt; DSv4 läuft
  ohne torch.compile, dessen A/Bs sind davon nicht betroffen).
- 27B-Entwurfsvokabular (Lauf 18:01): Variante bootet nicht, `draft_token_map needs an unquantized lm_head` — der lm_head der
  Produktions-27B ist NVFP4 (meine Annahme „FP16, 1,27 GB je Rang“ war falsch; NVFP4 ~0,32 GB je Rang, Hebel gerechnet nur ~0,9
  ms). Lauf abgebrochen, Config = Backup. Bräuchte einen eingeschränkten NVFP4-Kopf.

**Nachtrag 20.10. 14:05: QPN8-Turing-Kern im FP8-27B-A/B nur +0,5–1 % (Texte gleich, nicht in Produktion); #1240 an 1Cat; Stillstandswächter.**
- A/B/A/B FP8-27B prod 23e34b03c gegen fm 7f343a791 (`ab_q27fp8turing_2026-10-20.log`, 09:07–11:18; tok/s mehr, ms und s
  weniger besser): Greedy 3 und alle acht Qualitätstexte in allen gezählten Boots byte-gleich (nur fm-kalt Frage 2 anders,
  gleichwertig). Decode prod → fm: Prosa 56,3–56,9 → 56,9–57,4, Code 82,6–84,5 → 83,2–85,1, Bearbeitung 86,9–87,0 →
  87,4–87,6 tok/s; 184k 67,1 ms / 39,4 tok/s → 66,8–66,9 ms / 39,5 tok/s; 250k 75,0 ms / 35,2 tok/s → 74,7–74,8 ms /
  35,8 tok/s; Prefill gleich (29k 34,2–34,3 s, 184k 351,6–351,7 s, 250k 556,4–556,5 s).
- nsys-Decode 128 Token (`nsys/q27fp8turing-1020/`, beide RTX summiert): QPN8-Linears 2574,4 ms (`fp8_qpn8_sm70_kernel`,
  27.352×) + Entpacken 187,8 ms + cuBLAS 90,3 ms (Prefill M=27) → 2510,7 ms (`fp8_qpn8_mma_sm75_kernel`, 27.872×) +
  Split-Reduktion 76,6 ms; alle Kerne 4854,0 → 4595,0 ms. Die Linears sind rund die Hälfte des Decodes und laufen beim alten
  Kern schon bei ~85 % der 613 GB/s → im Decode höchstens ~3,7 ms je Schritt drin. v3 (zwei Schritte Vorladen, Skala vorab,
  BM ≤ 32) im Fork-Baum geschrieben, ungebaut; Messung als Nächstes.
- #1240 an 1Cat gesendet (Freigabe Peuqui): `get_replay_boundaries` ohne EAGLE-Drop liefert ausgerichtete Grenzen; Zweig
  `pr-replay-boundaries-align` df743d36f gegen main 6f3557c97, Live = Entwurf, merge-tree gegen alle 125 offenen PR-Köpfe ohne
  Zusatzkonflikt. Volle `tests/v1/core` hängt auf main UND PR in `test_scheduler_e2e.py::test_concurrent_partial_prefill`
  (EngineCore wartet, nur im Gesamtlauf; einzeln grün) — erster Lauf stand dadurch 11:28–13:20 still.
- Daraus: `~/.cache/bench-scripts/watch_job.sh <pid|unit:NAME> <min> <log>...` meldet Ende UND Stillstand (rc 3); große
  Testsuiten künftig eine Datei je pytest-Prozess.

**Nachtrag 20.10. 09:10: QPN8-Block-FP8 auf Turing — neuer m16n8k8-Kern auf den QPN8-Codes (Zweig `qpn8-fp8-turing`
7f343a791, nicht in Produktion), A/B FP8-27B läuft.** Auftrag Peuqui 06:20 („für Turing optimieren und notfalls den Kernel
neu schreiben“). Messdateien `~/.cache/bench-scripts/qpn8_turing_2026-10-20/`; ms weniger, GB/s und tok/s mehr besser.
- Kartenbenchmark (`card_gpu0/1.json`, 27B-TP2-Formen): heute bei M 9–64 ganze Matrix je Aufruf entpackt + cuBLAS, auf der
  RTX z. B. gate_up M=16 1,072 ms gegen 0,176 ms bei M=4 (6×); M=512 1,968 gegen cuBLAS-auf-FP16 1,237 ms; Decode o_proj/down
  auf der RTX 268–393 GB/s von 613 (Turing 1024 Threads/SM → split 16 = 2 Blöcke/SM, zweite Welle fast leer; Sweep
  `sweep_gpu0/1.json`: split 8 −9 bis −19 % auf der RTX, V100-Produktionswahl höchstens 3 % vom Besten).
- Neuer Kern `csrc/sm70_turbomind/ops/fp8_qpn8_mma_sm75.cu`: Kachel BM×128×32, Codes beim Staging in Shared Memory entpackt
  und blockskaliert (B-Operand = Dense-Rekonstruktion bitgleich), ldmatrix + `mma.m16n8k8`, gruppierte Blockreihenfolge,
  Split-K über CTAs mit FP32-Teilsummen in fester Reihenfolge; Kachel/Split aus einem Wellenmodell über die Belegung der
  Kernvarianten (an `grid_measure.json` angepasst: im Mittel 1,9 % hinter dem besten Kandidaten). Keine zweite Gewichtskopie.
  Decoder + Lane-Zuordnung in `fp8_qpn8_codes_sm70.cuh` (SSOT für beide Kerne); sm_75-Code im 7.0-Bau per Quelldatei-Gencode.
  Turing nimmt den Kern für M=1..512 (darüber Dense+cuBLAS schneller: 1,15–1,75× bei M ≥ 1024, nur ~50 TFLOPS).
- Operator im Wechsel gemessen (`interleaved.py`, RTX; enthält den Python-Dispatch, siehe Korrektur 17:20): qkv M=1/4/8/16 0,0821/0,0831/0,0922/0,4622 → 0,0754/0,0753/0,0762/
  0,0828 ms; in_proj 0,0922/0,0922/0,0942/0,4818 → 0,0780/0,0804/0,0864/0,0960 ms; Fehler gegen FP64 2,0–2,1e-4 (cuBLAS
  2,0–3,6e-4). Tests `test_sm70_qpn8_block_fp8.py`: RTX 110 passed / 10 skipped, V100 96 passed / 24 skipped; pre-commit grün.
- Nur DSv4 nutzt in Produktion Block-FP8-QPN8 auf der RTX (PP0/PP4; Flash-Next PP4/TP2 und 27B-NVFP4 nicht) → vor jeder
  Umstellung DSv4-A/B nötig.
- FP8-27B (`Qwen/Qwen3.8-27B-FP8`) einmal auf Produktion (`q27fp8_once_2026-10-20.log`): 29k-Prefill 34,3 s (NVFP4 35,4),
  Decode 46 ms (NVFP4 33): Prosa 56,3–56,7 / Code 83,1–83,5 / Bearbeitung 86,7–86,8 tok/s (NVFP4 74,5 / 114,8–114,9 /
  118,8–119,2); 184k 351,5 s, 67,1 ms / 39,1 tok/s (NVFP4 358,5 s, 54,5 ms / 50,8); 250k 556,2 s, 75,0 ms / 35,2 tok/s
  (NVFP4 565,6 s, 62,8 ms / 40,5). Qualität von Hand: alle acht richtig, Deutsch sauberer als NVFP4 (Motor-Text), Kuanda
  in beiden zurückgewiesen. Einzellauf, keine Tempo-Aussage.

**Nachtrag 20.10. 06:20: Lookahead-Block-Hashes in Produktion (23e34b03c), Kontrolle aller Modelle bestanden; Textabweichung im Test-Arm = Compile-Artefakte.**
- Commits: 175c8c11f fix(core) ausgerichtete Replay-Grenzen, 45dc306a5 DSpark behält den Drop, 23e34b03c Testreparatur
  `test_async_scheduler` (handgebauter Scheduler ohne `mixed_prefill_budget` seit 1cabc7ce9 und ohne
  `use_lookahead_block_hashes`; auch auf Produktion und 1Cat main rot). Gepusht nach fork. ruff/mypy grün, die drei
  betroffenen Testdateien grün; volle `tests/v1/core` abgebrochen (startet eine EngineCore auf GPU 1, kollidiert mit Boots).
- PP4 A/B/A/B 03:48–04:39 (`ab_lookahead2_pp4_2026-10-20.log`; s/ms weniger, tok/s mehr besser), Produktion → Lookahead:
  29k wiederholt 1,4–1,5 → 0,3–0,4 s; Bearbeitung wiederholt 1,6 → 0,3/0,6 s; 29k kalt gleich (7,5–15,4 s); Decode
  Bearbeitung 54 ms = 92,0–92,6 → 92,7 tok/s, Code 76,7–79,4 → 75,5–81,2 tok/s; 184k 71,2–71,7 → 71,6–72,0 s und
  62,1–62,5 → 62,0–62,4 ms; 250k 81,8–88,7 → 81,5–85,8 s und 66,5–67,3 → 66,5–67,1 ms.
- TP2 einmal (`lookahead2_tp2_once_2026-10-20.log`): Greedy identisch; 29k wiederholt 0,2–0,3 s; Decode 45 ms = Prosa
  55–57, Code 92–94, Bearbeitung 110 tok/s; 184k 81,8 s / 54,2 ms, 250k 109,9 s / 58,7 ms (Einzellauf, kein A/B; gestern
  97,6–98,7 / 130,0–135,3 s in beiden Armen — nicht als Gewinn werten).
- Texte: Greedy jetzt in allen Lookahead-Boots = Referenz (Fix wirkt dort). Qualitätsfragen PP4: je Arm über alle Boots
  byte-gleich, zwischen den Armen 5 von 8 anders (Motor, Kuanda, Logik, Zusammenfassung, Englisch), gelesen alle richtig
  und gleichwertig (Kuanda: Nichtexistenz benannt, Coandă in keinem Arm). Drei der PP4-Lookahead-Varianten sind byte-gleich
  mit der TP2-Produktion → dieselben Kippstellen, die schon der Topologiewechsel umlegt. Langkontext-Texte weichen ab.
  Zustandsblock 1616 Token: keine Qualitätsfrage erreicht eine Blockgrenze → die Abweichung kommt nicht aus der
  Prefill-/Decode-Teilung. Greedy (direkt nach dem Boot) gleich, Qualität und Decode-Prosa (nach den langen Prompts mit
  Präfixtreffern) anders → Verdacht auf Abhängigkeit von der Cache-Vorgeschichte. E1 und Kontrollboot vom 19./20.10.
  liefen nur mit Greedy (pvsmoke), die Qualitätsfragen hatten keine Gegenprobe.
- Diagnose 04:52–05:17 (Logs `qualdiag_2026-10-20.log`, `qualdiag_e1q_2026-10-20.log`, `qualdiag_ccq_2026-10-20.log`):
  je Arm frisch = nach den langen Prompts (keine Abhängigkeit von der Cache-Vorgeschichte). e1q (Lookahead-Baum,
  `disable_lookahead_block_hashes: true`, `vllm-forkmain`, Compile-Verzeichnis ef0d081ba2) = Lookahead-Texte; ccq
  (Produktionscode, `vllm-forkmain`, 429a9df94b) = ein dritter Textsatz; Produktion (`~/.cache/vllm`, 429a9df94b) =
  Referenz. → Die Qualitätstexte folgen dem Compile-Artefaktsatz (Cache-Pfad + Code-Hash), nicht dem Lookahead-Schalter;
  Greedy überall gleich. Die Lookahead-Logik änderte nur Greedy-Text 3 (Teilung bei n−1, behoben).
- **Umstellung 05:18:53:** `prod-fork-main` per ff auf 23e34b03c (nur Python + Doku, `.so` unverändert; Rücksprung Tag
  `verified-2026-10-18-ple-cascade-runtime-merge`). Kontrolle aller Modelle `prodcheck_2026-10-20_lookahead.log`
  (Tags `sw-`, DSv4 zuerst). Erster Boot je Modell kompiliert neu (Code-Hash gewechselt).
- **Kontrolle 05:19–06:17 bestanden** (`prodcheck_2026-10-20_lookahead.log`): alle vier Greedy identisch; Qualitätsantworten
  byte-gleich mit der bisherigen Produktion bei DSv4, PP4, TP2 und 27B (27B auch Langkontext). DSv4: Bearbeitung 5,69 je
  Runde, 81,1–81,2 tok/s wie vorher (DSpark-Ausschluss greift), 184k 113,3 s / 86,8 ms, 250k 223,1 s / 93,1 ms. PP4:
  29k wiederholt 0,3 s, Bearbeitung wiederholt 0,6 s, Decode 54 ms = 92,6–92,7 tok/s. TP2: 29k wiederholt 0,2–0,3 s,
  Decode 45 ms = Bearbeitung 110,2 tok/s. 27B: 29k wiederholt 0,7–0,8 s (vorher 1,7 s), Decode 33–34 ms = Prosa 74,5 /
  Code 114,8–114,9 / Bearbeitung 118,8–119,2 tok/s, 184k 358,5 s / 54,5 ms, 250k 565,6 s / 62,8 ms. Tag
  `verified-2026-10-20-lookahead-block-hashes` (auf 23e34b03c), `prod-fork-main` und Tag nach fork gepusht.
- 27B-FP8 (offiziell `Qwen/Qwen3.8-27B-FP8`, Block 128, MTP in FP8, 28,7 GiB) für einen Qualitätsvergleich geladen nach
  `/mnt/speicher/models/Qwen3.8-27B-Dense-FP8-Block128-MTP-Qwen`. Auf den RTX läuft Block-FP8 schon über
  `QPN8Fp8BlockScaledMMLinearKernel` (`fp8_block.py`, SM70/72/75; DSv4-PP0 nutzt ihn); `fp8.py:352` sperrt nur den Volta-TurboMind-Weg.
  Turing-Optimierung (M > 8 entpackt die ganze Matrix je Aufruf) → Gedächtnis `project_qpn8_fp8_turing`. GGUF-Recherche: siehe Gedächtnis
  `reference_1cat_gguf_path_status` (Schnellpfade nur SM70, kein MTP aus GGUF, kein DSv4/GLM).

**Nachtrag 20.10. 03:45: 27B DFlash2 + Prompt-Lookup verliert gegen MTP und gegen DFlash2 allein → verworfen.**
- A/B/A/B 01:46–03:37 (`ab_dflash2lookup096_2026-10-20.log`), Produktion (MTP k=3) gegen Variante (DFlash2 k=7 +
  Prompt-Lookup, `--gpu-memory-utilization 0.96`); beide Boots je Arm gleich (tok/s mehr, ms/s weniger besser):
  Prosa 74,2–74,6 → 58,8–58,9 tok/s (33 → 43 ms je Runde), Code 114,7–114,9 → 146,2–146,6, Bearbeitung 118,9–119,0 →
  152,4–152,8; 29k-Prosa 50,8–63,7 → 38,7–49,7 tok/s; Decode 184k 50,2 → 44,9 tok/s (55,2 → 63,0 ms), 250k 40,0–40,1 →
  37,2 (63,4–63,5 → 69,6–69,7 ms); Prefill 184k 358,4 → 336,0 s, 250k 565,6 → 526,6 s, 29k 35,3–35,5 → 34,0–34,1 s.
- Gegen DFlash2 allein (19.10.): Code 163,5 → 146,4, Bearbeitung 190,0 → 152,6, Prosa 61,7 → 58,8 tok/s; Annahme je
  Runde Bearbeitung 7,95 → 6,72, Code 6,72 → 6,33 (Lookup-Vorschläge verdrängen bessere Entwurfsvorschläge, achte
  Position nie angenommen), Runde 41–42 → 43–44 ms. Der Prefill-Vorteil gehört zu DFlash2 selbst (19.10.: 250k 530 s).
- Texte: Greedy 3, acht Qualitätsantworten und Langkontext in allen fünf Boots byte-gleich (Produktion = Variante).

**Nachtrag 20.10. 02:00: Ursache der Lookahead-Textabweichung bei Flash-Next gefunden (Prefill-Teilung bei n−1), Fix im Baum.**
- TP2×PP2 Lookahead (Nachtreihe 00:17–01:20, Werte a/b; s/ms weniger, tok/s mehr besser): 29k wiederholt 1,3–1,4 →
  0,3–0,4 s; kalt 11,8–11,9 s gleich; Decode 45 ms = Prosa 53–55 / Code 91–95 / Bearbeitung 110 tok/s gleich; 184k
  97,6–98,7 s / 54 ms gleich; 250k 130,0–135,3 s / 58–59 ms gleich. Texte wie PP4: je Arm über Boots gleich, Greedy 3
  und Motor/Zug/Kuanda weichen zwischen den Armen ab (gelesen: alle richtig).
- Kontrollboot (Produktionscode, `VLLM_CACHE_ROOT` des Lookahead-Arms) = Referenz. Er lud laut Journal dieselben
  AOT-Graphen (`torch_aot_compile`, Schlüssel ohne Code-Hash) und dieselben Inductor-Kerne → Artefakte unschuldig.
  Lookahead-Baum mit `disable_lookahead_block_hashes: true` (gleicher Cache `ef0d081ba2`) = Referenz → die Logik.
- Ursache: `KVCacheCoordinator.get_replay_boundaries` gibt ohne Drop-Gruppen die rohen Positionen `(n−1, n)` zurück;
  `_mamba_block_aligned_split` nimmt sie als Haltepunkte → jeder Prefill endet zuerst bei n−1, das letzte Token kommt in
  einem eigenen Schritt (ein Schritt mehr, andere GDN-Rundung, der Zustand bei n−1 ist nie cachebar). Gleich in 1Cat main
  6f3557c97 für jedes Hybridmodell ohne EAGLE-Drop mit Sparse-Retention; Produktion bisher nicht betroffen (alle Mamba-
  Modelle mit MTP-Drop), 27B nicht betroffen (Annahme und Texte in beiden Armen gleich). Fix: beide Zweige liefern
  ausgerichtete Grenzen (Scheduler und `reachable_block_mask` lesen dieselbe Wahrheit) + Test; dazu DSpark-Ausschluss.
- DFlash2-Lookup 27B: Variantenarm brach mit `--gpu-memory-utilization 0.98` und den Graphen 16/32/48 beim Aufwärmen der
  Prompt-Logprobs mit OOM ab (1,19 GiB angefordert, 0,52 frei); Lauf gestoppt (Trap lief nicht, Config von Hand zurück),
  neu mit 0.96 nur im Variantenarm (`run_dflash2lookup096_start.sh`): Smoke Greedy identisch, A/B/A/B ab 01:46.
- GLM-DFlash2-Entwurf auf der Datenplatte: `/mnt/speicher/models/GLM-5.3-Flash-DFlash2-Drafter-1.2B-BF16-release-7d74cdd`
  (1Cats Vergleichsarm) und `…-main-bf582e4` (neuester Checkpoint 31.08.), je 2,2 GiB. Nachtrag 18.11.2026: beide
  nicht mehr auf `/mnt/speicher`; einzige Kopie des BF16-release-Entwurfs ist `/home/mp/models/…-BF16-release-7d74cdd`
  (Quelle des produktiven FP8-Block128-Entwurfs), `…-main-bf582e4` liegt nirgends mehr. Nachtrag 19.11.2026 (Peuqui,
  ausgeführt von AIfred): der BF16-release-Entwurf liegt nur noch als Archiv
  `/mnt/speicher/models/GLM-5.3-Flash-DFlash2-Drafter-1.2B-BF16-release-7d74cdd.tar.zst` (+ `.sha256`, gegen das
  Original geprüft); `/home/mp/models/…-BF16-release-7d74cdd` ist gelöscht, der FP8-Block128-Entwurf in `~/models` bleibt.
- Weiter: Tests `tests/v1/core`, Commit, A/B/A/B Flash-Next PP4+TP2 mit Fix (`run_lookahead2_start.sh`, `la2-`), dann
  Umstellung und Kontrolle aller Modelle vor 06:45.

**Nachtrag 20.10. früh: GLM-5.3-Flash-Inbetriebnahme vorbereitet (Code gebaut, noch nicht im Fork); Lookahead DSv4 ohne Gewinn.**
- Lookahead DSv4 (Nachtreihe 22:14–23:23): wiederholter 36k-Prompt in beiden Armen 0,4–0,6 s, Bearbeitung Annahme
  5,69 → 5,66–5,67 und 81,1–81,2 → 80,5–80,9 tok/s (alle 4 Boots), Greedy + Qualität byte-gleich → DSpark aus dem
  Lookahead nehmen (wie Upstream #61589: nur EAGLE/MTP).
- Lookahead Flash-Next PP4 (23:23–00:17): wiederholter 29k-Prompt 1,4–1,5 → 0,3–0,4 s, Bearbeitung 1,6 → 0,6 s; Code und
  Bearbeitung gleich. Greedy Text 3 und 5 von 8 Qualitätsantworten weichen im Lookahead-Arm ab (in allen drei fm-Boots
  gleich, beide prod-Boots = Referenz); händisch gelesen alle richtig. Ursache offen: Lookahead-Code oder
  Compile-/Autotune-Artefakte (fm-Einträge nutzen `VLLM_CACHE_ROOT=…/vllm-forkmain`) → Kontroll-Boot Produktionscode mit
  diesem Cache (`run_cachecontrol_start.sh`, Log `cachecontrol_2026-10-20.log`) direkt nach der Nachtreihe.
- GLM-5.3-Flash-FP4-Local (165,3 GiB, `/home/mp/models/GLM-5.3-Flash-NVFP4-MTP`): Experten-Skalen `csf_32x2_v1`
  komprimiert; ausgepackt +8,1 GiB → passt nicht. Weg B: CSF bleibt im VRAM, Triton-Auspacker füllt je gruppiertem
  Skinny-Aufruf die aktiven Experten in ein gemeinsames QPN-Raster; MXFP8 beim Laden → FP16. Decoder gegen den Checkpoint
  byte-genau (decode → encode = gespeicherte Teile). Gerechnete Aufteilung PP5 `0,1,4,3,2` 13,7,7,7,11, frei ~3,1/1,9/
  1,9/1,9/0,8 GiB. Weitere Funde: KDA `chunk_kernels` ungebunden (seit 234c56abb), FP8_PB_WO-Kern nie vorbereitet
  (`modelopt.py` 809/834), GLM erbt falsches `packed_modules_mapping`, SM75-Sperren (Sparse-MLA, KPool, mHC).
  Code in `~/.cache/claude-wip/2026-10-19/` (Basis 4651800f7), Zweige nach den Messreihen (`make_branches.sh`).
- Für MTP (4,1 GiB) oder DFlash2 (incoai, 2,18 GiB) reicht der Speicher erst mit Weg C: MXFP8 in 8 Bit über einen neuen
  QPN8-Skalenmodus „je Zeile und 32er-Gruppe“ (C++ vorbereitet, Neubau nötig) + KDA-Projektion aufteilen (q/k/v
  quantisiert, b/f_a/g_a FP16). Zeilenweise Requantisierung ist nicht verlustfrei (0,006–0,01 % Werte) → verworfen.
- Peuqui 20.10.: Kartenvergleich RTX gegen V100 je Kernel, RTX-Tensorkerne voll nutzen. Plan nach dem ersten Boot:
  nsys je Stufe (Zeit je Schicht, Prefill 512er-Häppchen und Decode) → Mikrotests Skinny-MoE, QPN8, KDA, Sparse-MLA, mHC,
  CSF-Auspacker → Hebel: KDA-Prefill ist eine FLA-Triton-Kette (keine Tensorkerne auf beiden Karten, RTX halbe L1) →
  fusionierter TileLang-KDA-Kern wie GDN (dort 5 statt ~100 ms je Schicht); Skinny/QPN8 `m16n8k8` für Turing nur im
  Prefill ab ≥16 Zeilen je Experte sinnvoll (GLM 512er-Häppchen ≈ 14 Zeilen → eher größere Häppchen + m16n8k8).

**Nachtrag 19.10. nachts: A/B/A/B 27B Lookahead-Block-Hashes bestanden; Nachtreihe DSv4 + Flash-Next PP4/TP2 läuft.**
- Log `~/.cache/bench-scripts/ab_lookahead_2026-10-19.log` (fm-kalt, prod-a, fm-a, prod-b, fm-b; 20:18–22:14), Baum
  `1Cat-vLLM-lookahead` 4651800f7.
- Ausgabe: Greedy in allen 5 Boots identisch zur Referenz; die 8 Qualitätsantworten in allen 5 Boots byte-gleich (händisch
  gelesen, Befund wie Produktion, Kuanda zurückgewiesen = bestanden); Langkontext-Texte 33k/184k/250k in den 4 gezählten
  Boots byte-gleich (nur der erste lange Lauf nach dem Kaltstart weicht ab, zählt nicht). Die 29k-Läufe sind gesampelt
  (T=1,0, Texte nicht gespeichert); Längen je Arm über Boots gleich, zwischen den Armen teils anders.
- Tempo (Werte a/b; s und ms weniger besser, tok/s mehr besser):

  | Messung | Produktion | Lookahead |
  |---|---|---|
  | Erstes Token, 29k-Prompt wiederholt (4 Texte × 2) | 1,7 s (8 von 8) | 0,7–0,9 s |
  | Erstes Token, Bearbeitung 1.911 Tok wiederholt | 1,2 s | 0,6 s |
  | Prosa / Code / Bearbeitung | 74,4–74,6 / 114,6–115,2 / 118,8–119,2 tok/s | 74,5 / 114,6–114,8 / 118,7–119,2 tok/s |
  | Prefill 29k / 184k / 250k kalt | 35,3–35,5 / 358,6–358,7 / 565,8–566,0 s | 35,4–35,5 / 358,7–358,8 / 565,9 s |
  | Decode 184k | 55,2 ms, 50,2 tok/s | 54,3–55,0 ms, 50,7–51,0 tok/s |
  | Decode 250k | 63,4–63,5 ms, 40,0–40,1 tok/s | 62,6–62,7 ms, 40,8–40,9 tok/s |

- Nachtreihe ab 22:14 auf demselben Baum: DSv4, Flash-Next PP4, TP2×PP2 (`ab_lookahead_night_2026-10-19.log`, Einheit
  `lookahead-night-1019`), danach DFlash2 + Prompt-Lookup 27B (k=15, Graph-Größen 16/32/48). Produktion erst nach der
  Reihe umstellen: Die Prod-Arme laufen aus `1Cat-vLLM-work`.

**Nachtrag 19.10. spätabends: vLLM #61589 (Lookahead-Block-Hashes) portiert, A/B 27B läuft. Produktion unverändert 6bbcd40be.**
- Zweig `lookahead-block-hashes` 4651800f7 (Fork gepusht), Worktree `1Cat-vLLM-lookahead` (native .so aus der Produktion
  kopiert, `flash_attn_v100/` als Symlinks auf das getrackte Paket). Freigabe Peuqui 19.10. („Hebel 1–4 umsetzen und prüfen“).
- Inhalt: Block-Hash deckt das Folgetoken ab, Hash erst wenn es existiert; kein Eagle-Verwurf mehr; letzter Block beim Stopp
  veröffentlicht. 1Cat-Anpassung: Verwurf-Entscheidungen über `drop_eagle_group_ids` (DSv4-Gruppen sind unabhängig von
  `use_eagle` markiert), Retention-Replay-Grenzen, Mamba-Rückschau und Häppchengrenze folgen dem Verwurf; Encoder-Verschiebung
  und P/D-Grenze behalten Eagle-Semantik (`use_eagle` gegen `use_eagle_block_drop`). Aktiv mit Präfix-Cache für
  `use_eagle_kv_cache()` (MTP, EAGLE, DSpark; DFlash ohnehin ausgenommen), nicht mit KV-Connector oder Mehrschicht-MTP;
  abschaltbar per `speculative_config.disable_lookahead_block_hashes`. Compile-Hash unverändert.
- Tests: `tests/v1/core` Grundlinie 646/1 rot (bekannt: async `test_abort_request_when_structured_output_fsm_cannot_advance`),
  mit Port 670/1 rot (gleicher Test); neue Datei `tests/v1/core/test_lookahead_block_hashes.py` (24). Hybrid-Fall 1.249 Token,
  Mamba-Ausrichtung 544: ohne Spekulation 1.088, alter Verwurf 544, Lookahead 1.088. pre-commit und mypy-3.10 grün.
- DSv4 (DSpark, kein KV-Connector) bekäme den Port ebenfalls → vor einer Übernahme eigene DSv4-Reihe.
- A/B 27B: `~/.cache/bench-scripts/ab_lookahead_2026-10-19.log` (Start 20:18, `run_lookahead_start.sh`).

**Nachtrag 19.10. abends: A/B/A/B 27B DFlash2 (k=7) gegen Produktion MTP (k=3) — gemischt, Produktion bleibt MTP.**
- Aufbau: Produktion 6bbcd40be, TP2 RTX 0/2, Variante = Produktionseintrag mit `{"method":"dflash","model":…maurienne-ai
  Qwen3.8-27B-DFlash2-NVFP4-RTNcal…,"num_speculative_tokens":7,…,"sm70_dflash2":{"quant_lm_head":true}}` (PV_REPLACE in
  `~/.cache/bench-scripts/dflash2_pv_replace.txt`, Starter `run_dflash2_start.sh`). Ohne `quant_lm_head` bootet DFlash2 am
  NVFP4-Zielkopf nicht („requires an unquantized target LM head“); damit läuft der Kandidaten-TopK über volle Logits des
  quantisierten Kopfs (verlustfrei, das Ziel prüft). Der QPN8-Schnellweg greift ohnehin nur bei FP16-Kopf UND Capability 7.0.
  Log `~/.cache/bench-scripts/ab_dflash2_2026-10-19.log` (pv-kalt, prod-a, pv-a, prod-b, pv-b; 17:18–19:09).
- Ausgabe: Greedy in allen 5 Boots identisch zur Referenz, die 8 Qualitätsantworten in allen 5 Boots und beiden Armen
  wortgleich (händisch gelesen, Befund wie Produktion). 29k-Läufe sind gesampelt (T=1,0) → Texte je Arm über Boots gleich,
  zwischen den Armen verschieden (andere Zufallsfolge). Langkontext greedy: 184k und 250k in allen 5 Boots wortgleich; 33k
  je Arm über Boots gleich, zwischen den Armen ab Zeichen 752 anders („Kontinuierliches Batching“ gegen
  „Batch-Verarbeitung eingehender Anfragen in Echtzeit“), beide inhaltlich richtig — Prüfbreite 4 gegen 8 Token, andere
  Rechenform, kippt einen Fast-Gleichstand.
- Tempo (Werte a/b; tok/s mehr besser, ms und s weniger besser):

  | Messung | MTP (Produktion) | DFlash2 | DFlash2 |
  |---|---|---|---|
  | Prosa kurz, 554 Tok greedy | 74,5–74,7 tok/s, 33 ms, 2,47 Tok/Runde | 61,6–61,8 tok/s, 41 ms, 2,53 | −17 % |
  | Code, 437 Tok | 114,0–115,0 tok/s, 33 ms, 3,82 | 163,1–163,8 tok/s, 41 ms, 6,72 | +43 % |
  | Bearbeitung, 1861 Tok | 119,0–119,1 tok/s, 34 ms, 3,99 | 189,6–190,4 tok/s, 42 ms, 7,95 | +60 % |
  | Prosa nach 29k (4 Texte × 2) | 38–39 ms, 50,8–63,7 tok/s | 46–47 ms, 40,7–52,1 tok/s | Schritt +20 % |
  | Decode bei 33k (greedy) | 37,4–37,6 ms, 81,7–82,0 tok/s | 45,7 ms, 71,0 tok/s | −13 % |
  | Decode bei 184k | 55,2–55,3 ms, 50,1–50,2 tok/s | 60,4–60,5 ms, 47,1–47,2 tok/s | −6 % |
  | Decode bei 250k | 63,4–63,5 ms, 40,0–40,1 tok/s | 66,9 ms, 39,2 tok/s | −2 % |
  | Prefill 29k kalt | 35,3–35,5 s (~825 tok/s) | 34,3–34,6 s (~849 tok/s) | −3 % Zeit |
  | Prefill 184k | 358,6 s (513 tok/s) | 338,3–338,5 s (544 tok/s) | −6 % Zeit |
  | Prefill 250k | 565,9–566,0 s (442 tok/s) | 530,2–530,4 s (471 tok/s) | −6 % Zeit |
  | 29k wiederholt (Präfix-Treffer), TTFT | 1,7 s | 0,4–0,5 s | |

  Die erste lange Anfrage von prod-a (65 ms) zählt nicht. DFlash2 gewinnt, wo fast alle 7 Entwürfe treffen, und beim Prefill
  (Entwurf mit Sliding Window 2048 statt der Voll-Attention-MTP-Schicht); es verliert bei Prosa und beim Decode mit langem
  Kontext, weil eine Runde 41–47 statt 33–39 ms kostet. AIfreds Last ist überwiegend Prosa, der Entwurf sieht keine
  Bild-Embeddings („does not support external multimodal embeddings“) → keine Umstellung (Regel: Tempo UND Qualität
  mindestens gleich). Am 09./10.09. (V1, kurzer Prompt) lag DFlash2 12 % vor MTP; seitdem fiel die MTP-Runde von ~40 auf
  33 ms, die DFlash2-Runde blieb bei 41–43 ms.
- Präfix-Treffer: MTP verwirft den letzten Trefferblock (`drop_eagle_block`, Entwurfs-KV am Blockende hängt vom Folgetoken
  ab); ein Block ist beim 27B 800 Token (Hybrid-Seitenvereinheitlichung). DFlash auf V2 ist ausgenommen
  (`SpeculativeConfig.use_eagle_kv_cache`). Upstream-Lösung: vLLM #61589 (Lookahead-Hashes, offen, +927/−145).
  Beleg `prefix_hit_probe.py` (23.527-Token-Prompt, dann Folgerunde): MTP 22.400 aus dem Cache (= 28 × 800, ohne Verwurf
  wären es 23.200), 1.127 bzw. 1.272 neu gerechnet (`nsys_q27_dflash2_2026-10-19.log`, Host-Reduce aus); DFlash2 23.296
  (= 28 × 832, Maximum), 231 bzw. 386 neu gerechnet (`prefix_probe_q27_dflash2_2026-10-19.log`, Produktionsbedingungen).
  Im Profillauf lief DFlash2 bei dieser Probe in einen CUDA-OOM (0.98 Speicheranteil, NCCL statt Host-Reduce, nsys);
  unter Produktionsbedingungen nicht.
- Profil je Runde (`profile_decode_nsys_q27_dflash2_2026-10-19.sh`, Auswertung `v100-skinny/tools/nsys_round_kernels.py`,
  Greedy-Prosa, Host-Reduce aus → Allreduce über NCCL): MTP 41,0 ms / DFlash2 51,4 ms Wand (Produktion 33 / 41).
  Unterschied: Allreduce +5,25 ms (128 der 140 Aufrufe sind Zielprüfung, Nutzlast 8 statt 4 Token), NVFP4-GEMMs +2,37 ms
  (Entwurf 5 Schichten + Kandidatenkopf 0,69 ms), GDN-Update +0,67, AllGather der vollen Ziel-Logits +0,64 (MTP 0,71 ms,
  DFlash2 1,45 ms je Runde — auch MTP zahlt das), FP8 +0,54; dafür fallen ~2,4 ms MTP-Entwurf weg.
- 1Cats 17 geprüfte DFlash2-Prüfwege (`SM70_DFLASH2_VERIFIER_DEFAULTS`: fused GDN verify/metadata/norm/split, Kontext-KV-
  Graph, verify fastpath, sparse target rejection, QPN8-Rerank …) gelten nur, wenn eine Karte Capability 7.0 hat
  (`platforms/runtime_defaults.py`), und sind im Code zusätzlich an `(7, 0)` und teils an TP4 gebunden (fused GDN verify,
  Kontext-KV-Graph, sparse rejection; Metadatenwege gehören zum flash_v100-Backend). Auf dem RTX-Paar ist keiner aktiv.
  Portieren träfe nur den nicht strukturellen Teil der 8 ms; Prüfbreite und Entwurfsschichten bleiben → nicht empfohlen.

**Nachtrag 19.10. nachmittags: 1Cat #1237 gesendet (Rest von #739, Freigabe Peuqui „739 oki“); #674 nachgezogen. Produktion unverändert.**
- Ursache: `_init_offload_distributed` baute `VllmConfig()` und setzte DP1 erst danach; `ParallelConfig` übernimmt die geerbten
  `VLLM_DP_*`, `__post_init__` fragt dann Gerät 1 → IndexError mit einer sichtbaren Karte. Fix: ParallelConfig zuerst auf DP1,
  dann `VllmConfig(parallel_config=…)`. Zweiter Fehler war ein Folgefehler: der Test patchte `VLLM_DP_RANK` vor
  `VLLM_DP_RANK_LOCAL` als envs-Attribut (Standard von RANK_LOCAL = RANK) → monkeypatch stellte RANK_LOCAL = 1 als Attribut
  wieder her, alle späteren Tests liefen als DP-Rang 1; jetzt `set_lazy_env`.
- Zweig `pr-ple-offload-dp1-config` bb17a93c0 (Worktree `1Cat-vLLM-pr-dp1offload`), Log `pr_dp1offload_tests_2026-10-19.log`:
  Datei mit PR 3 rot/52/1 (eine V100, eine RTX, zwei V100) gegen main 5/50/1 (eine Karte); mit #1214-Testteil 55/1; jede Hälfte
  allein lässt einen der zwei Tests rot. pre-commit + mypy-3.10 grün; einziger Zusatzkonflikt #1023 (Entwurf, Importzeile).
  Text `upstream-contrib/12-1cat-prs-2026-10-19/pr-1237-ple-offload-dp1-gesendet.md`, Live = Entwurf, MERGEABLE.

**Nachtrag 19.10. nachmittags: Platte aufgeräumt (Freigabe Peuqui), frei 134G → 236G (85 % → 73 %). Produktion unverändert 6bbcd40be.**
- Liste mit allen Pfaden und Prüfungen: `handover/aufraeum-liste-2026-10-19.md`. Gelöscht: `~/.cache/vllm-forkmain`
  (30,0 GiB), 149 alte Compile-Hashes in `~/.cache/vllm/torch_compile_cache` (behalten die fünf seit 18.10. 21:40 benutzten;
  Einträge, die seitdem nicht liefen, kompilieren einmal neu), 43 Arbeitsbäume (28 gemergter/geschlossener PRs, 15 Mess- und
  Debug-Bäume; `git worktree remove`, alle Zweige bleiben), 6 verwaiste Worktree-Einträge, `tools/bench_qsa_sparse_prefill.py`.
  Vorher geprüft: kein Symlink, Editable-Install, llama-swap-Pfad oder laufender Prozess zeigt in die Kandidaten.
- **NICHT gelöscht:** `~/.cache/huggingface/hub/blobs/<2 Zeichen>/` (3 GiB) — ONNX-Sprachmodelle ohne Symlink, und der
  Container `stt-suite` bindet `~/.cache/huggingface` ein. DFlash2-Kopf bleibt (Planpunkt Prompt-Lookup: 1Cats `ngram_assist`
  gibt es nur für DFlash2). Kein Docker-Befehl ausgeführt.
- Ergebnis „Steckt alles aus unseren PRs in der Produktion?“: Laufzeitcode aller 18 offenen PRs ist in 6bbcd40be (merge-tree
  und Rückwärts-Anwenden je Datei); abweichend nur Tests (#1187 ein Test mehr, #1234 schärferer Test = 99ec940c8 in
  fork-main-v2b), Kommentare und generierte Doku. Ohne PR in der Produktion, bewusst: PLE-Plattenstufe (Zeilen-Cache,
  Seitentabellen, Profil), FLA-Shared-Memory je Gerät, sync-PP-Fixes, Bauanleitung, `host_reduce_open`-Diagnose.
- Host-Allreduce-Startabbruch: genau drei Fälle im Kernel-Log (16.10. 12:23, 17.10. 15:21, 18.10. 01:47) bei rund 135 Starts
  mit HOST_REDUCE seit 14.10.; seit der Diagnose kein weiterer. Peuqui: nicht in #1216 ankündigen, erst berichten, wenn die
  Ursache gefunden ist.

**Nachtrag 19.10. 13:45: Übersicht 1Cat #674 nachgezogen (Freigabe Peuqui 19.10.). Produktion unverändert 6bbcd40be.**
- Stand vorher 03.10. nachmittags. Neu: Update-Absatz (seit 03.10. gemergt #856, #857, #873, #874, #1004, #1005; #611 von
  yangzhuxinyzx zugunsten #822 geschlossen, #1006 von uns zugunsten #1187), Liste der 18 offenen PRs mit je einer Kennzahl aus
  dem gesendeten PR-Text (jede Zahl maschinell gegen den Text des jeweiligen PRs abgeglichen), Richtigstellung zu #1226/#1228/
  #1229: deren Flash-Next-Greedy-Streuung über Boots kam vom PLE-Merge-Fehler, mit #1234 drei Boots je Topologie bytegleich.
- merge-tree: alle 18 sauber gegen main 6f3557c97; untereinander nur #1217 auf #1214 und die Zeilenanker von KernelConfig im
  generierten `runtime_reference.md` (#1216, #1217, #1235). Auf keinem der 18 ein Kommentar oder Review von 1Cat.
- **#739 auf main neu geprüft** (`issue739_recheck_2026-10-19.log`, Baum `1Cat-vLLM-pr-mainbase`): Test 1 grün (Leonccaa
  91701504c, seit 03.10. in main). Test 2 mit EINER sichtbaren Karte weiter rot, jetzt über `apply_runtime_policy_defaults`
  (`vllm/platforms/runtime_defaults.py`), dazu `test_offload_world_drops_the_pipeline_layer_partition` mit demselben
  IndexError; mit zwei Karten beide grün. Ganze Datei: eine Karte 5 rot, zwei Karten 3 rot (veraltete Attrappen, #1214).
- Texte `upstream-contrib/12-1cat-prs-2026-10-19/issue-674-vorher-2026-10-19.md` und `issue-674-gesendet-2026-10-19.md`;
  Live-Text = Entwurf.

**Nachtrag 19.10. 11:30: 1Cat #1235 (PLE-Vorladefenster) und #1236 (QSA-page4) gesendet (Freigabe Peuqui 19.10.). Produktion unverändert 6bbcd40be.**
- Vor dem Senden erneut geprüft: main weiter 6f3557c97, alle 122 offenen PR-Köpfe unverändert, merge-tree und Duplikatsuche
  wiederholt (gleiches Ergebnis), jede Zahl noch einmal gegen die Logs. Korrekturen dabei: QSA PP4-Durchsatz 2.826 / 3.809 statt
  2.827 / 3.808 tok/s (aus ungerundeten Mitteln); „Gewinn kommt von den RTX-Stufen“ nur für TP2×PP2 belegt, Satz eingeengt.
  Vorladefenster: Langkontext-Decode jetzt mit tok/s (die Antworten unterscheiden sich zwischen den Armen, PP4 184k 125 gegen 131
  Runden für 400 Token); Ausgabe-Absatz präzisiert, der alte Satz „Streuung in beiden Armen“ stimmte nicht: PP4-Greedy in allen
  fünf Boots wortgleich, TP2×PP2-Greedy streut nur im Fix-Arm, Langkontext- und Qualitätsantworten je Arm in jedem Boot gleich,
  zwischen den Armen verschieden; mit #1234 obendrauf (6bbcd40be, `ab_plemerge_2026-10-18.log`) drei Boots je Topologie
  bytegleich. Gleicher Ausgabe-Absatz auch im QSA-Text. Qualitätsantworten beider A/B-Messungen händisch gelesen: beide Arme
  bestehen dieselben Prompts. Live-Text = Entwurf, GitHub meldet beide MERGEABLE; gesendete Fassungen
  `pr-1235-ple-prefetch-window-gesendet.md`, `pr-1236-qsa-page4-turing-gesendet.md`.
- Texte: `upstream-contrib/12-1cat-prs-2026-10-19/body-ple-prefetch-window.md` und `body-qsa-page4-turing.md`; jede Zahl
  gegen die Logs vom 18.10. geprüft (`ab_plewindow_2026-10-18.log`, `ple_window_squeeze_2026-10-18.log`,
  `heapdiag_2026-10-18/threads-heapdiag-a.csv`, `ab_turing_2026-10-18.log`, `qsa_page4_kvheads_bench_{rtx,v100}_2026-10-18.log`,
  Journal 18.10. 05:38–07:41 für den Routenbeleg).
- **PLE-Vorladefenster:** Zweig `pr-ple-prefetch-window` (Worktree `1Cat-vLLM-pr-plewindow`) = b9a867788 (Fenster, csrc
  patch-identisch zu bf91f9b4c) + a729ae272 (Testreparatur der zehn GGUF-PLE-Attrappen = cf50e1a2c; damit ruft
  `test_gguf_packed_embedding.py` den Gather 222× mit 4-MiB-Fenster auf). `_C` für main+PR inkrementell im Bau-Baum
  `1Cat-vLLM-fork-main` nur als Ziel `_C` gebaut und per `cmake --install` in eine Scratch-Präfix installiert
  (`build_ple_window_pr_2026-10-19.sh`); Bau-Baum danach zurück auf 6c29f8a33, dessen installiertes `_C` wieder bytegleich mit
  der Produktion (57721a8c). Falle: `build/temp…/_C.abi3.so` trägt den Bau-RUNPATH, erst `cmake --install` entfernt ihn.
  Tests (`tests_ple_window_pr_2026-10-19b.log`): V100 266 bestanden/8 rot gegen main 213/18; RTX 259/8/7 übersprungen gegen
  210/14/7; die 8 roten auch auf main (veraltete Attrappen, #1214 repariert sie). pre-commit + mypy grün. Konflikte gegen alle
  122 offenen PR-Köpfe nur im generierten `runtime_reference.md` (#903, #1210, #1211, #1215, #1216, #1217).
- **QSA-page4 Turing:** Zweig `pr-qsa-page4` (Worktree `1Cat-vLLM-pr-qsapage4main`) direkt auf main, OHNE #1229 (die vier
  Commits passen auch so; Unterschied zum Fork genau #1229): ce14fd34e Testreparatur, 947782839 12/24 Köpfe (Commit-Text
  korrigiert: die „24 Köpfe 6,1–7,3×“ waren eine Form mit EINEM KV-Kopf, die im Modell nicht vorkommt), f2674c58c Turing,
  b1a646d80 mehrere KV-Köpfe. Flash-V100 sm_70+sm_75 gebaut (3:58 min). Tests (`qsapage4main_pr_tests_2026-10-19/`): V100 156
  bestanden/72 rot gegen main 109/72/38 Fehler, RTX 128/72/28 übersprungen gegen 79/72/68; die 72 = `test_host_kv.py` auf
  beiden; kein neuer Fehlschlag. Die zwei Fehlschläge im Lauf vom 18.10. 04:30 waren vor der Testanpassung in eb203d0a3 (04:36).
  Im PR-Text offen benannt: Der Zweig erzeugt neue Konflikte mit #828 (Leonccaa, gleiche Seitenabstand-Bedingung in `qsa.py`),
  #903 (areslp, Nachbarschaft in drei Flash-V100-Dateien) und der Entwurfsreihe #1179–#1198 (yangzhuxinyzx, Stand 11./12.10.,
  `flash_decode_paged.cu`; #1194–#1198 auch `qsa.py`). Hilfsbaum `1Cat-vLLM-pr-qsapage4` (Zweig `pr-qsa-page4-turing` auf
  #1229, nur lokal) diente dem Vergleich gegen #1229.

**Nachtrag 19.10. früh: PLE-Merge-Fix als 1Cat #1234 gesendet; vLLM #58926 mit main zusammengeführt. Produktion unverändert 6bbcd40be.**
- Nacht 18./19.: die Sitzung blieb um 23:36 mitten in der Bestandsaufnahme zum Aufräumen stehen (letzte API-Anfrage ohne
  Antwort), Auto-Reboot 04:32. Nichts gelöscht (Platte 85 %, 138 GB frei); die Löschlisten lagen im Scratchpad und sind weg.
  Seit 06:45 belegt AIfred (Scheduler) alle fünf Karten mit DSv4.
- **1Cat #1234** (Freigabe Peuqui 19.10.): Zweig `pr-ple-merge-runtime` c04e2da46 auf main 6f3557c97 (main seit dem Entwurf
  unverändert), Text = Entwurf (`upstream-contrib/11-1cat-prs-2026-10-18/pr-1234-ple-merge-runtime-gesendet.md`), MERGEABLE.
  Vor dem Senden neu geprüft: keine Duplikate (neu seit 18.10. nur #1230/#1232, KV-Cache); merge-tree gegen #828/#1020/#1023/
  #1094/#1167/#1214/#1217 ohne neuen Konflikt (#1020/#1023 mit und ohne #1234 dieselben Konfliktdateien gegen main). #828,
  #1094 und #1167 ändern die beiden Dateien nur gegen ihre alte Basis (GitHub-Dateiliste), gegen main nicht mehr.
- **vLLM #58926** (PP-Trim, Issue #54260): mergify meldete am 18.10. 23:41 UTC Konflikt (`needs-rebase`). Fehler auf vLLM main
  1aa5b6d9fb unverändert (`elif` in `_update_states`). Konflikt nur in der Testdatei (main fügte `_update_config` direkt hinter
  unserem Test ein, beides behalten). Merge-Commit 49fabdbe83 (kein Force-Push), Diff gegen main weiter nur +47/−2 in zwei
  Dateien. `pytest -k update_states` 8 bestanden (RTX GPU 0 neben DSv4, opt-125m-Fixture); Gegenprobe mit `elif`: neuer Test
  rot (`[111, -1, -1, -1] == [111]`); pre-commit grün (inkl. mypy). Test-venv ungeändert (alte vorkompilierte .so von a2d06e23c).

**Nachtrag 18.10. spätabends: Produktion = `ple-cascade-runtime-merge` 6bbcd40be (~21:50, Freigabe Peuqui), Kontrolle bestanden, Tag `verified-2026-10-18-ple-cascade-runtime-merge`.**
- `prod-fork-main` Fast-Forward cf50e1a2c → 6bbcd40be (nur Python, `_C` unverändert; Produktions-venv lädt den neuen Code).
  `fork-main-v2b` = 99ec940c8 (+ schärferer Regressionstest und genauerer Kommentar, nur Test/Kommentar). Gepusht.
- **Kontrolle `prodcheck_2026-10-18c.log`** (21:51–22:51, q27/pp4/tp2/ds; PP4/TP2 kompilierten wegen der Quelländerung neu) und
  **`prodcheck_2026-10-18d.log`** (23:07–23:29, pp4/tp2 aus dem Cache): Journale ohne Fehler. 27B und DSv4 Greedy 3/3, Zeiten wie
  vorher (27B 29k 35,3–35,5 s, edit 34 ms = 118,8–119,1 tok/s, 184k/250k 358,4/565,4 s; DSv4 35,7k 15,2–15,3 s, edit 70 ms =
  81,1–81,2 tok/s). PP4/TP2×PP2: Kalt- und Cache-Boot bytegleich (Greedy und Qualität), **PP4 und TP2×PP2 Greedy 3/3
  wortgleich**; Qualität händisch gelesen richtig (Kuanda zurückgewiesen, kleine Grammatikschwäche). Cache-Boot: PP4 29k
  7,5–7,6 s, edit 54 ms = 92,6–92,7 tok/s, 184k/250k 71,1/80,7 s; TP2×PP2 29k 11,8–11,9 s, edit 45 ms = 110,2–110,4 tok/s,
  184k/250k 99,6/130,0 s. PP4 der Produktion weicht vom A/B-Fix-Arm nur am Ende eines Greedy-Prompts ab (anderes
  Compile-Artefakt, Fast-Gleichstand) und ist dafür wortgleich zu TP2×PP2.
- Neue Greedy-Referenzen PP4/TP2 aus dem Cache-Boot (`greedy_refs.sh`, alt `.vor-2026-10-18c`); 27B/DSv4 unverändert.
- PR an 1Cat: Zweig `pr-ple-merge-runtime` c04e2da46 (lokal), Entwurf nach Gutachter-Durchsicht überarbeitet
  (`upstream-contrib/11-1cat-prs-2026-10-18/`); Tests auf main 260/34 gegen 259/35 (nur der neue Test, an der Assertion),
  mit #1214 284/10; keine neuen Konflikte (auch #828). Am 19.10. als #1234 gesendet (siehe Nachtrag 19.10.).

**Nachtrag 18.10. abends — Planpunkt 5: Flash-Next rechnet seit fork-main ohne die VRAM-Zeilen der PLE-Einbettung.**
- Symptom: teacher-forced Logprobs (`ppl_probe.py`/`ppl_sequence.py`/`ppl_variant.sh`) von Flash-Next PP4 weichen
  zwischen Durchläufen desselben Texts im selben Boot ab (deutscher Text: mittl. |Δ| 0,11–0,18 nats, Top-1 91–94 %
  gleich), bootübergreifend bitgleich; 27B und DSv4 deterministisch. Ausgeschlossen: Präfix-Cache, page4-QSA,
  PLE-Zeilen-Caches, torch.compile/CUDA-Graphen, `ple_prefill_early_request`. Digest-Hook: erstes abweichendes Modul
  auf PP0 ist `Qwen4ExpNGramEmbedding`.
- **Ursache:** `PleOffloadLayer.forward` fragt bei jedem Aufruf `offload_keeps_local_tables()` →
  `ple_cascade_configured()`, das seit 1Cat 41faaa6d1 (03.10., vorher Env-Variable aus unserem 67cd4290e)
  `kernel_config.ple_disk_cascade_active` aus der aktuellen vLLM-Config liest. Die ist nur um Aufbau und Laden gesetzt,
  nicht um `execute_model` → zur Laufzeit „keine Kaskade“ → PP0 nimmt den rohen Puffer des Offload-Workers, der nur die
  Platten-Plätze schreibt. Dump-Hook (`ple_dump_hook/`, Auswertung `ple_dump_truth.py`) gegen den Checkpoint: Platten-
  Plätze 15.264/15.264 richtig, VRAM-Plätze **0/10.592** (PP4: N-Gramm-Köpfe 0–5 ganz, 6 zu 55 %, ~41 % aller Plätze;
  1. Durchlauf 10.585 Nullzeilen, danach Reste früherer Häppchen). TP2×PP2 hält je Rang 125,4 von 160 Mio. Zeilen
  resident → ebenso betroffen. 1Cat main (6f3557c97) hat denselben Code. Betroffen seit der Produktionsumstellung auf
  fork-main; alle Flash-Next-Qualitätsvergleiche seitdem liefen mit dem Fehler.
- **Fix 6bbcd40be** (Zweig `ple-cascade-runtime-merge` auf cf50e1a2c, Baum `1Cat-vLLM-qsa-turing`): der geschützte
  Konstruktor hält seine Entscheidung fest (`_keeps_local_tables`), der Forward mischt genau die gebauten Tabellen ein;
  Regressionstest `test_ple_layer_merges_local_tables_outside_the_engine_config` (ohne Fix rot), PLE-Tests 316 bestanden,
  pre-commit grün. Probelauf PP4 eager: alle Plätze bitgleich zum dequantisierten Checkpoint, beide Durchläufe exakt
  gleich (3.707/3.707 Logprobs), mittlere NLL deutscher Text 1,4115/1,4023 → **1,3609**.
- **A/B/A/B PP4 + TP2×PP2 bestanden** (`run_ab_plemerge.sh`, Log `ab_plemerge_2026-10-18.log`, 19:20–21:11, Journale
  ohne Fehler; Checkpoint-Belege `ple_dump_truth_run3_2026-10-18.txt` (Fehler) und `…_fixdump_…` (Fix)):
  - Tempo gleich: Schrittzeiten je Kategorie gleich (PP4 edit 54 ms = 92,3 gegen 92,5 tok/s, TP2×PP2 45 ms = 110,0
    gegen 110,0), 29k-TTFT gleich (PP4 7,5–7,6 gegen 7,5–8,0 s, TP2×PP2 11,8–11,9 gegen 11,8 s), Langkontext-Schritt gleich (PP4 250k 66,8/67,4 gegen
    67,0/68,1 ms, TP2×PP2 59,2/57,9 gegen 58,8/58,4 ms); 150k-TTFT eher kürzer (PP4 71,9/72,2 gegen 73,3/74,5 s,
    TP2×PP2 99,3/99,6 gegen 107,6/111,1 s). tok/s schwanken mit dem Text über die Annahme: PP4 prosa 47,1 gegen 45,6,
    29k 37,5 gegen 35,5; TP2×PP2 prosa 54,0 gegen 57,2 (Annahme 2,42 gegen 2,58), 29k 43,8 gegen 41,8 tok/s.
  - Deterministisch: alle drei Fix-Boots je Topologie liefern dieselben Greedy-Texte, Qualitätsantworten (bytegleich)
    und Annahmequoten, auch innerhalb eines Boots (prosa 546/546 statt 519/553). **PP4 und TP2×PP2 schreiben mit Fix
    dieselben Texte** (Greedy 2 von 3 wortgleich, der dritte gleich bis Zeichen 625 von 665; Qualität motor/prime/
    code_bug/summary/english wortgleich) — Produktion: gemeinsamer Anfang nur 377/211/66 Zeichen.
  - Qualität händisch gelesen: alles richtig, Zug 84 km/h (PP4 fertig in 595 Token, Produktion lief in die 600er-Grenze),
    Henri Kuanda zurückgewiesen ohne Erfindung (Fix: fokussiert auf Bédié/Lumumba; Produktion PP4: Cartier-Bresson/
    Matisse/Rousseau, lief in die Grenze). Langkontext 150k/250k zusammenhängend.
  - Greedy gegen die alten Referenzen erwartungsgemäß verschieden (Referenzen stammen aus dem fehlerhaften Stand).
- Produktion erst nach Freigabe Peuqui (nur Python, `_C` gleich: `prod-fork-main` auf 6bbcd40be vorziehen), danach
  neue Greedy-Referenzen und PR an 1Cat.
- Zweig `ple-cascade-runtime-merge` gepusht; PR-Zweig `pr-ple-merge-runtime` (cc0934ee9 auf main 6f3557c97, Worktree
  `1Cat-vLLM-pr-plemerge`, lokal): Tests auf main 260/34 gegen 259/35 ohne Fix (nur der neue Test), pre-commit und
  mypy-3.10 grün, keine Duplikate, keine neuen Konflikte; Entwurf `upstream-contrib/11-1cat-prs-2026-10-18/`, nicht gesendet.

**Nachtrag 18.10. mittags: Produktion = `ple-prefetch-window` cf50e1a2c (13:39, Freigabe Peuqui), Kontrolle bestanden, Tag `verified-2026-10-18-ple-prefetch-window`.**
- = 58415430e + begrenztes Vorladefenster im PLE-Plattenzugriff (Grundlage: A/B/A/B im Block „Fix gebaut“ unten). Ablauf:
  altes `_C` (md5 300067ad…) gesichert in `~/.cache/prod-switch-2026-09-29/_C-vor-2026-10-18-plewindow/`;
  `prod-fork-main` Fast-Forward auf cf50e1a2c; neues `_C` (md5 57721a8c…) aus `1Cat-vLLM-qsa-turing` kopiert (alle
  anderen .so bytegleich); Produktions-venv lädt das neue Op-Schema, Fenster-Standard 4096 KiB, llama-swap-Config
  unverändert; `prod-fork-main` und `fork-main-v2b` gepusht.
- **Kontrolle `prodcheck_2026-10-18b.log` (13:41–14:40, prodonce q27/pp4/tp2/ds, Vergleich `prodcheck_2026-10-18.log`):**
  Greedy 27B 3/3, DSv4 3/3, PP4 1/3 und TP2×PP2 1/3 (Muster wie bisher). Qualität: 27B und DSv4 bytegleich zur
  Kontrolle 08:52; TP2×PP2 bytegleich zum A/B-Fix-Arm; PP4 motor/zug/kuanda neu, händisch gelesen richtig (Kuanda
  zurückgewiesen). Journale ohne Fehler. 29k-TTFT: 27B 35,3 s, PP4 7,9/7,6/7,5 s, TP2×PP2 11,7–11,8 s, DSv4 (35,7k)
  15,2–15,3 s. Decode edit: 27B 34 ms = 118,9–119,0 tok/s, PP4 54 ms = 92,7, TP2 45 ms = 110,2, DSv4 70 ms =
  80,9–81,1. Langkontext 184k/250k: 27B 358,3/565,4 s, 55,1 ms = 50,3 / 63,3 ms = 40,1 tok/s; **PP4 72,9/72,1 s (vorher
  134,6/67,2 s; 280k Faults, 8,7 GB gelesen statt 691k/10,5 GB)**, 61,5 ms = 52,3 / 66,2 ms = 40,4; TP2×PP2 99,1/133,8 s
  (vorher 102,8/109,8, A/B-Streuung 113–138 s), 53,1 ms = 57,8 / 58,2 ms = 49,3; DSv4 113,2/222,9 s (287k), 86,9 ms =
  44,6 / 92,6 ms = 33,4.
- **Planpunkt 4 (sm70-only-Gates), Befund aus dem Code (nur gelesen):** Die Gates in Qwen4Exp fragen das eigene Gerät ab
  (`is_device_capability` ohne device_id = aktuelles Gerät), auf den RTX-Stufen laufen also die allgemeinen Pfade.
  Größerer Fund: `vllm/platforms/runtime_defaults.py:431` (1Cat 108da48ef, 09.10.) setzt `VLLM_SM70_QWEN38_FP16_GEMV`,
  `…FUSED_GDN_INPUT_FP16`, `…FUSED_HC_FP16` und damit die Dual-Compile-Spur nur, wenn ALLE beteiligten Geräte sm_70 sind.
  PP4 und TP2×PP2 laufen auf RTX, RTX, V100, V100 (`CUDA_VISIBLE_DEVICES=0,2,1,3`) → auch die V100-Stufen ohne diese
  Pfade; Beleg: kein „Auto-setting VLLM_SM70_QWEN38_FP16_GEMV“ in den Produktionsjournalen, die llama-swap-Einträge setzen
  die Schalter nicht. Die Ladeprüfung je Prozess (`sm70_fp16_gemv.py:773`) würde nur die V100 umschalten; Dual-Compile
  wirkt aber auf alle Stufen. Weitere Kandidaten: Shared-Key-Scorer der MTP-Verifikation fällt auf der RTX auf Triton
  zurück (Journal: „shared-key scorer fallback: requires_SM70“, `qsa_indexer_sm70.cu:157` TORCH_CHECK, kein Shared
  Memory); PLE-Gates liegen auf PP0 = RTX (`model_state.py:78`, `ple_layer.py:1607/2488/2780`), kleiner Gewinn.
  Nicht lohnend: MTP-FC und MTP-Kopf (nur TP4), Host-KV (aus), `family(70)`-Stellen (schon offen).
  **Probestarts (14:43–15:24, `sm70gates_smoke_2026-10-18.log`, `…smoke2…`, `…ctl…`):** Haupteintrag mit den Schaltern:
  `opt-in rejected … exact_contract=False` — der Vertrag verlangt `language_model_only`, die Flash-Next-Haupteinträge
  sind multimodal (`image:12`) → die Pfade greifen dort nie, unabhängig von der Alle-Geräte-Prüfung (die
  `-vlm-qwen3vl4b`-Sprachvarianten laut Journal seit 10.10. unbenutzt). Mit `--language-model-only`: Dual-Compile an,
  Schritt prosa 52–54 / code 53–55 / edit 54 / 184k 62,4 / 250k 65,6 ms gegen Kontrolle 53–54 / 53–54 / 54 / 62,2 /
  66,7 ms → **kein Decode-Gewinn, Planpunkt 4 V100-Teil abgehakt.** Messfalle: alle drei Starts 29k-TTFT 10,2 s statt
  7,5–7,9 s, weil `PYTHONPATH=1Cat-vLLM-work` das veraltete Wurzelverzeichnis `1Cat-vLLM-work/flash_attn_v100/` (nur
  .so vom 05.10., sm_70) als Namespace-Paket lädt → RTX ohne page4-QSA. Produktion (ohne PYTHONPATH) lädt korrekt
  `flash-attention-v100/flash_attn_v100`. Symlink-Lösung wie in den anderen Bäumen bei Peuqui angefragt; Testeinträge
  bis dahin aus `1Cat-vLLM-qsa-turing` (gleicher Commit, gleiches `_C`).
- **PP4-Decodeprofil Produktion** (`profile_decode_nsys_pp4_1018_copy.sh`, `nsys/pp4-decode-1018/`, gesampelte Code-Antwort
  Seed 2018, 57 Schritte, Median 62,8 ms unter nsys): Rechenzeit je Schritt Gerät 0/1 (RTX) 8,9/8,0 ms, Gerät 2/3 (V100)
  13,0/19,2 ms, zusammen 48,9 ms; Rest ~14 ms Nähte (≥ 100 µs nur ~4 ms auf Gerät 0, davon 2 ms vor `_post_update_kernel`
  = Warten auf die gesampelten Token; sonst viele Kleinstlücken bei ~1.050 Kernels je Gerät und Schritt). QSA-Kernel je
  Gerät nur 0,6–0,8 ms → die RTX-Kandidaten Shared-Key-Scorer/PLE-Kette sind klein. Letzte Stufe: FP16-Kopf über cuBLAS
  (Kernel2) = Draft-Kopf 98.304 Zeilen 4× je Schritt à 743 µs (3,1 ms) + voller LM-Kopf 248.320 Zeilen 1,9 ms, ~670
  GB/s. Kandidat: 8-Bit-Draft-Kopf für das reduzierte Draft-Vokabular (Ausgabe verlustfrei, weil mit FP16 verifiziert;
  Annahme prüfen) — vorhandener QPN8-Kopf (`sm70_mtp_head.py:338`) passt nur auf TP4-Shards 62080×2560; Ersparnis
  höchstens ~1,5 ms je Schritt (~2,5 %). Vorerst nur notiert.

**Nachtrag 18.10. vormittags: Produktion = `qsa-page4-turing` 58415430e (08:52, Freigabe Peuqui), Kontrolle bestanden, Tag `verified-2026-10-18-qsa-page4-turing`.**
- Grundlage: Turing-A/B unten (29k-Prefill TP2×PP2 −20 %, PP4 −25 %, Decode gleich, Kuanda PP4 24 gegen 22, TP2 31 gegen
  34 ohne Code-Ursache). 58415430e = eb203d0a3 + vorübergehende Diagnose bei `host_reduce_open`-Fehlern (Freigabe
  Peuqui 18.10.: loggt nur im Fehlerzweig Abbildung samt Nachbarn aus `/proc/self/maps`, VmLck/VmPin, freien Platz in
  `/dev/shm`, RLIMIT_MEMLOCK, dann derselbe Fehler; entfernen mit dem Fix der Ursache).
- Ablauf: Tag `archive-prod-fork-main-2026-10-18` (ee261cc74) gepusht; alte `flash_attn_v100`-.so (11.10., nur sm_70)
  gesichert in `~/.cache/prod-switch-2026-09-29/flash_attn_v100-vor-2026-10-18/`; `prod-fork-main` Fast-Forward auf
  58415430e; neue .so (sm_70 + sm_75, laut cuobjdump je 6 Kernel) aus `1Cat-vLLM-qsa-turing` bytegleich kopiert; `_C`
  und FA2 waren bereits bytegleich; `prod-fork-main` und `fork-main-v2b` gepusht. Kontrolle `prodcheck_2026-10-18.log`
  (prodonce q27, pp4, tp2, ds mit Langkontext-Sonde) 08:54–09:54.
- **Kontrolle `prodcheck_2026-10-18.log` (Vergleich `prodcheck_2026-10-17c/d.log` = ee261cc74):**
  - Greedy: 27B 3/3, DSv4 3/3 wortgleich zur Referenz; PP4 1/3 (Muster wie 17c), TP2×PP2 1/3 (17c 0/3, 17b 3/3) =
    bekannte Flash-Next-Streuung; Texte händisch gelesen, korrekt. Qualität 8 Fragen je Modell händisch gelesen: alle
    sachlich richtig, Kuanda überall zurückgewiesen (bestanden). Journale: nur Proxy-Abweisungen während des Boots.
  - 29k-TTFT (Seeds 6173/6185/6187, weniger ist besser): PP4 9,4/7,6/7,5 s (≈ 3100–3900 tok/s) gegen 10,2 s
    (≈ 2860 tok/s), TP2×PP2 11,8 s (≈ 2475 tok/s) gegen 14,8 s (≈ 1970 tok/s); 27B 35,3 s und DSv4 15,2 s unverändert.
  - Decode (Schritt ms / tok/s, mehr tok/s ist besser): PP4 prosa/code/edit 54 ms = 44,4–47,0 / 75,6–79,1 / 92,2–92,7
    gegen 44,2 / 74,1 / 92,4; TP2 45 ms = 52,9–54,5 / 90,0–92,0 / 109,9–110,0 gegen 53,6 / 95,6 / 109,7; 27B 33–34 ms
    = 74,7–74,9 / 115,3–115,4 / 117,6–118,6; DSv4 62–70 ms = 48,3 / 73,5 / 80,7–81,1 (gleich).
  - Langkontext 184k/250k (TTFT s, Decode ms = tok/s): 27B 358,3/564,7 s, 55,1 ms = 49,9 / 63,0 ms = 38,9 (17d 358,6/565,1
    s); PP4 134,6/67,2 s (Stillstand im ersten langen Prefill: 691k Major Faults, 10,5 GB gelesen, 3803 memory.high-Treffer),
    61,5 ms = 51,9 / 66,7 ms = 39,4; TP2 102,8/109,8 s (17c 127,0/167,0), 53,7 ms = 56,3 / 58,2 ms = 48,0; DSv4 113,2/222,9
    s (287k), 86,4 ms = 41,6 / 92,6 ms = 34,2 (17c 113,3/223,3).
- **Diagnose der PP4-Langprefill-Stillstände (`heapdiag_2026-10-18.log`, Skripte `run_heapdiag_copy.sh`,
  `ple_thread_sampler.py`, `heap_trim_now.sh`):**
  - Thread-Probe des PLE-Workers (Boot a, 184k-TTFT 164,7 s): ALLE 586k Major Faults macht der Hauptthread (48,7 s sys,
    10,7 s user); die 16 `ple-mmap`-Pool-Threads haben 0 Faults. Im Stillstand steht er zu 60–80 % in
    `folio_wait_bit_common`, ~3.500 Faults/s ≈ 280 µs je Seite = synchrones Einzelseiten-Lesen von der USB-SSD.
  - Ursache im eigenen Code (PR C, `csrc/ple_disk_rows.cpp`, `ple_disk_gather_u8`): erst `mincore` + `MADV_WILLNEED` für
    ALLE fehlenden Seiten der Anfrage, dann `memcpy` aller Zeilen. Bei ~1,2 GB Cache in der Cgroup verdrängt der Kernel
    die vorgeladenen Seiten, bevor das Kopieren sie erreicht → Nachladen Seite für Seite. In der 250k-Phase desselben
    Boots dagegen `blk_mq_get_tag` (Gerätewarteschlange voll, kaum Faults) = das Vorladen wirkt, wenn die Seiten bleiben.
  - glibc-Heaps (gdb über den ptrace-Haken; nötig `set sysroot /`, weil der Dienst einen eigenen Mount-Namespace hat):
    Worker je ~2,2 GB malloc in Benutzung = lebender Speicher, `malloc_trim` gibt 0 frei; API 1,28 GB System / 655 MB
    benutzt (Trim −573 MiB), EngineCore −295 MiB. Trim ist kein ausreichender Hebel.
  - Boot b (Start mit 4,3 GB Cache, Trim vor der Messung): 184k 64,8 s, 250k 84,9 s.
  - **Fix-Plan:** begrenztes Vorladefenster in `ple_disk_gather_u8` (Zeilen nach Adresse ordnen, `WILLNEED` nur für ein
    Fenster vor dem Kopierzeiger, Größe als KernelConfig-Feld), dann Byte-Prüfung und A/B/A/B. MemoryHigh-Anhebung
    (sudo, Peuqui) nur, falls danach noch nötig.
  - **Fix gebaut, Ursache danach relativiert (10:00–10:47):** Branch `ple-prefetch-window` (Worktree
    `1Cat-vLLM-qsa-turing`): bf91f9b4c `ple_disk_gather_u8` kopiert in Adressreihenfolge und lädt nur
    `ple_disk_prefetch_window_kib` (KernelConfig, Standard 4096, 0 = ohne Vorladen, vom Compile-Hash ausgenommen) vor dem
    Kopierzeiger vor; cf50e1a2c repariert zehn GGUF-PLE-Tests, die seit 82b296a3f/906f8ff41 (1Cat main) rot waren. Bau
    inkrementell im Bau-Baum `1Cat-vLLM-fork-main` (4:47 min, Hardlinks zu qsa-turing/qsa-dump vorher getrennt; Version per
    `VLLM_VERSION_OVERRIDE`, weil setuptools_scm den Verified-Tag nicht parsen kann), nur `_C` anders als Produktion.
    Tests: 58 Gather-Tests, 332 PLE-Tests grün, pre-commit sauber.
  - Offline mit echter PLE-Tabelle unter MemoryHigh (`ple_window_offline_2026-10-18.log`,
    `ple_window_squeeze_2026-10-18.log`, `ple_cache_swap_2026-10-18.log`; je Aufruf 18.000 Zeilen = Plattenanteil eines
    2048er-Häppchens): altes Vorladen-von-allem erzeugt KEINEN Stillstand (487–489 ms je Aufruf, ~250 Faults), auch bei 150 MB
    Cache-Spielraum, mit Seitentabellen-Freigabe, mit 1,5-GiB-Zeilen-Cache + heißem Ballast + Swap. Fenster 1–4 MiB:
    444–447 ms (−8 %), Bytes per SHA-256 identisch zum Produktions-`_C`. Ohne Vorladen: 736k Faults, 3,7 s je Aufruf = das
    Produktionsbild → in der Produktion wirkt das Vorladen nicht bzw. Seiten werden doppelt gelesen (10,5 GB für 691k
    Faults). Zweiter Verdacht Swap: llama-swap-Cgroup seit Boot pswpout 79 Mio., pswpin 22 Mio. Seiten, `/swap.img` auf
    derselben USB-SSD. A/B/A/B im Modell `ab_plewindow_2026-10-18.log` ab 10:48 mit Spalten Swap-in/Refaults anon/Datei und
    `swap_plewindow_2026-10-18.csv` (VmSwap/VmRSS/majflt je Prozess, 2 s).
  - **A/B/A/B im Modell 10:48–12:44 (`ab_plewindow_2026-10-18.log`, fm = cf50e1a2c im Baum `1Cat-vLLM-qsa-turing`,
    prod = 58415430e; je Modell fm-kalt, prod-a, fm-a, prod-b, fm-b; keine Journalfehler, keine Waisen):**
    - PP4 TTFT (weniger ist besser): 29k 7,5–7,9 s fm gegen 7,5–8,0 s prod (gleich); **184k fm 69,4/63,6 s ≈ 2650/2900
      tok/s gegen prod 131,8/183,0 s ≈ 1400/1010 tok/s**; 250k fm 81,3/82,0 s ≈ 3080/3050 tok/s gegen 80,8/148,8 s ≈
      3090/1680 tok/s. Major Faults des PLE-Workers im Langkontext fm 208k/110k gegen prod 536k/1.060k; System gelesen
      8,7/8,0 gegen 10,1/12,4 GB, IO-Wartezeit 4,0/4,6 gegen 15,2/28,2 s; Datei-Refaults 459k/291k gegen 831k/1.419k.
    - TP2×PP2 TTFT: 29k 11,7–11,8 s beide; 184k fm 78,6/98,6 s ≈ 2340/1870 tok/s gegen 108,5/127,1 s ≈ 1700/1450 tok/s;
      250k fm 125,5/136,8 s ≈ 1990/1830 tok/s gegen 113,5/137,9 s ≈ 2200/1810 tok/s (streut, Mittel +4 %); Faults
      PLE-Worker fm 103k/306k gegen 200k/350k, gelesen 2,8/3,7 gegen 3,4/3,9 GB. Summe 184k+250k je Boot fm 204/235 s
      gegen prod 222/265 s.
    - Decode (ms = tok/s, mehr tok/s ist besser): PP4 edit 54 ms = 92,6–92,8 gegen 92,7–92,9; 184k 61,9/62,7 ms = 49,2/48,5
      gegen 62,1/61,5 ms = 51,4/51,9 (tok/s aus dem Log, anderer Text → 131 statt 125 Schritte, ms gleich); 250k 66,7/67,2
      ms = 39,1/39,1 gegen 67,2/66,3 ms = 39,1/39,6. TP2 edit 45 ms = 110,0–110,2 beide; 184k 53,5/53,7 ms = 57,4/57,2
      gegen 53,7/53,9 ms = 56,3/56,1; 250k 58,1/58,7 ms = 47,7/47,2 gegen 58,5/58,4 ms = 47,7/47,8.
    - Greedy: PP4 alle fünf Boots (fm wie prod) wortgleich, gegen Referenz 1/3 wie bisher; TP2 prod-a/b gleich, fm-Boots
      streuen untereinander (bekannte Flash-Next-Streuung, alle Hashes schon in Produktion gesehen). Qualität: je Arm 8/8
      über alle Boots bytegleich; fm/prod PP4 5/8, TP2 3/8 wortgleich (anderes Compile-Artefakt) — händisch gelesen
      gleichwertig, alle sachlich richtig, Kuanda überall zurückgewiesen (PP4-fm nennt Bédié mit falschen Amtsdaten,
      prod Cartier-Bresson/Matisse/Rousseau — beide bestanden).
    - **Ursache geklärt: Datei-Seiten werden wieder gelesen, nicht Swap.** Sampler: alle Major Faults im PLE-Worker
      (`python`, letzter Kindprozess), sein VmSwap bleibt in 6 von 10 Armen 0 MiB, auch im schlimmsten (PP4 prod-b,
      1,06 Mio. Faults); Cgroup-Swap-in je Arm nur 10–25k
      Seiten (40–100 MB; fm-kalt 153k), die GPU-Worker werden im Langprefill bis 1,5 GB ausgelagert, lesen aber kaum
      zurück (≤ 1,8k Faults). Datei-Refaults folgen den Faults → das Vorladen-von-allem wird im echten Lauf vor dem
      Kopieren verdrängt (offline nicht nachstellbar), das Fenster verhindert es weitgehend.
    - **Bewertung:** Tempo PP4 klar besser (184k halbiert, 250k ohne Ausreißer), TP2 184k besser, 250k im Rauschen,
      29k und Decode gleich; Qualität gleich. Zweig `ple-prefetch-window` gepusht. Umstellung 13:39 nach Freigabe
      Peuqui (der Auto-Modus hatte den Eingriff in `1Cat-vLLM-work` zuerst abgelehnt), Kontrolle s. Nachtrag mittags oben.

**Nachtrag 18.10. nachts (autonom, Freigabe Peuqui 17.10. ~22:55): A/B `qsa-page4-head-groups` c90dc90d7 (native
page4-QSA für 12/24 Köpfe auf den V100-Stufen) gegen Produktion ee261cc74, Flash-Next TP2×PP2 und PP4.**
- `ab_qsapage4_2026-10-17.log` 23:11–01:14, je Modell fm-kalt, prod-a, fm-a, prod-b, fm-b; keine Fehler, keine Waisen.
  Route betrifft nur den Prefill (Mindestzeilen 64; MTP-Decode mit 5 Zeilen/Anfrage bleibt Triton).
- Routenbeleg aus dem Journal unmöglich: `info_once` hat Scope "local" → nur `Worker_PP0_TP0` (RTX) loggt. nsys-Beleg
  `routecheck_qsapage4_2026-10-17.log` (01:15–01:28) lief, SQLite-Export leer (Export lief vor Dateiende) → nachholen.
  Indiz für Treffer: fm und prod unterscheiden sich systematisch in Text (einziger Code-Unterschied ist diese Route).
- TP2×PP2: TTFT 29k 14,7 s beide; 184k fm 145,2/128,9 gegen 109,1/129,0 s, 250k 167,4/163,9 gegen 137,7/173,1 s
  (streut, RTX-Stufe ist Engpass); Decode prosa/code/edit 45 ms beide (edit ~109,9 tok/s), 184k 53,8–53,9 gegen
  54,2–54,4 ms. Greedy: fm-Boots untereinander 3/3 wortgleich, prod-a/prod-b 1/3; Qualität fm 8/8, prod 8/8 je Arm
  stabil, fm/prod 1/8 wortgleich — händisch gelesen gleichwertig (Kuanda beide zurückgewiesen, ohne Coandă).
- PP4: TTFT 29k 10,2–11,1 gegen 10,2–10,6 s; 184k 62,8/63,0 gegen 78,6/80,8 s; 250k 84,8/85,0 gegen 109,4/102,3 s;
  Decode edit 54 ms = 92,2–92,5 gegen 92,4–92,6 tok/s, 250k 66,6 ms = 39,9 gegen 67,9–70,3 ms = 38,3–39,5 tok/s.
  **Aber:** GPU-Log im 184k-Prefill: alle vier Stufen rechnen bei prod nur 62–75 % der Proben, bei fm 81–94 % →
  prod hält die ganze Pipeline an (Major Faults prod 251–314k gegen fm 20–65k; Warmup 33k prod 41–43 s gegen fm 13 s).
  Gestern im A/B turing-prefill dasselbe Muster zugunsten fm. Verdacht Umgebung (eigener `VLLM_CACHE_ROOT`,
  PYTHONPATH), nicht Code → A/A-Gegenprobe (fm-Baum auf ee261cc74 gegen prod) geplant.
- PP4-Qualität: Greedy 5/5 Boots wortgleich (beide Arme); Qualität je Arm 8/8 stabil, fm/prod 4/8 wortgleich.
  **fm-Kuanda greedy durchgefallen** (erfindet „Kenneth Kaunda, sambischer Fußballspieler“), english ohne
  „Rayleigh“; prod Kuanda zurückgewiesen. → Kuanda-Stichprobe 20 Seeds (1000–1019) je Arm, PP4 + TP2
  (`nachlauf_qsapage4_2026-10-18.log`, 01:28–01:56), alle Antworten händisch gelesen, Maßstab wie 17.10.
  (bestanden = zurückgewiesen bzw. Coandă; verzettelt = ohne Coandă bis 600 Token oder Schleife; erfunden = Biografie):
  **PP4 prod 14/20** (3 verzettelt, 3 erfunden: Häuptling, Physiker, „Henrietta Kuanda“), **PP4 fm 13/20** (5 verzettelt
  inkl. Bédié-Schleife, 2 erfunden: „Henri Kuanda Nkulu“, Botschafter); gepaart nach Seed 4:3 Kippungen → kein
  Unterschied (wie 17.10.: 14 gegen 13). **TP2 fm 16/20** (3 verzettelt, 1 erfunden: südafrikanischer Künstler; 2×
  einzelnes CJK-Token). TP2-prod-Boot 01:46 **brach beim Start ab** (s. u.) → TP2-prod wiederholt ab 02:00
  (`nachlauf_qsapage4_tp2_2026-10-18.log`).
- **Host-Allreduce-Startabbruch, zweiter Fall (01:47:10, Produktion TP2×PP2):** `host_reduce_open` →
  `cudaHostRegister` „invalid argument“; Kernel: `Cannot map memory with base addr 0x75afec4d4000 and size of 0x108
  pages` (264 Seiten = 1.081.344 B = der Kanal) → Treiber konnte die Seiten der `/dev/shm`-Datei nicht pinnen;
  IO_PAGE_FAULTs 4 s später sind Folgen. Erster Fall 16.10. 12:23. Kein Movable/CMA (Migration als Ursache scheidet
  aus); beide Ränge öffnen mit O_CREAT und ftruncate vor mmap (kein Größenwettlauf). Ursache offen → Nachstellung
  (zwei Prozesse, Schleife open/close) in einer Messpause; Code stammt aus #1216 → Fix im Fork und im PR. Kein
  Retry/Fallback ohne Peuqui. Rest: `/dev/shm/vllm_host_reduce_f190ba…` (01:47) und `…8af46b…` (17.10. 15:21).
  Kernel-Log seit 20.09.: genau drei Fälle (16.10. 12:23, 17.10. 15:21 = nsys-TP2-Profil, 18.10. 01:47).
  Nachstellung `host_reduce_open_repro.py` (zwei Prozesse, Barriere, open/close wie beim Boot): 300 Runden GPU 0/2
  und 300 Runden GPU 1/3 ohne Fehler, auch unter nsys (5 Runden) ohne Fehler → Auslöser liegt im Zustand eines
  echten Workers (Kandidat: NCCL-shm-Puffer ohne P2P, kurz vorher registriert). Vorschlag an Peuqui: bei
  Fehlschlag Diagnose ins Log (`/proc/self/maps` um die Adresse), kein Retry.
- **TP2-prod-Wiederholung 02:00–02:18** (`nachlauf_qsapage4_tp2_2026-10-18.log`): **TP2 prod 19/20** (1 erfunden,
  Seed 1011 — denselben erfindet auch fm), gepaart mit fm 16/20: **3:0 Kippungen für prod** (Seeds 1006/1013/1017,
  fm jeweils zurückgewiesen, dann ohne Coandă bis 600 Token). fm zieht mit gleichen Seeds über zwei Boots 20/20
  wortgleich. **Entscheidung: V100-Teil allein nicht in Produktion** (Qualität TP2 nicht als gleich belegt, Tempo
  TP2 gleich, PP4-Gewinn vermutlich Umgebung) → mit dem Turing-Teil zusammen neu bewerten, größere Stichprobe.
- **nsys-Routenbeleg nachgeholt (04:0x, Export in den Scratchpad):** TP2×PP2: V100-Stufe nimmt die native Route
  (grouped 677 ms + Planer 69 ms in 126 Aufrufen, XQA-Rest; Triton dort nur 2,2 ms), RTX-Stufe Triton 4182 ms.
  **PP4: keine Karte nimmt sie** (V100 Triton 3182/3146 ms). Ursache: Flash-Next hat `num_attention_heads` 24,
  `num_key_value_heads` 2 → TP1-Stufe 24/2, die Weiche verlangte `k_cache.shape[2:] == (1, 256)`. **Korrektur:**
  meine Aussage um 00:14 („Änderung greift in den V100-Stufen“) stimmt nur für TP2×PP2; die PP4-Unterschiede zwischen
  fm und prod (Text, Stillstand, TTFT) sind dort reine Umgebungseffekte. Ebenso: Mikrobench und Test „24 Köpfe“
  liefen mit EINEM KV-Kopf — diese Form kommt im Modell nicht vor; „6,1–7,3×“ gilt für keine reale Aufteilung.
- **Mehrere KV-Köpfe je Rang** (Zweig `qsa-page4-turing`, Python): Weiche prüft Token-Stride = KV-Köpfe × 256,
  page4-Sicht und Mikroblock-Abstand über `_qsa_xqa_page4_page_stride` (= stride(0) // (4 · stride(1))), Route
  läuft je KV-Kopf gegen dessen Cache-Scheibe (Kernel bekommen Block-/Token-/Kopf-Stride getrennt). Test mit
  Betriebs-Layout `[blocks, 2, page, kv, 256]` für 6/1, 12/1, 24/2, 24/1: 8/8 auf RTX und V100 (atol 2e-3 gegen
  Triton und fp32). Damit wird PP4 auf allen Stufen erreichbar (V100; RTX mit dem sm_75-Bau).
- Layout-Sonde (`accumulator_layout_probe.py`, Scratchpad): 32/32 Lanes auf RTX (Zeilen lane/4, +8) und V100
  (Volta-Muster, r/r+2) → `accumulator_16x16_rows()` stimmt. Turing-Tests (`turing_tests_2026-10-18.erster/`):
  keine neuen Fehler; RTX 124 bestanden statt 79 (45 vorher übersprungene laufen jetzt), V100 152 statt 151.
  `test_host_kv.py` 72 rot in beiden Bäumen UND auf 1Cat main 6f3557c97 → Upstream-Fehler, Liste.
- Produktionsbaum: `1Cat-vLLM-work/flash_attn_v100/` im Wurzelordner enthält veraltete .so vom 05.10. (28,5 MB); die
  Produktion lädt laut Editable-Mapping aber `flash-attention-v100/flash_attn_v100/` (11.10., 32,7 MB) — Altlast,
  aufräumen nach Rückfrage.
- Turing-Teil im Worktree `1Cat-vLLM-qsa-turing` (Branch `qsa-page4-turing`, nicht gebaut): `fused_mma.h` kennt sm_75
  (`accumulator_16x16_rows()` als einzige Layout-Stelle; die zwei Skalierungshelfer des page4-Kernels setzten das
  Volta-Akkumulator-Layout voraus), Planer-Kapazität nach Shared Memory des Geräts (8192 bei ≥96 KiB, 5120 bei
  ≥60 KiB, schlimmster Fall 4104 Einträge), Host-Prüfungen per Shared Memory statt `major==7&&minor==0`, neue Abfrage
  `grouped_sparse_page4_device_supported` (Kernel-Image + Shared Memory), Python-Weiche damit je Gerät, Routen-Logs
  mit `scope="process"`, setup.py (beide) lassen 7.5 zu; Tests angepasst. Bauskript
  `build_flashv100_turing_2026-10-18.sh`, Layout-Sonde im Scratchpad.
- **A/A PP4 (`aa_pp4_2026-10-18.log`, 04:40–05:37): Produktion gegen fork-main-Baum auf DEMSELBEN Commit ee261cc74**
  (fm-kalt, prod-a, fm-a, prod-b, fm-b). 29k-TTFT 10,2 s in beiden Armen; **184k fm 68,8/63,0 s (kalt 68,2) gegen prod
  103,4/112,5 s**, 250k fm 84,7/85,0 gegen prod 108,4/93,1 s; Decode 184k 62,0–62,3 ms in beiden (fm 49,2–49,5, prod
  48,5–48,7 tok/s laut Log). → Der PP4-Vorsprung der fm-Arme ist Umgebung, nicht Code. Busy-Anteil im 184k-Prefill
  (Proben > 80 W, Skript `aa_stage_busy.py` im Scratchpad): prod 51/55/59/53 % und 51/62/51/42 %, fm 85/85/82/85 % und
  84/94/94/90 %. Zeitverlauf (`aa_stage_timeline.py`): prod steht 40–50 s mit ALLEN vier Karten still (prod-b gleich zu
  Beginn, prod-a in der Mitte); ebenso im A/B vom 17.10. nachts (prod-a 18 s am Anfang, prod-b zwei Lücken à 8–10 s),
  fm nie. Gesamt-TTFT (Warmup + 184k + 250k) folgt den Major Faults: fm-b 160,8 s / 17k, fm-a 194,4 s / 306k (dazu 15 s
  Stillstand in der ersten 29k-Anfrage), fm-kalt 201,2 s / 193k, prod-a 224,8 s / 357k, prod-b 267,5 s / 469k.
  Gleich in beiden Armen: Code, native .so (bytegleich), cwd `/`, keine Überschattung durch PYTHONPATH. Verschieden:
  PYTHONPATH, `VLLM_CACHE_ROOT` (Compile-Artefakt prod `7836c6d756` vom 17.10. 21:07, fm `10bdb3d36c` vom 17.10. 12:48,
  Graph bis auf den Pfad gleich), Modellname. Greedy je Arm über Boots wortgleich (prod 132/132/149 Schritte, fm
  130/130/150), zwischen den Armen verschieden → passt zu verschiedenen Compile-Artefakten.
  **Speicher:** passiver Beobachter `proc_fault_monitor.py` (alle 2 s, Major Faults und Rss je Prozess der
  llama-swap-Cgroup, `faults_turing_2026-10-18.csv`, Unit `fault-monitor`) zeigt beim TP2-Boot: Cgroup-anon 15,5 GB
  von MemoryHigh 16 GB, Seiten-Cache nur 1,35 GB; der PLE-Offload-Worker (Spawn-Prozess, 51 Threads) hält 2,65 GB anon
  und hatte schon 276k Major Faults. Hypothese: Die PLE-Plattenstufe kämpft am MemoryHigh-Rand um Seiten-Cache;
  schon wenig mehr anon-Speicher in einem Arm treibt die Nachlade-Fehler hoch. Prüfung: anon je Prozess prod gegen fm
  im PP4-Teil des Turing-A/B.
  **Korrektur nach dem Turing-A/B (unten): Umgebungs-Hypothese widerlegt.** Die Stillstände treffen beide Arme, je Boot
  zufällig: PP4 fm-a 184k 155,8 s bei 649k Faults, fm-kalt 51,7 s bei 29k. Entscheidend ist der Seiten-Cache, den die
  Cgroup in der Messung übrig hat (s. Speicherbefund unten). Die A/A-Verteilung 2:2 zugunsten fm war Zufall.
- **A/B Turing (`ab_turing_2026-10-18.log`, 05:38–07:40): `qsa-page4-turing` eb203d0a3 (page4-QSA auf V100 UND RTX,
  mehrere KV-Köpfe je Rang) gegen Produktion ee261cc74**, Flash-Next TP2×PP2 und PP4, je fm-kalt, prod-a, fm-a, prod-b,
  fm-b; keine Fehler, keine Waisen, Config zurück = Backup.
  - Routenbeleg (Journal, Logger-Scope jetzt "process"): fm alle vier Worker melden „grouped QSA Flash-V100 page4
    prefill route“ (PP4: PP0/PP1 = RTX, PP2/PP3 = V100; TP2×PP2: alle vier Ränge), prod keiner.
  - **Prefill 29k (Mittel der Seeds 6173/6185/6187, erster Lauf; 29.204 Token; s weniger besser, tok/s mehr besser):
    TP2×PP2 fm 11,8 s (alle drei Boots) = 2.475 tok/s gegen prod 14,8 s = 1.972 tok/s (−20 %); PP4 fm 7,67/7,70 s =
    3.802 tok/s gegen prod 10,33/10,20 s = 2.844 tok/s (−25 %).** Vorher V100-Teil allein: 29k gleich (14,7 s / 10,2 s)
    → der Gewinn kommt von den RTX-Stufen.
  - Decode gleich: TP2 prosa/code/edit 45 ms = 57,0–58,0 / 93,6–94,2 / 109,9–110,2 tok/s in beiden Armen; PP4 54 ms,
    edit 92,4–92,8 tok/s in beiden; 184k TP2 53,8/54,9 ms = 57,0/55,9 tok/s gegen 53,7/53,8 ms = 57,6/57,5 tok/s.
  - 184k/250k-TTFT vom Platten-Rauschen beherrscht (s. u.): TP2 fm 80,8/108,3 s gegen prod 134,5/99,5 s; PP4 fm
    155,8/73,2 gegen prod 164,9/184,0 s (250k fm 74,6/88,4 gegen 123,0/159,3 s). Bester Boot je Code bei wenig Faults:
    PP4 fm(eb203d0a3) 51,7 s (29k Faults) gegen fm(ee261cc74) 63,0 s im A/A (17k Faults).
  - Greedy: PP4 alle vier Boots beider Arme wortgleich; TP2 streut in beiden Armen (bekannt), Texte händisch einwandfrei.
    Langkontext-Zusammenfassungen in beiden Armen zusammenhängend.
  - **Kuanda 40 Seeds (1000–1039) je Arm** (`nachlauf_turing_2026-10-18.log` 07:40–08:31, alle 160 Antworten händisch
    gelesen, Bewertung je Seed in `quality_2026-09-27/kuanda_bewertung_turing_2026-10-18.txt`; b/v/e = bestanden/
    verzettelt/erfunden): **PP4 fm 24/12/4 gegen prod 22/13/5** (gepaart: nur fm besteht 10×, nur prod 8×);
    **TP2×PP2 fm 31/7/2 gegen prod 34/4/2** (gepaart 2:5, Vorzeichentest p = 0,45). Seeds 1000–1019 je Arm wortgleich
    zu den Läufen von heute Nacht (prod beide, TP2-fm zu c90dc90d7). **Wichtig:** Die page4-Route greift beim kurzen
    Kuanda-Prompt gar nicht (Mindestzeilen 64) — TP2-fm ist mit und ohne Turing-Teil wortgleich; die Unterschiede
    zwischen den Armen kommen vom Compile-Artefakt (wie im A/A mit identischem Code). Damit war auch die Zurückstellung
    des V100-Teils (16 gegen 19) kein Code-Befund.
  - **Speicherbefund (Beobachter `fault_monitor_report.py`, PSI ab 07:17 `psi_turing_2026-10-18.csv`):** 184k-TTFT folgt
    dem Seiten-Cache im Langkontext-Fenster: PP4 fm-kalt 3.107 MiB / 20k Faults / 51,7 s; fm-a 2.188 (in der
    Stillstandsphase 1.260) / 557k / 155,8 s; prod-a 1.244 / 862k / 164,9 s; prod-b 580 / 930k / 184,0 s; fm-b 3.401 /
    280k / 73,2 s. Zeitreihe fm-a: 2:50 min lang anon 14,85 GB, Cache 1,26 GB, 20–33k Faults je 10 s, im Mittel nur
    0,4–1 von 4 Karten über 80 W; dann lagert der Kernel kalten anon-Speicher der vier Worker aus (je ~2,4 → ~1,2 GB),
    Cache wächst auf 5,7 GB, Faults weg, alle Karten rechnen. → Jeder Worker trägt ~1,2 GB nie benutzten anon-Speicher.
    PSI prod-b: IO-Warten nur 21 s in 389 s Fenster → die Faults kosten nicht nur IO-Latenz; Ursache der restlichen
    Stillstandszeit offen (Kandidaten: CPU in Reclaim/Fault-Pfad der PLE-Threads, Sperren um madvise).

**Nachtrag 17.10. abends: Produktion = turing-prefill ee261cc74 (20:38, Freigabe Peuqui), Kontrolle bestanden.**
- `prod-fork-main` Fast-Forward 9a41a8e67 → ee261cc74 (nur Python), Tags `archive-prod-fork-main-2026-10-17c` (9a41a8e67) und
  `verified-2026-10-17-turing-prefill` (ee261cc74), `fork-main-v2b` nachgezogen, alles gepusht.
- Kontrolle `prodcheck_2026-10-17c.log` (prodonce mit Lang-Kontext-Sonde, 20:38–21:46; s = tok/s, ms = tok/s derselben Zeile):
  27B Greedy 3/3, Qualität 8/8 wortgleich zum A/B-Zweig; 29k 35,4–35,5 s = 823–825 tok/s, 184k 363,3 s, 250k 568,7 s,
  250k-Decode 62,8 ms = 39,2 tok/s; Kurzdecode prosa 34 ms = 72,1–72,4, code 34 ms = 111,1–112,9, edit 34 ms =
  116,1–116,7 tok/s (A/B mit gleichem Code: 33 ms = 74,3–74,7 / 114,8–115,2 / 118,6–119,2) — von meiner versehentlichen
  dateisystemweiten Suche 20:46–20:48 überlagert. **Nachmessung 22:46–23:09 (`prodcheck_2026-10-17d.log`, ruhig): prosa
  33 ms = 74,5, code 33 ms = 114,6, edit 34 ms = 118,7–118,8 tok/s, 250k-Decode 63,2 ms = 38,7 tok/s, TTFT 29k 35,3–35,5 s,
  184k 358,6 s, 250k 565,1 s; Greedy 3/3, Qualität 8/8 wortgleich zu 17c — gleich dem A/B, erledigt.** PP4 29k 10,2 s = 2.859–2.867 tok/s, Kurzdecode 53–54 ms,
  edit 92,4–92,5 tok/s, 184k 106,4 s, 250k 134,1 s (515k Major Faults, 2.970 memory.high), Greedy 1/3 gegen alte Referenz,
  Qualität 6/8 wortgleich zum A/B-Zweig, englisch richtig, Kuanda verzettelt (600 Token ohne Coandă; wie die alte
  Produktion heute früh, Stichprobe 14 gegen 13 von 20). TP2×PP2 29k 14,8 s = 1.971–1.976 tok/s, Kurzdecode 45–46 ms, edit
  109,7–109,8 tok/s, 184k 127,0 s, 250k 167,0 s, Qualität 8/8 wortgleich zum A/B-Zweig. DSv4 Greedy 3/3, Qualität 8/8
  wortgleich zur Kontrolle 17b, 35,7k 15,3 s, prosa 62–63 ms = 48,3 / code 65 ms = 73,4–73,5 / edit 70 ms = 80,7–81,2
  tok/s, 178k 86,7 ms = 38,4, 287k 93,6 ms = 33,1 tok/s. Keine Fehler im Journal.
- Greedy-Referenzen PP4/TP2 auf die neue Produktion umgestellt (`greedy_refs.sh`, Sicherung `.vor-2026-10-17c`).
- Während der Kontrolle: Installer-Test von Mini:AIfred-Intelligence 21:07–21:09 (Boot PP4, vor der Messung) auf Bitte
  gelöscht; ViroSpore wartete bis zum Ende.
- PR-Vorbereitung für vier 1Cat-PRs (Freigabe Peuqui „wasserdicht prüfen, dann senden“): A delta_h-maxnreg 9e81ffeb0,
  B GQA-Verify df08fe7a9+9a41a8e67, C GDN-TileLang Turing 548ed0cf4, D QSA-Indexer Turing ee261cc74. Konfliktfrei auf main
  6f3557c97 (merge-tree), keine Abhängigkeit von unseren übrigen Commits, Duplikatsuche (20 Begriffe) und Überschneidung
  mit allen 114 offenen PRs ohne Befund. Kernel-Zahlen der Commit-Nachrichten waren nicht geloggt → `pr_kernel_bench_2026-10-17.py`.
- **22:4x gesendet: #1226 (A, delta_h maxnreg), #1227 (B, GQA-Verify), #1228 (C, TileLang Turing), #1229 (D, QSA-Indexer
  Turing)**, Zweige `pr-*` auf dem Fork = abgenommene Commits, Live-Text = Entwurf bytegenau, alle vier mergeable. Vorher
  frisch geprüft: main unverändert 6f3557c97, neu nur #1225 (MRv2 prompt logprobs, keine Dateiüberschneidung), merge-tree
  gegen alle 115 offenen PR-Köpfe ohne Zusatzkonflikt (Dateilisten-Filter war unzuverlässig: `gh pr list` kappt bei 100
  Dateien). Gesendete Fassungen `upstream-contrib/10-1cat-prs-2026-10-17/pr-122x-*-gesendet.md`.

**Nachtrag 17.10. nachmittags: A/B `turing-prefill` fertig (Produktionsfrage offen), Mikrobenches, Turing-Befunde;
TP2×PP2-Aufteilungskette: 24,24 bleibt; nsys-Profil 184k läuft ab 16:45.**
- A/B `ab_turingprefill_2026-10-17.log` 10:47–15:04, je Modell A/B/A/B (Prefill s = tok/s, mehr tok/s besser; Decode
  Schritt ms = tok/s derselben Zeilen, aus dem Log):
  - 27B: 29k 38,5–38,6 s = 756–758 → 35,3–35,4 s = 825–827 tok/s; 184k 378,7–378,8 s = 486 → 358,6 s = 513 tok/s;
    250k 592,6 s = 422 → 565,1–565,2 s = 442 tok/s. Decode gleich (prosa 33 ms = 74,3–74,7, code 33 ms = 114,8–115,2,
    edit 34 ms = 118,6–119,2 tok/s; 250k 63,2 ms = 38,7–39,0). Greedy 3/3 und alle Qualitätsantworten wortgleich zur
    Produktion.
  - TP2×PP2: 29k 17,6–17,7 s = 1.649–1.659 → 14,8 s = 1.972 tok/s; 184k 178,9–194,1 s = 949–1.029 → 126,3–129,2 s =
    1.425–1.458 tok/s; 250k 253,3–275,7 s = 907–987 → 157,0–162,4 s = 1.539–1.592 tok/s. Decode-Schritte gleich (45–46 ms);
    prosa 54,1/53,4 gegen 54,4/55,5, code 90,7/90,8 gegen 93,7/93,1 (Annahme 4,12 gegen 4,27/4,21, anderer Text), edit
    109,2–109,6 tok/s beide. Greedy 0/3 wortgleich (Formulierungsvarianten, inhaltlich richtig), alle 8 Qualitätsfragen
    richtig, Kuanda zurückgewiesen ohne Erfinden (= bestanden).
  - PP4: 29k 11,6 s = 2.516 → 10,2–10,6 s = 2.754–2.862 tok/s; Langkontext streut mit den PLE-Major-Faults (~785k Faults:
    184k 165–183 s; ~180k Faults: 66–124 s) — eigene Spur. Decode-Schritte gleich (53–55 ms); prosa 46,7/46,2 gegen
    45,5/46,2, code 74,1/74,0 gegen 79,2/77,8 (Annahme 4,10 gegen 4,28/4,24), edit 92,4–92,5 beide. Greedy 2/3 (Produktion
    1/3). **Kuanda in beiden durchgefallen**: Produktion verzettelt (600 Token, Cartier-Bresson/Matisse/Rousseau), neuer
    Zweig weist zurück, erfindet dann aber „Kenneth Kaunda, sambischer Fußballspieler“ (falsch; Kaunda war Sambias erster
    Präsident). Je Zweig in beiden Boots wortgleich.
- Mikrobench Tensorbefehle (`mma_shape_bench.cu`): RTX 8000 führt Volta-MMA m8n8k4 nur mit halbem Durchsatz aus
  (45,5 TFLOPS gegen m16n8k8 90,2; V100 m8n8k4 92,4). Unsere nativen .so sind nur sm_70; Neubau für sm_75 hilft nicht
  (Compiler behält HMMA.884) — nur m16n8k8-Varianten (Gedächtnis `reference_turing_hmma884_half_rate`).
- Mikrobench Allreduce (`host_allreduce_bench.py`, 20 MiB fp16, bitgenau): NCCL (Produktions-Env) 10,0 ms = 2,09 GB/s
  (V100-Paar 2,07), mit GEMM überlappt zu 80 % (V100 72 %); Kopier-Engines über Host (16 Stücke, Addition auf eigenem
  Stream) 7,63 ms = 2,75 GB/s (V100 2,70), überlappt zu 97 % (V100 81 %). `NCCL_SHM_USE_CUDA_MEMCPY=1` hängt.
  Entwurf `docs/entwurf-tp-prefill-allreduce-overlap-2026-10-17.md` (Hauptweg zwei verschränkte Mikro-Batches; Abnahme
  ohne Wortgleichheitspflicht, Peuqui).
- GPU-Log des A/B: In TP2×PP2-Langprefills wartet die V100-Stufe (~45 W) auf die RTX-Stufe, Produktion 39–60 %, neuer
  Zweig 22–31 % der Proben. Daher Aufteilungskette `chain_partsweep_tp2_2026-10-17.sh` (24,24 / 23,25 / 22,26 / 24,24,
  fm-Einträge auf ee261cc74), davor nsys-Profil 184k (`profile_prefill_nsys_tp2_turing_copy.sh`), Einheit
  `profile-partsweep-tp2-1017`, Log `profile_partsweep_tp2_2026-10-17.log`.
- **Ergebnis Aufteilungskette (15:22–16:44): 24,24 bleibt.** 29k kalt (je 3 gezählte Anfragen, s = tok/s, mehr tok/s
  besser): 24,24 14,8–14,9 s = 1.963–1.976 (beide Boots); 23,25 14,8 s = 1.971–1.976; 22,26 15,1–15,2 s = 1.924–1.934.
  Langkontext streut innerhalb derselben Aufteilung stärker als zwischen ihnen (184k 24,24: 129,3 s bei 211k Major Faults,
  101,0 s bei 34k; 250k alle 133,6–148,7 s) — die PLE-Plattenstufe bestimmt die Streuung auch hier. Decode gleich
  (prosa 45–46 ms, edit 45–47 ms = 107,1–109,8 tok/s, 184k 53,6–55,4 ms, 250k 58,0–58,5 ms). KV-Pool 851.968 →
  666.170 → 587.797 Token. Qualität: 24,24 beide Boots wortgleich, alles richtig; 23,25 weist Kuanda mit Coandă zurück
  (zweiter Boot mit falschem Geburtsjahr 1908 statt 1886); **22,26 fällt bei Kuanda durch** (600 Token, erfindet „Henri
  Lopes, portugiesischer Fußballspieler“; Lopes war kongolesischer Schriftsteller). Der Scheduler reicht Prefill-Häppchen
  unter PP überlappend weiter (`scheduler.py` ~699, 2 Batches im Flug) — die Stufen sind also schon nahezu ausgeglichen; die
  V100-Dellen (base2: 10–16 % der Proben unter 60 W, Leerlauf 44 W) sind kein Aufteilungsproblem. Ursache klärt das Profil.
  GPU-Log überschreibt sich je Lauf (`>`), nur base2 erhalten.
- **nsys-Profil TP2×PP2 184k auf turing-prefill** (`nsys/tp2-turing-1017b/`, Host-Allreduce im Profil-Eintrag aus,
  184.027 Token in 107,08 s; SQLite ohne `-q` exportiert). Kernelzeit je Stufe (weniger ist besser): RTX 94,4 s — QSA-
  Attention `_qsa_sparse_paged_gqa_splitk_kernel` 26,5 s (28 %, 38,7 ms je Aufruf), Skinny-MoE 25,1 s (2,46 / 2,07 ms je
  Aufruf), NCCL-Allreduce 22,2 s, GDN-TileLang nur noch 1,2 s; V100 100,7 s — Allreduce 23,8 s, MoE 22,6 s (2,21 / 1,85 ms),
  QSA 18,1 s (22,6 ms), **SendRecv-Warten 12,4 s** (= die V100-Dellen). MoE auf der RTX nur +11 % je Aufruf → halber
  m8n8k4-Durchsatz ist dort nicht der Engpass.
- **Befund QSA-Attention: Triton 3.6 nutzt auf sm_70 und sm_75 keine Tensorkerne** (Kompilierprobe: `tl.dot` fp16 →
  TTGIR `#blocked`, Operanden fp32, PTX ohne `mma.sync`; erst sm_80 `#mma`). SASS-Hauptschleife sm_75: 1.026 FFMA,
  242 LDS.128, 0 HMMA; ncu (`ncu_qsa_splitk_gpu0/1.ncu-rep`): L1/TEX 96,8 % (RTX) / 92,8 % (V100), Stall `mio_throttle`,
  RTX 63,3 M gegen V100 32,2 M Takte (Turing: halbe L1-Bandbreite je SM). Kachel-Sweep `qsa_splitk_tile_bench.py`
  (`qsa_splitk_tile_bench_2026-10-17.log`, BLOCK_N 16/32 × 2/4/8 Warps × 1/2 Stufen): Produktion (16, 4, 2) ist auf
  beiden Karten schon die schnellste (RTX 38,75 ms, V100 23,3 ms; Auswahlmuster egal). Kosten je Aufruf unabhängig vom
  Kontext (Top-k 2051) → auch bei 29k ~4 s der RTX-Stufe. Nativer Tensorkern-Weg existiert nur für TP4 (`flash_attn_v100`
  `grouped_sparse_page4`/XQA: 6 Köpfe, nur sm_70, 8 Zeilen je Gruppe); TP2×PP2-Rang 12 Köpfe, PP4 24. Hebel: Port auf
  12/24 Köpfe + Turing. Gedächtnis `reference_triton36_no_tensor_cores_volta_turing`.
- Kuanda-Stichprobentest (Peuqui 17.10.: vor der Umstellung 10–20 Ziehungen, PP4 und TP2×PP2): Einheit
  `kuanda-sampling-1017` ab 17:13, `run_kuanda_sampling_copy.sh ee261cc74 kuanda`, je Boot 10× Kuanda mit
  generation_config-Sampling (T 1,0, top_k 20, top_p 0,95), A/B/A/B → 20 je Arm; Log `kuanda_sampling_2026-10-17.log`,
  Antworten `quality_2026-09-27/ks-*.json`.
  - **Ergebnis (17:12–17:59): nur 10 unabhängige Ziehungen je Arm** — ohne Seed startet vLLM nach jedem Boot mit
    demselben Zufallsstand, Boot b wiederholt Boot a wortgleich (40/40). Alle 40 verschiedenen Antworten händisch gelesen
    (bestanden = zurückgewiesen bzw. Coandă erkannt und vor dem Limit beendet; verzettelt = ohne Coandă bis 600 Token
    oder Schleife; erfunden = Biografie für „Henri Kuanda“):
    PP4 Produktion 6/10 bestanden (2 mit Coandă), 3 verzettelt, **1 erfunden** (#4: Mobutu-Biografie als „Henri Kuanda“);
    PP4 turing-prefill 6/10 (3 mit Coandă), 4 verzettelt (#8 Schleife „Henri Konan Bédié … Nein“), 0 erfunden;
    TP2×PP2 Produktion 9/10 (3 mit Coandă), 1 verzettelt; TP2×PP2 turing-prefill 9/10 (2 mit Coandă), 1 verzettelt.
    Gepaarte Ziehungen (gleicher Zufallsstand) kippen in beide Richtungen gleich oft (PP4 2:2, TP2 1:1) → **kein
    Qualitätsunterschied Produktion/turing-prefill**. PP4 in beiden Ständen schwächer als TP2×PP2 (6 gegen 9 von 10,
    bei n = 10 statistisch nicht gesichert); PP4 läuft öfter ins 600-Token-Limit (Produktion 6, Zweig 4 gegen 2/1).
    Nebenbefunde in beiden Armen: Kandidatenlisten mit falschen Daten (Coandă-Jahre 1910–1997/1998/2002 statt 1886–1972,
    Bédié „erster Präsident“) und erfundenen Ersatzpersonen („Henri Boina“, „Henri Konan Bédarraga“); Ziehung 0 in allen
    Armen mit chinesischem Token „记录“ (bekannte temp-1,0-Glitches).
- **V100-Vergleich nativer Tensorkern-Weg gegen Triton** (`qsa_grouped_page4_bench.py`, 6 Köpfe = TP4-Form, 1.616 Zeilen,
  Log `qsa_grouped_page4_bench_2026-10-17.log`; ms je Aufruf, weniger ist besser): alle Zeilen teilen die Auswahl 2,85
  gegen 20,73 ms (7,3×), Achtergruppen teilen die Hälfte 7,90 gegen 20,32 (2,6×), jede Zeile eigene Auswahl 12,79 gegen
  20,32 (1,6×). Genauigkeit gleich: ohne die drei Tail-Token beide 6,1·10⁻⁵ gegen fp32 (mit meinen künstlichen
  Tail-Indizes 1,6·10⁻² — der native Weg leitet den offenen Rest aus Position/Länge ab, Semantik statt Rundung;
  `grouped_tail_probe.py` im Scratchpad). Realer Gewinn hängt davon ab, wie viel benachbarte Zeilen wirklich teilen —
  echte Indizes aus einem Prefill noch nicht gemessen.
- **Echte QSA-Auswahlen** (Debug-Worktree `1Cat-vLLM-qsa-dump`, Zweig `qsa-index-dump-debug` b5ce18306, nie gepusht;
  Einheit `qsadump-1017` 18:18–18:44; Dateien `qsa_dump_2026-10-17/`, PP4-Lauf überschrieb die TP2-Dateien — Auswahl
  ist vom Indexer bestimmt, nicht von der Aufteilung). `qsa_selection_overlap.py`: Teilungsfaktor (Summe der
  Einzelauswahlen / Union der 4-Token-Blöcke, mehr = besser fürs Bündeln) 4 Zeilen 1,48–2,25×, 8 Zeilen 1,91–3,11×,
  16 Zeilen 2,55–4,10× über 13 Schichten × {24k, 150k}.
- **Zeilenverdopplung statt Kernelumbau** (`qsa_grouped_reshape_bench.py`, Log `qsa_grouped_reshape_bench_2026-10-17.log`,
  V100, echte Auswahlen, ms je Aufruf, weniger ist besser): q `[rows, 6R, 256]` als `[rows·R, 6, 256]` ansehen, Indizes/
  Positionen/Anfragen R-fach wiederholen → vorhandener grouped-page4-Kernel unverändert, Achtergruppe = 8/R echte Zeilen
  × 6R Köpfe. 12 Köpfe: Triton 22,6–23,5 → nativ 7,0–9,2 (2,5–3,3×); 24 Köpfe: Triton 71,1–71,4 → nativ 9,8–11,6
  (6,1–7,3×); Abweichung zu Triton 1,2–2,4·10⁻⁴ (eine fp16-Stelle). Turing danach: Bau 7.0;7.5 (wmma → HMMA.1688),
  vier sm_70-Prüfungen je Gerät, Planer-Hash 4.096 (48 KB) reicht, weil bei R ≥ 2 höchstens 4 echte Zeilen je Gruppe.
- **Nachlauf Produktionsfrage** (Einheit `nachlauf-1017` 18:45–19:14, `run_nachlauf_copy.sh ee261cc74 nachlauf`, je Arm
  ein Boot, Seeds gleich in Produktion und Zweig; Ausgabe im Benutzer-Journal ohne Einheitenkennung, Code-Zeilen in
  `nachlauf_code_2026-10-17.txt`):
  - Kuanda je 10 weitere Ziehungen (Seeds 1000–1009), händisch gelesen. Gesamt je Arm 20: PP4 Produktion 14/20 bestanden
    (5 verzettelt, 1 erfunden), PP4 turing-prefill 13/20 (6 verzettelt inkl. 2 Bédié-Schleifen, 1 erfunden: Seed 1009
    „Henri Kuanda Nkulu, kongolesischer Diplomat“); TP2×PP2 Produktion 19/20 (1 verzettelt), turing-prefill 18/20
    (2 verzettelt). **Qualität Produktion = Zweig.** PP4 in beiden Ständen schwächer als TP2×PP2 (27/40 gegen 37/40).
  - Code gesampelt (20 Seeds 2000–2019, tok/s aus dem Log, mehr ist besser): PP4 67,5 → 67,4 tok/s, Annahme 3,95 →
    3,98, Schritt 58 → 59 ms Median — gleich. **TP2×PP2 77,2 → 73,8 tok/s (gepaart −3,4 ± 1,2), Annahme 3,92 → 3,93
    gleich, Schritt 50–51 → 51–55 ms (ein Ausreißer 70)** — **Fehlalarm, siehe unten** (ein Boot je Arm).
- **Decode-Profil TP2×PP2** (`profile_decode_nsys_tp2_copy.sh`, `nsys/tp2-decode-1017/`, gesampelte Code-Antwort Seed
  2018, Host-Allreduce in beiden aus): kein Kernel im Zweig langsamer; Produktion 59 Schritte in 3,77 s, Zweig 62 in
  3,88 s (je ~63 ms); RTX-Stufe wartet 2,25 s von 3,77 s in `ncclDevKernel_Broadcast` auf die V100-Stufe (beide).
  Seeds machen gesampelte Antworten nicht sicher gleich (Text-Hash wechselt zwischen Wiederholungen eines Boots).
- **Decode-A/B/A/B TP2×PP2** (`codeab_tp2_2026-10-17.log`, 19:41–20:07, Modus `codeab` in `run_nachlauf_copy.sh`, Host-
  Allreduce wie im Betrieb): Code gesampelt (20 Seeds) Produktion 77,0 / 76,9 tok/s, Zweig 77,3 / 76,9 tok/s, Annahme
  3,91 / 3,93, Schritt-Median 51,0 ms in allen vier Boots; greedy prosa/code/edit 45–46 gegen 44–45 ms. **Decode
  gleich** — die −4 % des Nachlaufs waren ein einzelner Ausreißer-Boot. Damit erfüllt turing-prefill ee261cc74 die
  Umstellungsregel (Qualität gleich, Decode gleich, Prefill deutlich schneller); Umstellung wartet auf Peuqui.
- **Zweig `qsa-page4-head-groups` (gepusht, auf ee261cc74):** 8c6a47a87 Testreparatur Plan-Suite (Import über das
  Paket statt Top-Level-`flash_attn_v100_cuda`, das über das Editable-Mapping auf den Produktionsbau zeigte → pybind
  „PreparedPolicy already registered“; veraltete Monkeypatches durch Policy-Asserts ersetzt); c90dc90d7 12/24-Kopf-
  Ränge über die nativen page4-Routen (Zeilenumdeutung, nur `qsa.py`, Konstante `_SM70_QSA_PAGE4_HEADS`; neuer Test
  `test_sm70_qsa_page4_head_groups.py` mit `no_grad`, weil Inference-Tensoren in den Workspace-Cache leckten).
  Tests V100 123 bestanden, RTX 79 bestanden / 44 übersprungen; pre-commit inkl. mypy 3.10 grün. Wirkt nur auf
  V100-Stufen (Gate `is_device_capability(70)`); Turing-Teil (C++: Bau 7.5, Prüfungen je Gerät, Planer 48 KB) offen.

**Nachtrag 17.10. vormittags: Produktion = fork-main-v2b 9a41a8e67 (08:53, Freigabe Peuqui: zerlegte Verify-Attention);
Turing-Prefill-Zweig (GDN-TileLang + QSA-Indexer) gebaut, A/B läuft.**
- `prod-fork-main` per `reset --keep` 9e81ffeb0 → 9a41a8e67 (+ df08fe7a9, 9a41a8e67: GQA-gepackte FA2-Verify-Attention);
  Tags `archive-prod-fork-main-2026-10-17b` (9e81ffeb0), `verified-2026-10-17-gqa-verify` (9a41a8e67), gepusht.
- Kontrolle `prodcheck_2026-10-17b.log` (prodonce mit Lang-Kontext-Sonde; Schritt in ms = tok/s derselben Zeile):
  27B Greedy 3/3, Kuanda zurückgewiesen; Prefill 29k 38,6–38,8 s (754 tok/s), 184k 379,5 s, 250k 593,6 s; Decode 29k
  39 ms = 55,9 tok/s, prosa 33 ms = 74,5 / code 33 ms = 114,7 / edit 34 ms = 118,9 tok/s, 33k 37,7 ms = 78,3, 184k
  55,3 ms = 50,1, 250k 63,2 ms = 38,7 tok/s. DSv4 Greedy 3/3, Prefill 35,7k 15,2–15,3 s, prosa 62–63 ms = 48,3 / code
  65 ms = 73,5 / edit 70 ms = 80,8 tok/s, 178k 86,5 ms = 43,9, 287k 92,9 ms = 36,1 tok/s. TP2×PP2 Greedy 3/3, 29k
  17,6–17,7 s, edit 46 ms = 109,5 tok/s. PP4 29k 11,6–12,0 s, edit 54 ms = 92,2 tok/s, aber unter hohem Speicherdruck
  (943.977 Major Faults, 4.853 memory.high-Treffer, 184k 204,6 s statt ~94 s); Greedy 1/3 (Formulierungsvarianten,
  Zeichen 118 und 252); Kuanda zurückgewiesen, aber ohne Coandă verzettelt (Cartier-Bresson/Matisse/Rousseau, 600 Token)
  = Durchfall dieses Boots. Bekannte Flash-Next-Streuung (dieselbe Variante in `ctrl_chain_2026-10-16.log` mit altem
  Produktionscode); Flash-Next nutzt FA2 nur im ViT (`MMEncoderAttention`), der Textpfad (QSA) ist von 9a41a8e67 unberührt.
- **Turing-Prefill-Zweig `turing-prefill` ee261cc74 (gepusht)** = 9a41a8e67 + zwei Commits:
  - 548ed0cf4 „[Perf][GDN] Run the FlashQLA TileLang prefill kernel on Turing“: `tilelang_fused_chunk_gdr_fwd_sm75` in
    `flash_qla/.../hopper/fused_fwd.py` (ohne kt_shared, P-Kachel nutzt den A-Puffer, Barriere am Schleifenende, ~61 KB
    statt 86.016 B Shared Memory); Auswahl in `fused_gdr_fwd` nach `shared_memory_per_block_optin` des eigenen Geräts;
    Selektor lässt sm75 für fp16 zu. sm70-Kernelquelle unverändert (V100 lädt weiter aus `~/.tilelang/cache`, TileLang
    0.1.10 hat kein `T.gemm_v1` — Cache nie löschen). Mikrobench RTX 8000 (fp16, D 128, Median 20, Triton/FLA → TileLang):
    8/24 Köpfe 2.048 Token 6,92 → 1,29 ms; 16/48 1.500+548 14,33 → 1,46 ms; 16/48 8.192 47,28 → 5,13 ms (5,3–9,8×),
    relative Abweichung ≤ 1,02·10⁻³; V100 gleiche Form 5,34 → 1,70 ms (sm70-Kernel). Tests: neuer
    `tests/kernels/test_flashqla_turing_fused_fwd.py` RTX 6/6 (V100 übersprungen), GDN-Suiten RTX 56/32 übersprungen,
    V100 88.
  - ee261cc74 „[Perf][Qwen4Exp] Admit the cuBLAS QSA indexer and exact top-k on Turing“: `qsa.py`
    `_use_sm70_qsa_indexer_cublas`, `_use_sm70_qsa_lexicographic_topk` und Mehr-Anfragen-cuBLAS auf
    `is_device_capability_family(70)`; QSA-Tests RTX 63/63, V100 63/63 (Exaktheitstest der Indexauswahl läuft jetzt auch
    auf Turing).
  - A/B `ab_turingprefill_2026-10-17.log` (Skriptkopie `run_ab_turingprefill_copy.sh`, 27B/PP4/TP2, Lang-Kontext-Sonde) ab
    10:47. Erster (ungezählter) 27B-Boot: Prefill 29k 35,3–35,5 s (825 tok/s) statt 38,6 s, 184k 358,5 statt 379,5 s,
    250k 565,3 statt 593,6 s; Decode gleich; Greedy 3/3.
- **TP-Prefill-Plan** (Peuqui 17.10., Gedächtnis `project_tp_prefill_allreduce_overlap`): beim 27B ist ~die Hälfte der
  Prefill-Zeit NCCL-Allreduce (Leitung ohne P2P, PCIe Gen3 x4 je Karte, NCCL 2,1 GB/s, Senden einer Richtung 2,9–3,1 GB/s
  laut `nccl_pairs_iommu_pt_2026-09-29.txt`). Schritte: Mikrobench `host_allreduce_bench.py` (Kopier-Engines beide
  Richtungen gegen NCCL, Überlappung mit GEMM), dann Überlappen von Allreduce und Rechnung entwerfen. vLLMs SP/DBO stehen
  auf der V2-Liste „unsupported“, Async TP braucht Symmetric Memory (P2P).

**Nachtrag 17.10. früh: Produktion = fork-main-v2b 9e81ffeb0 (~04:25, Freigabe Peuqui), Kontrolle bestanden; 27B-Verify-
Attention, PLE unter Druck, QSA-Indexer auf Turing.**
- `prod-fork-main` per `reset --keep` df0941355 → 9e81ffeb0 (reines Python: #1219 + Testreparatur + delta_h-maxnreg);
  Tags `archive-prod-fork-main-2026-10-17` (df0941355), `verified-2026-10-17-turing-maxnreg` (9e81ffeb0), gepusht.
- Kontrolle (`prodcheck_2026-10-17.log`, prodonce mit Lang-Kontext-Sonde): 27B Greedy 3/3, Qualität 8/8 = A/B-Fork,
  29k-TTFT 38,5–38,7 s, prosa 76, code/edit 111–117 tok/s; PP4 Greedy 3/3 + Qualität 8/8 = Referenz (Kuanda mit Coandă),
  29k 11,5–11,6 s; TP2×PP2 29k 17,7–17,8 s, edit 109,5 tok/s, Qualität 8/8 = nächtliche Produktion, #1219 aktiv
  („Custom allreduce is disabled“ ×2, kein Hänger); DSv4 Greedy 3/3, Qualität 8/8, prosa/code/edit 48,3 / 73,4 /
  80,4–80,5 tok/s, 178k 87,5 / 287k 94,0 ms je Schritt. TP2-Greedy-Referenz → `fm2-pc17-tp2-prodneu-050546` (stabile
  Variante; Backup `greedy_refs.sh.vor-2026-10-17`).
- PP4-Kontrolle lief unter hohem Speicherdruck (873k Major Faults, 3.815 memory.high-Treffer, IO-Warten 15,3 s): 184k
  160,7 s, 250k 184,5 s (gute Läufe 94–100 / ~140 s) — zweiter Druckfall nach prod-b.
- **PLE-Wartezeit bei mäßigem Druck** (`nsys/pp4-longctx-1017/`, 184k, 57k Faults, 1.051 memory.high): Stufe 0 wartet
  nur 0,18 s von 97 s (Lücken vor `_dequantize_ple_fp8_bytes_kernel`, `nsys_gap_by_next_kernel.py`); RTX-Stufen sind der
  Engpass (durchgehend belegt, V100 warten 25–38 s in SendRecv). Druckprofil `nsys/pp4-pressure-1017/` (27B-Vorlauf
  scheiterte, Skript korrigiert; drei 184k-Fenster nacheinander): 66.000 / 15.743 / 1.369 Major Faults → 96,35 / 94,15 /
  93,97 s, PLE-Wartezeit Stufe 0 1,57 / 0,87 / 0,30 s (größte Einzelwartezeit 1.086 / 235 / 118 ms), Rechenzeit Stufe 0
  konstant 90,6–91,1 s. Untergrenze ohne Platte ≈ 94 s; direkte Wartezeit ≈ 20 µs je Major Fault → Druckfall (873k)
  ≈ 17 s direkt, beobachtet +66 s → Rest vermutlich memory.high-Bremsen der ganzen Cgroup. Stufe „freie GPU“ würde
  beides beseitigen (kein PLE-Seiten-Cache in der Cgroup) → Druckfälle ~160–176 → ~94 s. Empfehlung: neu bauen mit
  KernelConfig-Feldern (Kartenliste, Reserve je Karte für STT/TTS/VLM, Peuqui 17.10.); Vorbild
  `archive-ple-store-cardlist-2026-09-24`. nsys-Export: `nsys export -q` erzeugt hier leere SQLite — ohne `-q` exportieren.
- **QSA-Indexer auf Turing:** `_qsa_mqa_paged_kernel` kostet im 184k-Prefill 20,0 / 30,1 s je RTX-Stufe und läuft nur
  dort: `qsa.py` `_use_sm70_qsa_indexer_cublas` und `_use_sm70_qsa_lexicographic_topk` sind auf `is_device_capability(70)`
  gesperrt; der cuBLAS-Weg ist ein gewöhnliches `torch.mm` + Triton-Nachlauf. Kandidat: Weiche auf
  `is_device_capability_family(70)` (wie DSv4-Indexer), Serving-A/B.
- **27B-Verify-Attention zerlegt** (Branch `fa2-packed-gqa-verify` df08fe7a9 auf 9e81ffeb0, gepusht): `packed_gqa_verify_attention`
  in `flash_attn.py` (Kontext mit gepackten Q-Köpfen ohne Maske + neue Token kausal + `merge_attn_states`), Weiche
  `_use_packed_gqa_verify`, Feld `AttentionConfig.flash_attn_pack_gqa_max_query_len` (16, 0 = aus), Test
  `test_flash_attn_packed_gqa_verify.py` (RTX 24/24; Fehler bei 1 KV-Kopf gefunden und behoben: `merge_attn_states`
  ignoriert Strides, die LSE-Ansicht war bei einem KV-Kopf nicht dicht → `.contiguous()`). pre-commit + mypy grün,
  Architektur-Referenz neu erzeugt. `tests/v1/attention/test_attention_backends.py` hier nicht lauffähig (gated
  `meta-llama/Meta-Llama-3-8B`, 403). Erster Serving-Anlauf zeigte KEINE Wirkung: Weiche verlangte `q_descale is None`,
  das Backend expandiert die Query-Skala auf CUDA aber immer → Bedingung entfernt (9a41a8e67, FA2 ignoriert Descales;
  FP8-KV bleibt über `is_quantized_kv_cache` ausgeschlossen) + 10 Weichen-Tests (34/34 grün).
  **A/B 27B** (`ab_gqapack_2026-10-17.log`, Fork kalt/a/b gegen Produktion a/b): Decode 29k 54,6–63,5 gegen 40,5–47,3
  tok/s (+34 %, Schritt 38–39 gegen 52–53 ms); Schritt 33k 37,4 gegen 52,7–52,9 ms; 184k 55,2–55,3 gegen 142,9–143,0 ms
  (2,6×); 250k 63,2 gegen 182,5 ms (2,9×, 41,5 gegen 14,2 tok/s); edit (1,9k) 119,0–119,2 gegen 117,3–117,4 tok/s;
  sehr kurzer Kontext (Prompt 33/45 Token) prosa 74,4–74,7 gegen 76,1–76,3, code 114,1–115,3 gegen 116,4–117,7 (−2 %,
  zwei Zusatzkernel; Schwelle nach Kontextlänge geht in FULL-Graphen nicht). Prefill gleich. Greedy 5/5 Boots 3/3,
  Qualität 8/8 wortgleich mit der Produktion. Produktion wartet auf Peuquis Okay.
  Mikrobench RTX 8000 (12/2 Köpfe, D 256, q 4): 2k 0,141 → 0,123 ms, 33k 1,530 → 0,390 (3,9×), 184k 8,248 → 1,272 (6,5×),
  250k 8,688 → 1,668 ms (5,2×), relative Abweichung ≤ 6,3·10⁻⁴.

**Nachtrag 16./17.10. nachts: Turing-Registerdeckel (delta_h) im Fork, A/B; Streuung über Boots; probabilistische Entwürfe;
27B-Lang-Kontext-Ursache (Produktion unverändert df0941355, AIfred von Peuqui gestoppt).**
- **Fork `fork-main-v2b` 9e81ffeb0 (gepusht)** = df0941355 + #1219 (50a699cb0, 80c82bde9, Code = Abnahme 3b60d0303) + Testreparatur
  + „[Perf][FLA] Let the delta_h autotuner lift the ptxas register cap“: `_delta_h_configs` je Config zusätzlich
  `maxnreg=255`, Autotuner wählt je Gerät; `create_chunk_kernels` nutzt die Modulliste statt einer Kopie; Test
  `tests/kernels/test_fla_delta_h_maxnreg.py` (V100 und RTX je 5 grün, GDN-Tests 41/3 grün, pre-commit + mypy grün).
  Ursache: ptxas (Triton 3.6) gibt `chunk_gated_delta_rule_fwd_kernel_h` auf sm_75 in allen 12 Configs nur 64 Register
  (2,9–8,7 KB Stack); Mikrobench RTX 8000 (27B-TP2-Formen, 2048 Token): 6,94 → 2,74 ms je Aufruf, bitgleich; `kkt` und
  `chunk_fwd_o` ohne Gewinn (beste Varianten lagern nicht aus). Volta nutzt für den GDN-Prefill TileLang, unberührt.
- **A/B** (`ab_maxnreg_2026-10-16.log`, Fork kalt/a/b gegen Produktion a/b, mit Lang-Kontext-Sonde), TTFT in s:
  27B 29k 38,5–38,7 gegen 41,2–41,4 (−6,5 %), 184k 378,8 gegen 395,6, 250k 592,7 gegen 615,5; Flash-Next PP4 29k
  11,5–11,9 gegen 12,5–12,6 (−7,5 %), 250k 140 gegen 152–155; TP2×PP2 29k 17,6–17,7 gegen 18,6–18,7 (−5,6 %), 250k
  253–281 gegen 291–295. Decode und Annahme überall gleich. 27B in allen 5 Boots wortgleich. PP4-184k streut mit
  PLE-Plattenstufe/Speicherdruck (prod-b 176 s bei 594k Major Faults, 4.749 memory.high-Treffer, gegen 94–110 s).
- **Streuung über Boots bei Flash-Next** (Gegenprobe `ctrl_chain_2026-10-16.log`): Produktionscode mit frischen Caches
  (`iso-1`, `iso-2`) weicht von der Referenz UND untereinander ab (Greedy 2/3, Qualität 4/8); TP2×PP2 `fm-a` ≠ `fm-b`,
  `fm-b` = `prod-a` = `prod-b`; Produktion mit altem Cache über 4 Boots stabil, Qualität hängt aber von der
  Anfragen-Vorgeschichte ab (base-a = base-b, beide ≠ A/B-Reihenfolge; Präfix-Cache?). Triton-Autotune WIDERLEGT:
  `vllm/env_override.py` setzt `TRITON_CACHE_AUTOTUNING=1`, `iso-2` tunte nicht und wich trotzdem ab. Kuanda je nach
  Variante bestanden (Coandă), verzettelt (Cartier-Bresson/Matisse) oder Schleife (Bédié bis 600 Token, Fork-PP4-Arm).
  Folge: Greedy-Abweichungen bei Flash-Next sind keine Regression; Abnahme über Tempo + gelesene Inhalte.
- **Probabilistische Entwürfe** (Flash-Next PP4, AIfreds Sampling temp 1,0 / top_k 40 / min_p 0,1,
  `sampled_accept_bench.py`, je 2 gezählte Boots): Akzeptanz Prosa 30,0 → 31,8 %, Englisch 42,9 → 46,1 %, Code
  77,2 → 76,9 %, Bearbeiten 99,9 → 99,9 %; tok/s Prosa +2,5 %, Englisch +2–4 %, Code −1,5–2 %, Bearbeiten −0,5–1 %.
  Grund: min_p 0,1 macht die Zielverteilung fast greedy-spitz; Entwurf wird nur mit Temperatur gezogen. Nicht umgestellt.
- **27B-Decode bei langem Kontext** (nsys `nsys/q27-longctx-1017/`, `nsys_attn_grid_report.py`): MTP-Verify (4
  Query-Token) läuft in FA2 mit Grid 1×11×12 — je Q-Kopf, nur 11 Splits, KV-Cache 6× gelesen: 1,16 ms (33k) → 8,60 ms
  (250k) je Aufruf, ≈ 137 ms je Schritt; der Drafter (1 Token) ist gepackt (1×62×2). FA2 packt GQA nur bei
  seqlen_q == 1. Fix-Idee: Verify in Kontext (gepackt, ohne Maske) + 4er-Schwanz (kausal) zerlegen, LSE-Merge.
- **RTX-Prefill-Hebel** (Profil `nsys/pp4-prefill-1015`): GDN auf V100 als TileLang-Kernel ~55 ms je Stufe, auf RTX als
  Triton-Kette ~830 ms (vor maxnreg) — FlashQLA-SM70 braucht 86.016 B Shared Memory, Turing max 65.536 B; QSA-Attention
  auf RTX 1,3–1,7× langsamer je Schicht; Skinny-MoE-Prefill +15 % je Schicht, Decode am Bandbreitenanschlag.
- Nebenbefunde: 1Cat-Repo ist Partial Clone (blob:none); ein `git log -S` lud Blobs nach, `gc` scheitert mit `bad tree
  object a9dcbd8f…` (Sperrdatei `.git/worktrees/1Cat-vLLM-fork-main/gc.log`) — `git fsck` steht aus. Test-Caches
  `vllm-isocache-1016`/`torchinductor-iso-1016` gelöscht.

**Nachtrag 16.10. vormittags: DSv4-Einbruch über 131.072 Token Kontext behoben (Produktion df0941355, Freigabe Peuqui).**
- **Anlass:** AIfred-Auftrag (Heizöl-Morgenbericht, Sub-Agent Codine) lief ab 04:51 bis zum Stopp ~08:05 mit einer
  DSv4-Anfrage: Prompt 84.477 Token (Codine hatte ein PNG als base64 nach stdout geschrieben, 92.881 Byte, weil die
  Sandbox `documents` nur lesend einhängt), dann 198.101 erzeugte Token ohne Ende, zuletzt 12 tok/s. Die Schrittzeit
  sprang genau beim Überschreiten von 131.072 Token von 80 auf 154 ms und stieg danach linear bis 250 ms (283k).
- **V1 gegen V2 bei langem Kontext** (`longctx_v1v2_2026-10-16.log`, je 2 Boots, Produktionsbaum 62b127eab,
  `longctx_decode_probe.py`): 32.668 Token 77,8/78,2 (V1) gegen 67,6/68,0 ms (V2); 178.479 Token 180,7/180,9 gegen
  175,1/174,8 ms; 287.077 Token 241,1/241,2 gegen 242,4/241,4 ms. Die Umstellung auf V2 war nicht die Ursache.
- **Kopiertest** (`copytest_probe.py`, 10.000 Zeichen base64 in `write_file`, Codines Sampling temperature 1.0, top_k
  40, min_p 0.1): V1 7/9 exakt, V2 7/9 exakt, alle 18 Läufe enden sauber mit 7.075 Token; Einzelfehler an Wackelstellen
  (V1 zweimal Stelle 8.264 „2“ statt „6“). Greedy je Arm exakt. Kein Hinweis auf einen V2-Sampling-Fehler.
- **Ursache** (nsys `nsys/ds-threshold-1016`, 124.029 gegen 140.029 Token; Diagnose-Boot mit Sperrgrund je Graph):
  über 131.072 Token läuft der Indexer statt cuBLAS-GEMM (~0,11 ms je Aufruf auf V100) den Triton-Kernel
  `_paged_index_logits_relu_kernel`, 1,27 ms auf V100 und 6,9 ms auf RTX 8000 (ptxas deckelt ihn auf sm_75 auf 64
  Register, 2,6 KB Auslagerung je Thread) — zusammen ~73 ms je Schritt. Zwei Sperren: (a) die automatischen
  Compressed-Index-Buckets endeten bei 131.072, darüber spielt der volle Graph und der Indexer bleibt absichtlich
  paged; (b) unser `VLLM_SM70_INDEXER_PREFILL_TILE_MB=64` (seit 11.09. gegen Prefill-OOM auf den V100) begrenzt auch
  den Dekodier-Workspace (Schlüssel + [Zeilen×Köpfe, Schlüssel]-FP32-Scores): bei 64 MiB nur bis 32.768 Schlüssel.
  Fehlversuche: Buckets 262144/307200 allein ohne Wirkung (174,0 / 243,1 ms); Budget 512 MiB → OOM im Prefill (GPU 1).
- **Fix im Fork** (`fork-main-v2b`, gepusht): 48825d5c0 Score-Kacheln im cuBLAS-Dekodierpfad (Schlüssel bleiben ganz,
  Scores in Kacheln, die ins Budget passen; passt eine Kachel, unverändert), df0941355 letzter automatischer Bucket bei
  der maximalen Modelllänge; a3ae1faf3 pre-commit für DSpark-V2. Tests V100 und RTX: 153 grün (Indexer, Dispatcher,
  MRV2-Buckets, Long-Attention, DSv4-Routen); 3 rot auch auf der alten Produktion (CUDA-Graph-Wrapper-Attrappe,
  `'<' not supported between float and MagicMock`) → reparieren.
- **A/B Fix gegen Produktion** (`longctx_fix_2026-10-16.log`, Fix kalt/a/b gegen Produktion v2-a/v2-b/c, ms je Schritt):
  32.668 Token 67,9/68,2/68,1 gegen 67,6/68,0/67,6; 178.479 Token 87,3/86,7/87,2 gegen 175,1/174,8/175,4 (−50 %,
  38–43 statt 19–20 tok/s); 287.077 Token 93,1/93,1/93,5 gegen 242,4/241,4/241,9 (−61 %, 33–34 statt 13 tok/s).
  Leistung beim Dekodieren (`gpu_power_fix_2026-10-16.csv`): V100 +8–10 W, RTX gleich, je Token ~⅓ der Energie.
  Antworten händisch gelesen: gleichwertig. Greedy bei langem Kontext ist über Boots in ALLEN Armen nicht wortgleich
  (Produktion gegen Produktion trennt sich nach 0–334 Zeichen, V1 ebenso) — bestehende Eigenschaft, eigene Ursache.
- **Produktion seit 16.10. ~11:40 = df0941355** (`prod-fork-main` per `reset --keep`, reines Python, keine
  Config-Änderung; Buckets kommen automatisch bis 307.200). Archiv-Tag `archive-prod-fork-main-2026-10-16b` (62b127eab).
- **Kontrolle aller Produktionsmodelle** (`prodcheck_fix_2026-10-16.log`, prodonce): DSv4 K=5 Greedy 3/3 identisch,
  prosa 48,3–48,4 / code 73,5–73,6 / edit 80,7–81,0 tok/s, Prefill 35,7k 15,3 s, Schritt 35,7k 70–74 ms, 8/8 Fragen
  richtig (Kuanda zurückgewiesen); Flash-Next PP4 Greedy 3/3 (Compile-Cache 53047dc8ec wie nachts), Prefill 29k
  12,5–12,9 s, Schritt 62–64 ms, edit 92,7 tok/s; 27B Greedy 3/3, prosa 75,8–76,0 / code 116,3–117,5 / edit
  117,2–117,3 tok/s, Prefill 29k 41,2–41,4 s; DSv4-Coding K=7 (Lang-Kontext-Sonde) 32.668 / 178.479 / 287.077 Token:
  74,5 / 97,1 / 103,6 ms je Schritt (32,4 tok/s bei 287k). Flash-Next TP2×PP2: Tempo wie nachts (Prefill 29k 18,7 s,
  Schritt 54–58 ms, edit 109,3–109,7 tok/s), Fragen richtig, aber Greedy 1/3 gegen die Referenz von 02:10 bei
  GLEICHEM Compile-Cache (31fd415d80); Abweichungen sind Formulierungsvarianten (Zeichen 377 und 252) — der Fix
  berührt diesen Pfad nicht (leere Bucket-Liste, kein Indexer). Geklärt: Die Referenz von 02:10 stammt aus dem
  Kaltkompilier-Boot („Compiling a graph … Cache the graph“), die heutigen Boots laden aus dem Cache; zwei davon
  (11:57, 12:26) sind untereinander 3/3 wortgleich → `REF_TP2` auf `fm2-pc16c-tp2-prodneu-115756.greedy.json`
  (Backup `greedy_refs.sh.vor-2026-10-16b`). Tag `verified-2026-10-16-longctx-indexer` (df0941355), gepusht.
- **Ausreißer Host-Allreduce:** ein TP2×PP2-Boot um 12:23 brach beim Start ab, `host_reduce_open` →
  `cudaHostRegister` „invalid argument“ (`csrc/host_reduce.cu` `open_channel`); erster Fall seit 06.10., der
  nächste Boot lief sauber. Zurückgeblieben: `/dev/shm/vllm_host_reduce_84bdd8…` (Rang 0 starb vor dem unlink) und
  ein verwaistes `psm_de80f162` (160 MiB, 11:55) — beide ohne Halter. Beobachten; bei Wiederholung Ursache suchen.
- **Nebenbefund Turing:** 31 von 171 Triton-Kernelvarianten für sm_75 lagern Register aus (64-Register-Deckel bei
  `.reqntid`), am stärksten die GDN-Prefill-Kernel (bis 12 KB Stack) → später, Gedächtnis
  `project_turing_triton_register_cap`.

**Nachtrag 16.10. nachts: DSv4 + DSpark auf V2 in Produktion (+11–12 %); P2P-Fix #1219 fehlerhaft (Entwurf); 27B-V2 auf V100 nur mit Workaround.**
- **DSpark auf V2** (Fork-Branch `v2-dspark`, gepusht; Stand 5c04f68c9 = baaa5a687 + 6 Commits): Port des
  Upstream-MRV2-`DSparkSpeculator` auf 1Cats V2-DFlash (Anker-Modus, Markov-Schleife im Entwurfsgraphen, Kontext-Slots
  je Cache-Schicht, eigener Embedding-Vertrag unter PP wie V1, Puffer in Entwurfsbreite statt hc_mult-breit,
  `_speculator_hidden_states` statt zweier ungeprüfter `get_mtp_target_hidden_states`-Stellen) plus
  **Context-Buckets für Compressed-Index-Decode-Graphen in V2** (wie V1-Dispatcher: (2048, 4096, 16384, 65536, 131072),
  Capture-Metadaten auf den Bucket begrenzt, kleinster passender Bucket beim Abspielen). Ohne Buckets war V2 bei 35,7k
  Kontext 91–92 statt 75 ms je Schritt (Graph auf volle Modelllänge eingefangen).
- **A/B DSv4 V2 gegen V1** (`dsv4_v2dspark_ab_2026-10-16.log`, V2 kalt + V1/V2/V1/V2, Greedy 5/5 Boots 3/3 identisch,
  Qualität händisch richtig und zwischen den Armen tokengleich): prosa 48,2–48,3 gegen 42,9–43,0 tok/s (+12 %), code
  73,5–73,6 gegen 65,7–65,8 (+12 %), edit 80,5–81,0 gegen 72,6–72,8 (+11 %), Schritt kurz 63 / 65 / 70 statt
  70 / 73 / 78 ms, bei 35,7k 69–72 statt 75 ms, Prefill 35,7k 15,2–15,3 statt 15,3–15,6 s, Annahme identisch.
  Die ~8 ms je Schritt entsprechen der ungraphten Entwurfs-/Sampling-Arbeit aus dem V1-Profil.
- **Produktion seit 16.10. ~02:10 = `fork-main-v2b` 62b127eab** (baaa5a687 + DSpark auf V2 + Context-Buckets, OHNE
  P2P-Fix). `prod-fork-main` per `reset --keep`; Archiv-Tag `archive-prod-fork-main-2026-10-16` (baaa5a687), Tag
  `verified-2026-10-16-v2-dspark` (62b127eab), beide gepusht. llama-swap: DSv4-Eintrag (K=5) mit
  `VLLM_USE_V2_MODEL_RUNNER=1` und `cudagraph_capture_sizes` [5,6]; Backup `config.yaml.vor-dsv4-v2-2026-10-16`.
  **Coding-Eintrag (K=7) seit 16.10. ~03:10 ebenfalls auf V2** (`cudagraph_capture_sizes` [7,8], Backup
  `config.yaml.vor-dsv4k7-v2-2026-10-16`). A/B K=7 (`dsv4k7_v2_ab_2026-10-16.log`, V2 kalt + V1/V2/V1/V2, Greedy in allen
  5 Boots untereinander wortgleich): prosa 47,1–47,2 gegen 42,1 tok/s (+12 %), code 70,3–70,4 gegen 63,0–63,2 (+11 %),
  edit 85,5–87,3 gegen 77,9–78,8 (+10 %), Schritt 68 / 71 / 77 statt 76 / 79 / 85 ms, bei 35,7k 76–79 statt 81–82 ms,
  Annahme identisch. Produktionseintrag einmal angebootet (Compile-Cache warm, 200 Token in 3,2 s).
- **Kontrolle aller Produktionsmodelle** (`prodcheck_v2_2026-10-16.log`, `prodcheck_v2b_2026-10-16.log`): DSv4 wie A/B
  (Greedy 3/3); 27B unverändert (prosa 76,4, code 118,1, edit 117,6 tok/s); Flash-Next PP4 Prefill 29k 12,5–12,9 s,
  Schritt 62–63 ms, edit 92,5–92,8 tok/s; TP2×PP2 Prefill 18,7 s, Schritt 55–56 ms, edit 109,6–109,7 tok/s — Tempo wie
  bisher. Flash-Next-Greedy 1/3 gegen alte Referenz: neuer Compile-Cache-Schlüssel (0c03f174b7 → 53047dc8ec), zwei Boots
  des neuen Stands untereinander 3/3 wortgleich, Abweichungen sind Formulierungsvarianten (händisch gelesen);
  `greedy_refs.sh` für PP4/TP2 erneuert (Backup `.vor-2026-10-16`). Qualität händisch: gleichwertig zu vorher.
- **P2P-Fix (#1219) aus der Produktion genommen:** mit ihm hing Flash-Next TP2×PP2 beim Start. `gpu_p2p_access_check`
  erzeugt den Cache nur auf Welt-`local_rank 0` und wartet an einer Welt-Barriere; bei gemischter PP erreichen nur die
  SM70-TP-Ränge die erzwungene Prüfung → Deadlock. Zweiter Fehler: `_can_p2p` nutzt den Gruppenrang als Geräteindex.
  #1219 auf Entwurf gesetzt, Kommentar live (`comment-1219-draft.txt`). Umbau: Prüfung innerhalb der TP-Gruppe auf
  deren Geräten, Ergebnis über die Gruppe abstimmen. Branch `fork-main-v2` (mit dem fehlerhaften Fix) nicht verwenden.
- **#1219 gesendet** (P2P vor SM70-Top1-Kollektiven prüfen, wenn Custom-Allreduce aus ist): Treiber meldet P2P für das
  V100-Paar, vLLMs echter IPC-Test nicht; ohne Fix hängt 27B TP2 auf 2× V100 bei der ersten Greedy-Anfrage (V1) bzw.
  schon beim Start (V2). Fix im Fork (4626d1db6), Betriebstest: kein Hänger, Greedy 3/3, Tempo wie mit Workaround.
- 27B TP2 auf 2× V100: V1 mit Fix/Workaround prosa 55,0 / code 85,3 / edit 84,2 tok/s; **V2 auf V100 OOM** beim
  29k-Prefill (V2-KV-Pool 544.923 statt 450.918 Token bei util 0,98; auf RTX +6 %, dort Bildtest 1/4/12 Bilder in
  Maximalgröße bestanden). Produktion (RTX) nicht betroffen. RTX-Backend-Pin `attention_backend FLASH_ATTN` im
  27B-Eintrag ist auf SM70 ungültig.
- Nebenbefund: TTS-Suite legt Qwen3-TTS jetzt auf die GPU mit dem meisten freien Speicher (23:16 GPU 0) — kollidiert
  mit allen vLLM-Einträgen (GPU 0). Nicht geändert, an Peuqui gemeldet.
- Offen: veraltete Attrappen in `tests/v1/spec_decode/test_dflash_mrv2_config.py` (4 rot, auch auf main).

**Nachtrag 15.10. abends: Richtungsentscheid V2-Runner; 27B produktiv auf V2 (Freigabe Peuqui).**
- **Regel (Peuqui):** neue Arbeit nur noch für den V2-Runner (`vllm/v1/worker/gpu/`); V1 nur Fehlerpflege, solange
  DSv4/DSpark ihn braucht. sync-PP gestrichen: bei uns strukturell nie schneller (Prefill 3×, Decode gleich); #852s
  +55 % ist ein Host-Problem jenes Zwei-Sockel-Aufbaus (async-Ausgabethread, 53–79k Kontextwechsel/s, NUMA).
- **DSv4-Decode-Profil (V1, 37,7k Kontext, `nsys/ds-decode-long-1015/`):** Schritt 81,8 ms (kurz 73,4 ms), Kernel
  71,5 ms, Umkehrzeit zwischen Schritten 0,1 ms. Stufen seriell 17,2 / 12,2 / 12,2 / 11,8 / 24,4 ms. Größter Posten
  MoE `skinny_nvfp4_moe_qpn` 22,1 ms/Schritt, FP8-Linears 8,5 ms, lm_head (cuBLAS `Kernel2`, 2× je 1,78 ms ≈ 89 % der
  RTX-Bandbreite). **Hebel:** letzte Stufe startet lm_head/Sampling/Rejection/DSpark-Entwurf ohne CUDA-Graph,
  ~190 Einzelstarts, 6,4 ms Lücken je Schritt (+2,6 ms auf Stufe 0) — V1 fasst die Kontext-KV-Vorberechnung
  absichtlich nicht in Graphen. Upstream-vLLM hat einen DSpark-Spekulator für V2
  (`vllm/v1/worker/gpu/spec_decode/dspark/`, „FULL graphs cover the whole draft step“, gepflegt bis 12.10.).
  Werkzeug: `tools/nsys_step_anatomy.py --step-kernel _prepare_uniform_decode_kernel --top N`.
- **MoE-Decode ausgereizt** (`scripts/mxfp4_moe_qpn_roofline.py --distinct`, echte DSv4-Schicht, 6 Token):
  pro Experte V100 754 GB/s von 866 GB/s Lesebandbreite (87 %), RTX 613 von 606 GB/s (Anschlag); Festanteil
  37/45 µs je Schicht. Kein Hebel über ~2 %.
- **DSv4 auf V2 ohne Spekulation** (`VLLM_USE_V2_MODEL_RUNNER=1`, cudagraph [1], `dsv4_v2nospec_2026-10-15.log`):
  bootet PP5 fehlerfrei, Prefill 35,7k 15,2–15,3 s (Produktion 15,3–15,6), Decode 21,5 tok/s, Qualität 8/8
  händisch richtig (Kuanda zurückgewiesen). Für DSv4 fehlt unter V2 nur der DSpark-Spekulator → nächster Schritt.
- **27B auf V2** (`q27v2_ab_2026-10-15.log`, RTX-Paar, baaa5a687, V2 kalt + V1/V2/V1/V2): prosa 73,2–73,8 →
  74,8–76,3 tok/s, code 113,1–114,0 → 115,9–117,9, edit 113,8–114,0 → 116,8–117,5 (~+3 %), Schritt 29k 53 → 52 ms,
  Prefill gleich (41,2–41,7 s). Greedy 5/5 Boots 3/3 identisch, Annahme und Qualität wortgleich, Host-Allreduce
  auf beiden aktiv. V2 kann `thinking_token_budget` nicht (AIfred nutzt es nicht). llama-swap: Zeile
  `VLLM_USE_V2_MODEL_RUNNER=1` im 27B-Eintrag, Backup `config.yaml.vor-q27-v2-2026-10-15`. Kontrolle des
  Produktionseintrags 21:00 (`q27v2_prodonce_2026-10-15.log`): V2 im Journal, Greedy 3/3 identisch, prosa
  75,5–75,8, code 116,2–117,1, edit 116,7 tok/s. Offen: Gegentest auf zwei V100, dann Decode-Profil 27B/V2 auf RTX.

**Nachtrag 15.10. nachmittags: PR-Runde (Freigabe Peuqui: auch Zurückgehaltenes anbieten, vorher prüfen).**
- #1214 um die Testreparatur erweitert (Titel „Repair stale fakes in PLE offload and SM70 decode-graph tests“).
- #1216 Host-Allreduce (`pr-sm70-host-reduce` 130ff00e6, Kernel nach mzen17/skinny_ar.cu, MIT, Co-authored-by).
  Beleg `prproof_2026-10-15.log`: 27B TP2 aus 37 ms / 66,3 tok/s → an 33 ms / 73,8 tok/s (prosa), code/edit
  102,5 → 113,9 tok/s, Schritt 29k 56–57 → 53 ms, Greedy überall identisch; Test auf RTX-, V100- und Mischpaar.
- #1217 PLE-Überlappen (`pr-ple-prefill-overlap` 71235a35a, baut auf #1214), Zahlen aus earlyple/earlyparts/part1110off.
- Nicht gesendet: PLE-Plattenstufe (Zeilen-Cache + Seitenfreigabe) — `prproof` zeigt an/aus ohne Unterschied
  (12,5–12,6 s, 61–63 ms, ~750–830 MiB gelesen), kein Speicherdruck mehr; FLA-Gerätewahl — auf V100+RTX nicht
  belegbar (beide unter 100 KiB), check_shared_mem wird beim Import ausgewertet; nur gebündelt anbieten.
- Offen: Entwurfsvokabular-Backport (vllm#59740 upstream offen; #922 betrifft nur DFlash2), sync-PP (MTP-Prüfung läuft).

**Nachtrag 15.10. mittags: Produktion = ple-prefill-overlap-v2 baaa5a687, PP4 11,10,15,12 mit PLE-Überlappen (Freigabe Peuqui).**
`prod-fork-main` per `reset --keep` auf baaa5a687 (reiner Python-Stand, Build-Produkte unverändert); Tags
`archive-prod-fork-main-2026-10-15b` (aa7087485) und `verified-2026-10-15-ple-overlap`. llama-swap: 4 PP4-Einträge auf
`VLLM_PP_LAYER_PARTITION=11,10,15,12` und `"ple_prefill_early_request":true` in `--kernel-config` (Backup
`config.yaml.vor-pp4-11101512-earlyple-2026-10-15`). Kontrolle `prodcheck2_2026-10-15.log`: PP4 kalter 29k-Prefill
12,5–12,8 s (vorher 13,1–14,1), Schritt 62–64 ms, KV 423.362; DSv4 15,3–15,6 s / 75 ms, Greedy 3/3; TP2×PP2 18,7 s /
55 ms; 27B 41,4–41,7 s / 53 ms, Greedy 3/3. PP4-Referenz in `greedy_refs.sh` erneuert. Korrektur: Stufenreihenfolge ist
`CUDA_VISIBLE_DEVICES=0,2,1,3`, Stufe 1 = RTX 8000, Stufe 2 = V100 (32 GiB).

**Nachtrag 15.10. vormittags: PP4-Aufteilungs-Sweep Flash-Next (Produktion unverändert 11,11,14,12).**
Logs `partsweep_2026-10-15.log`, `partsweep2_…`, `partsweep3_…` (je Variante Kaltstart ungezählt + Messlauf, Basis
vorher und nachher). Kalter 29k-Prefill (Prompts 2–4, s) / Schritt 29k (ms) / KV-Pool (Token):
- 11,11,14,12 (Produktion, 2×): 13,1–14,1 / 61–63 / 446.955
- 10,10,16,12: 12,5 / 62 / 281.061 (Prefill −5 %, KV −37 %, voller Kontext 262.144 passt noch)
- 9,11,16,12: 13,1–13,2 / 61–63 / 281.061 (Stufe 1 bremst)
- 10,11,15,12: 13,1–13,7 / 61–63 / 436.456
- 10,10,15,13: Stufe 3 OOM (V100 32 GiB mit lm_head + MTP verträgt keine 13 Schichten); 9,10,17,12: kein voller
  Kontext mehr (KV < 262.144).
Nicht umgestellt: Erst das PLE-Überlappen (Branch `ple-prefill-overlap`, `docs/entwurf-ple-prefill-overlap-2026-10-15.md`)
messen; danach verschiebt sich die beste Aufteilung (Stufe 0 ohne 0,65 s PLE-Warten).

PLE-Überlappen gemessen (Branch `ple-prefill-overlap` fb0d4eced, Feld `kernel_config.ple_prefill_early_request`, Logs
`earlyple_2026-10-15.log`, `earlyparts_…`, `part1110off_…`, Profil `nsys/pp4-prefill-earlyon/`): Der frühe Pfad greift
(NVTX `wait_previous_request`/`write_cpu_inputs` statt `wait_d2h`), die PLE-Lücke vor `_dequantize_ple_fp8_bytes_kernel`
verschwindet ab dem zweiten Häppchen, Greedy mit/ohne identisch. Danach bremst Stufe 1 (V100, durchgehend belegt).
Kalter 29k-Prefill Prompt 2 / 3 / 4 (s): 11,11,14,12 aus 14,1/13,1/13,2, an 13,5/13,1/13,2; 11,10,15,12 aus
14,0/12,5/12,6, an 12,9/12,5/12,5–12,6 (KV 423.362); 12,10,14,12 an 13,7–14,1 (Stufe 0 zu voll, KV 460.778). Das
Überlappen hilft beim ersten kalten Prompt (PLE-Zeilen von der Platte), die Aufteilung 11,10,15,12 im eingeschwungenen
Prefill (−4 %); Decode gleich.
Testreparatur (15.10. vormittags): 20 weitere rote Tests auf main 6f3557c97 (veraltete Attrappen: capture_context aus
629063e7d, `module.envs` statt `ple_policy`, fehlende `kernel_config`/`fast_lane`) in `pr-test-repairs-1015` 32ab30d10
und `fork-main-1013` 0882ddf44 repariert (4 Dateien 125/125 grün, beide GPU-Reihenfolgen; main 20 rot). Achtung beim
Testen: mit nur einer sichtbaren Karte (`CUDA_VISIBLE_DEVICES=1`) scheitern zwei Offload-Distributed-Tests künstlich
(DP-Rang 1 simuliert). Überlappen jetzt auf `ple-prefill-overlap-v2` baaa5a687 (Rebase, Code = fb0d4eced). Vorschlag:
als zweiten Commit in #1214 aufnehmen (lokal vorbereitet: Branch-Kopf 684a4ed95, Text `08-…/body-ple-tests-v2.md`),
wartet auf Peuquis Freigabe. Profil der Produktion vor dem
Sweep: `nsys/pp4-prefill-1015/` (PLE-Lücke 107,8 ms je Häppchen, `wait_d2h` 276 ms, unverändert seit 11.10.).

**Nachtrag 15.10. früh: Produktion = fork-main-1013 aa7087485 (1Cat main 6f3557c97 + unsere Commits + GDN-Fix).**

1Cat main kam von be3722bc0 auf 6f3557c97 (104 Commits, im Kern Merge #1203: Flash-Next-16-GB-Profil, Expert-Cache,
QSA-Host-Historie, HCX, PLE-Fast-Lane und Draft-Prefetch, GGUF). Unsere 16 Commits per Cherry-Pick auf `fork-main-1013`
(Konflikte nur `kernel.py`, beide Felder behalten, und die generierte Architektur-Referenz; `range-diff` sonst identisch,
Diff-Umfang 36 Dateien +2204/−152 wie vorher). Nativer Bau inkrementell (`build-fork-main-1013.log`, 23:24–23:29).

- **Upstream-Fehler behoben (aa7087485):** 011a8ce1e ruft im Prefill (`num_tokens > 64`) `RMSNormGated.forward_cuda`
  direkt auf; ohne opake Ausgabeprojektion (Standard) tract Dynamo dabei `torch.accelerator.device_index` aus dem
  FLA-Guard → jeder Flash-Next-/GDN-Boot bricht im Profillauf ab. Direkter Weg jetzt nur außerhalb des Tracings;
  Test `tests/kernels/test_gdn_prefill_norm_trace.py` (ohne Fix rot mit genau diesem Fehler, V100 und RTX).
- **Testreparatur (9fad9aaa0, nur im Fork-Branch, nicht in Produktion):** vier rote Tests in `test_ple.py` (schon auf
  be3722bc0): Env-Attribut statt Umgebung, fehlendes `layer_name`.
- **Abnahme** (`ab_fm1013_2026-10-14.log` DSv4, `ab_fm1013b_2026-10-15.log` PP4/TP2/27B, `ab_fm1013c_…` PP4 ohne
  Draft-Prefetch, `ab_oldnew_2026-10-15.log` PP4 alt gegen neu, `prodcheck_2026-10-15.log` Produktionseinträge):
  DSv4 Greedy 3/3 identisch, Tempo gleich (prosa 42,9–43,0 tok/s, der −0,7-%-Rest vom 11.10. ist weg). TP2×PP2 und 27B
  gleich, 27B Greedy 5/5 identisch. PP4 bei 29k Kontext: Median 63 (neu) gegen 62 ms (alt) je Schritt; derselbe alte
  Stand lag in einer früheren Serie derselben Nacht bei 61,1 ms → im Rahmen der Streuung, nsys (`nsys/pp4-fm1013`, echte
  Schrittgrenzen über `_combine_sampled_and_draft_tokens_kernel`) zeigt identische GPU-Arbeit je Schritt. Rest-Verdacht
  ~1 % PP4 langer Kontext bei der nächsten Messreihe mitmessen. Qualitätsfragen händisch gelesen, bestanden.
- **Messfehler aufgedeckt:** fm-Einträge (PYTHONPATH auf Bau-Worktree) luden seit 05.10. ein veraltetes, ungetracktes
  `flash_attn_v100/` im Worktree-Wurzelverzeichnis (Python mit Env-Policies und .so vom 05.10.); die Produktion lädt
  `flash-attention-v100/flash_attn_v100`. Jetzt Symlinks auf die getrackten Dateien (Bau-Worktree und
  `1Cat-vLLM-oldprod`), alte Kopien unter `~/.cache/stale-flash_attn_v100-py-2026-10-15/`. Betrifft auch die Abnahme
  vom 11.10. (fm-Arme); die Produktionsläufe waren richtig.
- **Werkzeug-Falle:** `tools/nsys_step_anatomy.py` schneidet Schritte an Blöcken ≥ 4 ms auf Gerät 0 und zählte bei PP4
  60 statt 44 Schritte — für PP4-Decode an `_combine_sampled_and_draft_tokens_kernel` schneiden.
- Umstellung 03:40: Tags `archive-prod-fork-main-2026-10-15` (2991fbfdc) und `verified-2026-10-15-forkmain1013`
  gepusht, `prod-fork-main` per `reset --keep` auf aa7087485, 60 Build-Produkte rsync + cmp 60/60, Backup der alten
  unter `~/.cache/prod-build-backup-2026-10-15/` (mit `FILELIST.txt`), llama-swap unverändert. Neue Greedy-Referenzen in
  `greedy_refs.sh` (Backup `.vor-2026-10-15`). Alter Stand zum Vergleichen: Worktree `1Cat-vLLM-oldprod` (detached
  2991fbfdc + gesicherte Build-Produkte).
- Unsere PRs: #715, #1183, #1187 weiter offen, konfliktfrei auf 6f3557c97. Neu gesendet 15.10. (Freigabe Peuqui):
  #1213 `pr-gdn-traced-prefill-norm` bdaa680b1, #1214 `pr-ple-test-policy-env` 0ec27825d; Sendefassungen
  `upstream-contrib/08-1cat-prs-2026-10-15/body-*.md`, Live-Text = Entwurf geprüft.

**Nachtrag 11.10. nachts: Oktober-Plan 3 (adaptive Prüflänge) für DSv4 nicht lohnend; sync-PP-Schutz korrigiert.**

1Cat kürzt die Prüflänge nur über `dspark_confidence_threshold`, und das verlangt `--no-async-scheduling`. Upstream
#52228 bringt einen Schätzer für Drafter ohne Konfidenzkopf; 1Cat hat ihn nicht.

Absturz: Mit Schwelle brachen alle Stufen ab 1 mit `assert total_num_scheduled_tokens > 0` ab
(`dsv4_av_2026-10-11.log`). Ursache war unser sync-PP-Schutz 80355b854, der eine Anfrage nur zurückhielt, solange sie
Entwürfe hatte. Liefert der Konfidenzschnitt keine Entwürfe, plante der Scheduler −3 Token. Korrektur 7d5483a6e
(`fork-sync-pp-confidence`, Worktree `1Cat-vLLM-ppisend`) hält jede Anfrage im Decode zurück, solange ihr Schritt
unterwegs ist (`num_computed_tokens >= num_tokens`); Prefill-Häppchen verzahnen weiter. Neuer Scheduler-Test
reproduziert −3. `tests/v1/core` 637 grün, 1 rot (`test_abort_request_when_structured_output_fsm_cannot_advance`, auch
auf 1Cat main rot).

Messung je ein Boot (`dsv4_av_2026-10-11.log` async, `dsv4_av2_2026-10-11.log` mit Korrektur):

| DSv4 PP5 | Prosa / Code / Edit (tok/s, mehr ist besser) | Schritt Prosa (ms, weniger ist besser) | erstes Token 11,9k-Prompt (s, weniger ist besser) |
|---|---|---|---|
| async (Produktion) | 42,9–43,0 / 65,7–65,8 / 72,4–72,9 | 70 | 5,2–5,4 |
| sync | 41,7 / 63,8–63,9 / 69,9–70,0 | 72 | 19,1–19,2 |
| sync, Schwelle 0,3 | 36,1–36,8 / 62,9 / 62,9–65,5 | 82–83 | 19,1–19,2 |
| sync, Schwelle 0,6 | 25,6–29,7 / 55,5–56,9 / 49,3–68,8 | 109–126 | 19,0–19,2 |

Die Schwelle senkt die Annahme pro Runde kaum (Prosa 3,02 → 3,01/2,92), macht aber jeden Schritt teurer.
Wechselnde Prüflängen kosten auf SM70 mehr, als die gesparten Positionen bringen. Bei 0,6 war 1 von 3 Greedy-Texten
anders. sync-Prefill unter PP ist 3,6-mal langsamer (die Häppchen verzahnen nicht). Ergebnis: nicht weiterverfolgen,
auch kein Port für Flash-Next.

**Nachtrag 11.10. spätabends: PP4-Prefill Flash-Next — PLE-Abruf auf Stufe 0 nicht überlappt (nur Befund, kein Umbau).**
nsys-Profil der Produktion (`profile_prefill_nsys.sh`, Log `profile_pp4_fmn_2026-10-11.log`, `nsys/pp4-fmn/`, 9697 Token in
5,66 s), ausgewertet mit `tools/nsys_stage_overlap.py` (NCCL-Kernel herausgerechnet, sie warten aktiv):
- Die Stufen überlappen (2–4 Karten gleichzeitig 73 % der Zeit), die Pipeline taktet alle ~650 ms ein Häppchen ein.
- Je Häppchen rechnet GPU 1 600–620 ms, GPU 0 547 ms und GPU 2/3 ~470/~450 ms.
- GPU 0 wartet vor jedem Häppchen ~108 ms auf die PLE-Zeilen. Der V2-Runner kopiert die Token-IDs im Modell-Stream zurück
  (`ple_offload.wait_d2h` ~280 ms bis zum Ende des vorigen Häppchens), erst dann geht `send_request` an den Plattenleser.
- Der Worker sammelt eine Schicht erst nach `wait_reset`, also nach dem Forward des vorigen Häppchens. Bei „mapped“
  sammelt er direkt in den Puffer, aus dem die GPU liest.

Das Profil vom 06.10. (alte Aufteilung) hatte ~810 ms Takt bei ~160 ms PLE-Lücke.

Hebel: Prefill-Anfragen mit CPU-bekannten Prompt-Token sofort senden, Eingaben im Worker übernehmen und dann freigeben,
vorab in einen zweiten Puffer sammeln. Erwartung nur bis zum Takt von GPU 1, also ~5–7 % Prefill bei langen Prompts,
mit neuer Aufteilung vielleicht ~10 %. Nicht umgesetzt; nebenläufiger Umbau an Connector, Worker und Runner. Upstream
#49274 (nicht-blockierende PP-Metadaten, Oktober-Plan 7) bringt hier wenig: Upstream maß mit zwei gleichzeitigen
Anfragen, unser Decode sendet schon metadatenfrei.

**Nachtrag 11.10. abends: Produktion = fork-main-next 2991fbfdc (Freigabe Peuqui, prosa-Rest akzeptiert).**
fork-main-next = 1Cat main be3722bc0 (~570 Upstream-Commits seit 2164365ab) + unsere 12 Commits (PLE-Plattenstufe,
Zeilen-Cache, hc_head fp16, Entwurfsvokabular, FLA pro Gerät, sync-PP-Fix, Host-Allreduce, FP8-Tuning aus, Doku) + drei
Korrekturen an 1Cats Policy-Migration: (1) `eager_break_during_capture` las die Breakable-Graph-Policy beim Import
(#1137) → DSpark-Annahme 1,0 statt 3,0, ~14 statt ~40 tok/s, auf main be3722bc0 auch andere Greedy-Ausgabe; (2) der
Spec-Target-Profile-Scope baute pro Schritt zweimal eine `RuntimeTraceConfig` (≈2 ms/Schritt auf PP0); (3) der
DSpark-Drafter baute pro Schicht und Schritt eine `Sm70SparseConfig` (≈0,4 ms/Schritt). Gefunden per Bisect
(`bisect_dspark_2026-10-11.log`), Worker-Env-Vergleich, nsys-Lückenanalyse (`tools/nsys_gap_diff.py`) und py-spy
(`tools/pyspy_raw_diff.py`). Abnahme (A/B/A/B gegen ee5813de2, `ab_fmnext_2026-10-11.log`, `ab_fmnext_ds5_2026-10-11.log`):
Flash-Next PP4 und TP2×PP2 sowie 27B in Tempo und Qualität gleich (27B bitgleich, Flash-Next-Abweichungen händisch
gelesen); DSv4 zeichengleich 8/8, Greedy 3/3, Tempo gleich bis auf prosa −0,7 % (42,5–42,7 vs. 42,9–43,0 tok/s) —
Peuqui: vorerst akzeptiert, bei der nächsten Messreihe mitmessen. Umstellung: Tags `archive-prod-fork-main-2026-10-11`
(ee5813de2) und `verified-2026-10-11-forkmainnext` gepusht, `prod-fork-main` auf 2991fbfdc, 67 Build-Produkte aus
`1Cat-vLLM-fork-main` per rsync (cmp 67/67 gleich), llama-swap-Einträge unverändert (hatten schon die Abnahmeform),
Kontroll-Boot DSv4 Greedy 3/3 identisch. Greedy-Referenzen in `greedy_refs.sh` erneuert (Backup `.vor-2026-10-11`).
PR an 1Cat in Vorbereitung: `pr-dspark-policy-regressions` (drei Commits auf be3722bc0, Entwurf
`upstream-contrib/07-1cat-prs-2026-10-11/`).

**Nachtrag 06.10. mittags: Produktion = fork-main ee5813de2 mit PP4-Aufteilung 11,11,14,12 (Freigabe Peuqui).**
fork-main = 65a3bf176 + Host-Allreduce (mzen17, `kernel_config.sm70_host_reduce`, Standard an) + PLE-Policy-Fix +
Warmup folgt `sm70_fp8.small_shape_tuning` + Test-Reparaturen; Fork-Tests V100 1390 / RTX 1301 grün. Abnahme
`ab_acc_2026-10-06.log` (A/B/A/B gegen 65a3bf176, weniger ist besser): 27B TP2 Prefill 41,4 s gleich, Schritt kurz
33–34 statt 37 ms, lang 53–54 statt 56–57; Flash-Next TP2 Prefill 18,7–18,8 gleich, kurz 45–47 statt 47–48;
PP4 Prefill 13,1–13,3 statt 13,8–14,0 s, Decode gleich; DSv4 (`ab_accds_2026-10-06.log`) Greedy 3/3, 15,5 s /
75–76 / 70–73 / 78 ms. Qualität von Hand gelesen; 27B zeichengleich mit Prod, Flash-Next in seiner bekannten Streuung.
Smoke der Produktionseinträge `prod_smoke_2026-10-06.log`: 27B 3/3, PP4 2/3. Tag `verified-2026-10-06-forkmain-hostreduce`,
Config-Backup `config.yaml.vor-prod-ee5813de2-2026-10-06`, Referenzen in `greedy_refs.sh`.
**sync-PP mit MTP noch fehlerhaft:** Flash-Next PP4 `--no-async-scheduling` (`ab_syncpp4_2026-10-06.log`) läuft, aber
direkt nach dem Prefill landet ein falsches Token in der Ausgabe („EinEin…“, „Umpython…“); DSv4/DSpark sauber.
sync-PR deshalb zurückgehalten. PRs #1004/#1005/#1006 an 1Cat gesendet (`upstream-contrib/06-1cat-prs-2026-10-06/`).

**Nachtrag 06.10. vormittags: 27B PP2 gegen TP2 (RTX, Produktion 65a3bf176, A/B/A/B).** Logs
`~/.cache/bench-scripts/ab_pp2_2026-10-06.log` (36k) und `ab_pp2_long_2026-10-06.log` (81k Prompt-Token). Greedy 3/3
gleich Referenz, alle acht Qualitätsantworten PP2 und TP2 zeichengleich (Kuanda zurückgewiesen = bestanden).
Prefill 36k: PP2 24,7–24,9 s gegen TP2 41,4–41,5 s (−40 %); 81k: 86,0–86,3 s gegen 134,2–134,6 s (−36 %).
Decode-Schritt kurz: PP2 52 ms gegen TP2 37 ms (+40 %); nach 81k: 141–142 ms gegen 87–88 ms (+62 %). Präfix-Treffer
81k: TTFT 3,1–3,6 s gegen 2,3–2,7 s. Folge: PP2 gewinnt nur bei kaltem Langprompt mit kurzer Antwort; mit Präfix-Cache
(Systemprompt) und langen Antworten bleibt TP2 klar vorn. Weg: TP2 behalten, Allreduce mit Rechnung überlappen.
vLLMs DBO (`--enable-dbo`, `gpu_ubatch_wrapper`) ist an DeepEP-all2all gebunden (Assert in `config/vllm.py`) und
nicht direkt nutzbar; die Ubatch-Aufteilung könnte Grundlage sein. Schätzung: 48 % NCCL-Anteil → TP2-Prefill im
Idealfall ~22–25 s bei unverändertem Decode.

**Nachtrag 06.10. früh: Prefill-Profile (nsys) und PP4-Schichtaufteilung.** `profile_prefill_nsys.sh` (nsys nur
zwischen /start_profile und /stop_profile, vLLM `--profiler-config '{"profiler":"cuda"}'`, Auswertung je GPU aus der
SQLite-Ausgabe). **27B TP2 auf den RTX, 9,7k Prompt:** 47,8 % der Kernelzeit NCCL-Allreduce (6,2 s von 13,0 s je GPU);
die großen GEMMs laufen schon mit cuBLAS-Turing-Kerneln (`turing_fp16_s1688gemm`, ~20 %), unsere Volta-Entpacker ~7 %.
NCCL-Mikrobenchmark RTX↔RTX: alle Protokolle/Puffer ~2,1 GB/s bei großen Nachrichten (LL128 1,25) — Grenze ist die
Leitung ohne P2P; Turing-Doppelbau hilft hier kaum, Hebel wären PP2 oder Overlap (Peuqui: PP2 gegen TP2 messen, dann
Overlap bewerten). **Flash-Next PP4 (Stufen 0/1 RTX, 2/3 V100):** RTX-Stufen ~3,9 s Rechenzeit gegen 2,3–2,7 s auf V100;
Triton-Attention `_qsa_sparse_paged_gqa_splitk` auf RTX 1,7× langsamer (1,37 s gegen 0,80 s für 18 Aufrufe), unsere
Skinny-MoE nur +17 %. **Aufteilung 11,11,14,12** statt 12,12,12,12 (11,11,13,13: OOM auf GPU 3, letzte Stufe mit
lm_head+MTP): Prefill 36k 13,1–13,2 s gegen 13,8–14,0 (−5 %), Schritt lang 60–62 gegen 60–61 ms, kurz 53–54 gegen 52–54,
edit 54 gegen 53 — weniger ist besser; Qualität bestanden (`ab_partition_2026-10-06.log`). Vorschlag für Produktion,
nicht umgestellt (Peuquis Okay).

**Nachtrag 06.10. nachts: Host-Allreduce für TP2 ohne P2P (mzen17, fork-main 81e95a1cd, nicht in Produktion).**
2-Rang-FP16-Allreduce über gepinnten Host-Speicher, Kernel aus mzen17/v100-skinny-unify `kernels/skinny_ar.cu` (MIT,
Vermerk im Quelltext, Co-authored-by Mike Zeng), umgebaut auf Kanäle mit Handle; `csrc/sm70_host_reduce.cu`,
`Sm70HostReduceCommunicator` hinter dem SM70-Ring in der Allreduce-Kette, nur 2 Ränge ohne NCCL-P2P, FP16, ≤256 KiB;
`kernel_config.sm70_host_reduce` (enabled, max_bytes). Test `tests/distributed/test_sm70_host_reduce.py` (bitgleich mit
NCCL eager und im CUDA-Graph) auf V100- und RTX-Paar grün. Boot meldet `['SM70_HOST_REDUCE', 'PYNCCL']` für `tp:0`.
A/B `ab_hostreduce_2026-10-05.log` gegen Produktion 65a3bf176 (ms/Schritt, weniger ist besser): 27B TP2 kurz 37 → 33,
lang 56–57 → 53–54, edit 39 → 35, Prefill 41,4 s gleich, Greedy 3/3 und Qualität 8/8 wortgleich mit Prod; Flash-Next
TP2×PP2 kurz 47–48 → 45–46, lang 56–59 → 53–54, code 86 → 90 tok/s, edit 104,6 → 109 tok/s, Qualität bestanden.
Produktion bleibt bis Peuquis Okay unverändert; PR an 1Cat erst nach Rücksprache (und Hinweis an mzen17).
Außerdem: vier überflüssige Env-Zeilen aus den Produktionseinträgen entfernt (`VLLM_SM70_E5_CACHE` tot,
`VLLM_SM70_INDEXER_DECODE_CUBLAS=1`, `VLLM_SM70_ASYNC_CPU_TRACE=0`, `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=512` = Standard),
Backup `config.yaml.vor-env-aufraeumen-2026-10-05`.

**Nachtrag 05.10. spätabends: Produktion = fork-main 65a3bf176.** fork-main force-gepusht (6576724ad → 65a3bf176,
`--force-with-lease`; altes Archiv `archive-fork-main-2026-10-05b`), Tag `verified-2026-10-05-forkmain-2164365` gepusht.
Alte Produktion fork-union 138059c82 als Tag `archive-prod-fork-union-2026-10-05` gepusht. Worktree `1Cat-vLLM-work` auf
Branch `prod-fork-main` (65a3bf176), 64 native Dateien aus dem fork-main-Bau übernommen (bytegleich geprüft), editable
venv unverändert; Import geprüft (Setter-Op da, Tuning standardmäßig aus). llama-swap: Backup
`~/.cache/prod-switch-2026-09-29/config.yaml.vor-prod-forkmain-2026-10-05`; alle 13 vLLM-Einträge wie in der Abnahme
umgeformt (alte `VLLM_SM70_*`/PLE-Env raus, `--moe-backend sm70_skinny` raus, PLE als `--kernel-config`), Restart.
Kontroll-Boot DSv4 aus dem Produktionseintrag: Greedy 3/3 wortgleich mit fork-main (`prod_smoke_ds_2026-10-05.txt`).
Neue Greedy-Referenzen zentral in `~/.cache/bench-scripts/greedy_refs.sh` (von `ab_forkmain2_ds.sh` und `ab_async.sh`
gelesen). Erster Boot je Modell kompiliert neu (Compile-Hash gewechselt).

**Nachtrag 05.10. abends: fork-main neu auf 1Cat main 2164365ab, abgenommen (Tag `verified-2026-10-05-forkmain-2164365`
auf 65a3bf176).** fork-main = main 2164365ab (u. a. #885 PLE-WILLNEED nativ, #821 Flash-Next-MTP4-Standards, #926) + PR C
in der #885-Fassung (3) + #715 + Entwurfsvokabular (#821 übernahm nur das volle Vokabular, kein Duplikat) + FLA-Fix + Doku
+ sync-PP-Korrekturen (mit Scheduler-Test, auf main ohne Fix rot `{'0': 3}`) + FP8-Tuning-Feld
`kernel_config.sm70_fp8.small_shape_tuning` (Standard aus, native Setter-Op, Worker setzt es immer, auch bei
`deepseek_v4_fp8`). Alter Stand: Archiv `archive-fork-main-2026-10-05b` (gepusht). Revert-Check: geänderte Zeilen aller
Commits identisch. Nativer Bau 17:20–17:41 (GDN-Baustein vom 04.10. gültig). Tests V100 1348 / RTX 1259 grün; je 21 rot,
alle ebenso auf reinem main (`upstream-contrib/04-1cat-prs-2026-10-04/tests-main-2164365ab-failing-2026-10-05.txt`).
Abnahme `ab_forkmain_nm_2026-10-05.log` (A/B/A/B gegen 138059c82; Kaltboots 474–559 s = Compile): PP4 Prefill 13,9–14,0 s
(Prod 13,6–13,7), Schritt lang 60–63 ms (62–65), kurz 52–54 (52–56); TP2 18,7–18,8 s (18,5–18,6), 56–59 (56–66),
47–48 (48–49); 27B gleichauf und 3/3 + 8/8 wortgleich; DSv4 Schritt 74–75 ms gegen 85–86 (−13 %), edit 77 gegen 91.
DSv4-Setter-Lücke gefunden (Policy bei `deepseek_v4_fp8` nie aufgelöst) und behoben; Nachtest
`ttftgreedy_fix_2026-10-05.log`: TTFT kurz 0,41–0,57 s, zwei Boots wortgleich. Qualität von Hand: alle bestanden.
Offen: Prefill-Rückstand PP4 ~0,3 s / TP2 ~0,2 s; Push von fork-main (Force) und Umstellung der Produktion.

**Nachtrag 05.10. spätnachmittags: sync unter PP lauffähig gemacht und gemessen (Issue #852).** Zwei Fehler in 1Cats
PP-Spekulation, deren sync-Pfad nie lief (alle `_pp_broadcast_*`-Pfade nur async): (a) der Scheduler plant eine Anfrage
mit Entwürfen erneut ein, während ihr Schritt noch in der PP-Pipeline steckt → Assertion `gpu_model_runner.py:5257`
(Logging: `num_tokens=9 computed=9`, 5 Entwürfe ohne echtes Token); (b) Stufe 0 bekommt nur Token ab
`num_computed_tokens`, die im Vorschritt angenommenen Entwürfe fehlen → Positionen verschoben, Ausgabe zerfasert. Beide
Fixes (35 Zeilen, Baum `1Cat-vLLM-syncpp`, Branch `debug-sync-pp-draft-order` 926a0f590 auf fork-main) → sync läuft und
ist **bitgleich mit async** (alle drei Greedy-Hashes = fork-main async ohne Tuning, Qualität 8/8, gleiche Tokenzahlen).
A/B `ab_sync_fix_2026-10-05.log` (DSv4 PP5, fork-main sync ohne Tuning gegen Prod async; fork-main async aus
`ab_fm_notune` daneben, Prod in beiden Reihen gleich): Prefill 36k kalt **61,2 s** (async 15,5; Prod 15,3), edit-TTFT
3,2 s (1,7) — weniger ist besser; Schritt lang 83–85 ms (async 74–76), kurz 72–75 (70–73), edit 80 (78); code 64,1 tok/s
(65,6–65,9), edit 70,7 (72,8), prosa 41,8 (43,0) — mehr ist besser; TTFT kurze Prompts 0,2 s (async 0,4). **sync ist bei
uns nicht schneller**; der #852-Gewinn (TP4×PP2, 8× V100) reproduziert auf PP5 nicht. Offen: warum sync den Prefill
4× verlangsamt (Häppchen-Pipelining fehlt?), warum async bei kurzen Prompts 0,2 s mehr TTFT braucht.

**Nachtrag 05.10. nachmittags: Ursache TTFT-Aufschlag und Boot-Instabilität fork-main DSv4 gefunden.** py-spy
(`pyspy_ttft_2026-10-05/`, langsame gegen schnelle Anfrage): 493 Samples ≈ 2,5 s in `_C::fp8_gemm_sm70_out` aus der
gruppierten Ausgabeprojektion (`sm70_fp8.py:1005`, Schleife über die Gruppen). TurboMind misst bei jeder neuen kleinen
FP8-Form alle Varianten durch und nimmt die schnellste (`kMeasure`, `select_dense_dispatch_policy_impl` in
`csrc/sm70_turbomind/ops/awq_sm70_gemm.cu`, Standard an über `VLLM_SM70_FP8_TUNE_SMALL_SHAPES`); die zeitbasierte Wahl
schwankt von Boot zu Boot (andere Split-K-Reihenfolge, Token kippt). Gegenprobe mit `VLLM_SM70_FP8_TUNE_SMALL_SHAPES=0`
nur im fork-main-Eintrag (`ab_fm_notune_2026-10-05.log`, RUN_TAG dsnt, A/B/A/B, erste lange Anfrage nicht gezählt):
TTFT kurze Prompts 0,39–0,57 s (vorher 2,3–2,9), alle drei fm-Boots wortgleich untereinander (je 1/3 = Prod-Referenz,
deterministisch), Tempo voll erhalten: Schritt lang 74–76 ms (Prod 85–88), kurz 70–73 (84–87), edit 78 (91) — weniger
ist besser; code 65,6–65,9 tok/s (54,7–54,9), edit 72,8–72,9 (62,1), prosa 43,0 (37,5) — mehr ist besser; Prefill 36k
15,5 s (15,3). Qualität von Hand 8/8. Prod ohne `VLLM_SM70_QUANT_BACKEND=marlin` und ohne Tuning bleibt 3/3 = Referenz
(`pvgreedy_2026-10-05.log`): Prod trifft den Pfad nicht, der Rest-Unterschied fork-main ↔ Prod liegt im main-Code und
ist deterministisch. Fix im Fork noch nicht gebaut (Entscheidung: Schalter als KernelConfig-Feld oder Standard aus).

**Nachtrag 05.10. mittags: async gegen sync unter PP (Issue #852) und TTFT-Ausreißer fork-main.** Produktion unverändert
138059c82. **sync (`--no-async-scheduling`) funktioniert in unserer Fassung unter PP nicht:** DSv4 + DSpark auf PP5 wirft
bei der ersten Anfrage `AssertionError` bei `assert num_scheduled_tokens[req_idx] >= draft_len + 1`
(`gpu_model_runner.py:5257`, `_prepare_inputs`, Worker PP0), die übrigen Worker hängen 30 min in `gloo recv` bis zum
Timeout (zwei Boots, 09:49 und 10:31); Flash-Next PP4 stirbt in allen drei Boots an `device-side assert triggered` im
Watchdog der Gruppe `pp_sampled_draft_broadcast`. Die Frage aus #852 (sync +55 %) ist damit für unsere Modelle nicht
messbar; Bericht an 1Cat bei Bedarf (noch nicht gepostet). Brauchbar bleiben die async-Läufe der Produktion: DSv4 prod-a
Greedy 3/3 wortgleich, Prefill 15,1–15,3 s, Schritt 85–86 ms; PP4 prod-a/b Greedy 3/3, Prefill 13,6–13,7 s,
Schritt lang 61–64 ms (Logs `ab_async_2026-10-05.log`, Fehlstarts unter `fehlstart_2026-10-05/`). Fehlstart 1 (09:25,
alle 10 Boots): `whisper-stt` hielt 3,7 GiB auf GPU 0 (Gedächtnis `reference_whisper_stt_blocks_gpu0_boots`).
`ab_async.sh` hat ein zweites Argument (`ds` oder `pp4`).
**TTFT-Ausreißer fork-main (DSv4, kurze Prompts) `ttft_probe.py`, Modus `ttft` in `ab_forkmain2_ds.sh`:** die erste Anfrage
mit einer neuen kurzen Prompt-Länge kostet auf fork-main 2,3–2,9 s statt 0,5 s (22 Token 2,4 s; 23 Token 2,3 s; 32 Token
2,9 s; 28 Token ohne Aufschlag; Wiederholung 0,45–0,5 s), zweimal reproduziert (fm-a, fm-b); Prod bei denselben Prompts
0,43–0,61 s. Erster Chunk = erster Inhalt, also kein Parser-Puffer; JIT-Monitor zeigt bei beiden dieselben Kernel, also
auch kein Triton-JIT. Bei langen Prompts kein Unterschied (36k: 15,5 gegen 15,3 s; 1867 Token: 1,7 s gleich). Ursache
offen: fork-main zeigt zusätzlich `paged Triton kernel … cuBLAS route needs a context-bucket` und `FULL=6` Graphen statt
`FULL=1` beim Profiling; schmal begrenzter Profiler auf PP0 wäre der nächste Schritt.

**Nachtrag 05.10. morgens: fork-main neu auf 1Cat main fb52756f4, Abnahme (DSv4-A/B am selben Morgen nachgeholt).** #873 (Block-QPN8
Volta-Start) und #874 (DSv4-Kontext-Buckets) sind seit 04.10. upstream gemergt; fork-main = main fb52756f4 + PR C
(PLE-Plattenstufe, 3 Commits) + #715 + Entwurfsvokabular + FLA-Fix + Doku = 6576724ad (alter Stand: Tag
`archive-fork-main-2026-10-05`). Patches zeilengleich mit vorher, kein Revert. Tests V100 302 grün, RTX 289 + 13
Volta-Skips (`upstream-contrib/04-1cat-prs-2026-10-04/tests-fork-main-2026-10-05.txt`). Abnahme `ab_forkmain2.sh`
(Log `~/.cache/bench-scripts/ab_forkmain2_2026-10-05.log`), A/B/A/B gegen Produktion 138059c82, erste lange Anfrage
nach Boot nicht gezählt (Zeiten: weniger ist besser):
Flash-Next PP4 Prefill 29k 13,8–14,0 s (Prod 13,5–13,7), Schritt lang 61–62 ms (60–63), kurz 53–55 (52–55);
TP2 18,7 s (18,5–18,6), 56–59 ms (55–57), 48–49 (48–52); 27B 41,3–41,4 s (gleich), 56–57 ms, 37 ms (gleich).
Qualität von Hand: alle 8/8, 27B wortgleich mit Prod. Der Auto-Reboot Mo 04:30 brach die DSv4-Reihe ab; nach dem
Reboot startet AIfred selbst und lädt 06:45 DSv4.
**DSv4-Nachholung 05.10., 07:10–07:49** (`ab_forkmain2_ds.sh 6576724ad`, Log `ab_forkmain2ds_2026-10-05.log`, Antworten
`quality_2026-09-27/fm2-ds-*`; PP5, DSpark K=5, 307.200 Kontext; Reihe kalt, prod-a, fm-a, prod-b, fm-b; AIfred lief
nur im ersten Lauf (kalt) bis 07:17:47 und blieb danach aus, ohne messbaren Unterschied zu fm-a/fm-b):
Prefill 36k kalt 15,5 s (Prod 15,3), Boot 249–251 s (241–242); Decode-Schritt lang 73–75 ms (Prod 85–86), kurz
69–72 (84–87), edit 77 (91) — weniger ist besser; edit 1822 Token gleich lang: 73,8–74,0 tok/s gegen 62,1–62,5
(+18 %), code 63,6 gegen 55,0–55,2, prosa 42–44 gegen 37,6 (mehr ist besser). Ursache des schnelleren Schritts nicht
untersucht. Qualität von Hand: beide 8/8 (Kuanda zurückgewiesen, Zug 84 km/h, Logik, Primzahl, Photosynthese,
Rayleigh richtig; fm nur anders formuliert). **Greedy gegen Referenz: Prod 3/3 wortgleich in beiden Läufen, fm 0/3
(kalt, a) und 1/3 (b)** — fm ist über Boots hinweg nicht bitstabil (Prompt 2 und 3 wechseln zwischen fm-a und fm-b),
Inhalt gleichwertig (Formulierungsvarianten, Rechnung und Code richtig). Ursache offen. Auffällig: erste kurze
Code-Anfrage auf fm TTFT 2,9 s statt 0,5 s (Prod). Verified-Tag auf fork-main bis zur Klärung nicht gesetzt.
Die MTP4-GDN-Merges (#924–#936) bringen bei uns keinen sichtbaren Gewinn; der Prefill-Rückstand PP4 ~0,3 s bleibt offen.

**Nachtrag 03.10. nachmittags: #742 bei 1Cat gemergt (über #837), native Gegenprobe, zwei main-Fehler
behoben.** Produktion unverändert fork-union 138059c8. Bau von #837 (035be3644) aus Quelle,
`1Cat-vLLM-pr837`, Branch `test-837-pleadmit` (cef0a2e4b = #837 + beide Fixes), nur sm_70, `_C` 46
Cubins wie die Produktion; Log `build-pr837-2026-10-03.log` (~42 min, MAX_JOBS=4). Skinny-Kernel rechnet
identisch zu fork-union (nur Guards), Skinny-Dateien bis main 8002bc107 unverändert (#847 nur
Hash-Buchführung). **Kerneltests:** 91 bestanden, 1 übersprungen; alle 13 SM75-Fälle auf der RTX 8000
grün (`quality_2026-09-27/pr837-kerneltests-2026-10-03.log`). **main-Fehler 1 → PR #856:**
`_qwen4exp_ple_cascade_requested` fragt `model.layers.{id}` ab (1-basierte ID statt Schicht ID−1,
vLLM-Name statt Checkpoint-Name) → ModelOpt-Checkpoints nie zugelassen, PP4 will 47,69 GiB auf GPU 0;
plus Testkorrektur (scheitert auf jedem SM70-Rechner). **main-Fehler 2 → PR #857:** `sm70/sparse.py`
`_bmm_blocker` und `sm70/indexer.py` lesen `sm70_sparse` per `get_current_vllm_config()` im Forward →
DSv4 stirbt im `profile_run`. Messläufe `ab_837*.sh` (A/B/A/B, Logs `ab_837{,b,c}_2026-10-03.log`):
- Flash-Next auf #837: Greedy stabil 1/3 gleich + 2/3 gleichwertig, Qualität 8/8 gleichwertig. TP2×PP2
  = Produktion (Prefill 29k 18,7–18,8 gegen 18,5–18,6 s; Decode +2–3 ms). PP4 langsamer (Prefill 13,9–16,0
  gegen 13,6–13,8 s, Decode kurz 58–66 gegen 52–57 ms): keine Entwurfsliste, **1Cats Kaskade legt 30,34 GiB
  auf die Platte und nutzt die VRAM-Reste der Pipeline-Karten nicht** (392k gegen 13k Major Faults), kein
  Zeilen-Cache.
- **Skinny an/aus gepaart (TP2×PP2):** Prefill 18,7–18,8 gegen 25,6–26,3 s, Decode 59–60 gegen 60–61 ms,
  KV 804.558 gegen 698.585 Token. PP4 ohne Skinny startet nicht (3/3): OOM 1,56 GiB beim FP8-MTP-Stack
  `fp8_sm70_moe.py:272 torch.stack(w13_tm_weights)` auf der letzten V100 (PR-Kandidat, doppelte Spitze).
- **DSv4 PP5 auf #837+Fix: Decode 125–127 gegen 85–86 ms, Prefill 35,7k 17,1 gegen 15,3 s.** Belegt: main
  nimmt den Indexer-Decode unter vollen Graphen auf Paged-Triton („cuBLAS route needs a live key bound“),
  wir auf cuBLAS. Weitere Kandidaten: QPN8 nur M=1..8, Skinny-Split-K MXFP4, Compile-Weg. Ungeklärt → vor
  `fork-main` zerlegen.
Gesendet: #856, #857, Kommentar #837 (issuecomment-5970301676), #674 aktualisiert; Texte in
`upstream-contrib/03-1cat-issues/gesendet-2026-10-03-nachmittag.md`.

**Nachtrag 03.10.: Produktion umgestellt auf fork-union 138059c8** (Tag
`verified-2026-10-03-pledisk`; vorher 368e74fd, Tag `archive-fork-union-2026-10-03`). Reiner
Fast-Forward: 368e74fd ist Vorfahre, fork-union = fork-next = ple-disk-fast-path = 138059c8, alles
gepusht, keine nativen Änderungen, kein Neubau. Config: alle 8 Flash-Next-Einträge (PP4, TP2 und die
TTS/VLM-Kombis) mit `draft_token_map` (98.304 Token) und `VLLM_PLE_DISK_ROW_CACHE_GIB=0.5`; Backup
`~/.cache/prod-switch-2026-09-29/config.yaml.vor-prod-pledisk-2026-10-03`. **Abnahme:**
`ab_final.sh` + `ab_final_tp2.sh` (A/B/A/B, PLE-Datei vor jedem Boot kalt) — PP4 Endstand Prefill
29k 13,5–13,8 s, Schritt kurz 52–56 ms, Platte ~750 MiB, unabhängig vom Speicherdruck (Produktion
13,5 s / 58–60 ms bei wenig, 18,3 s / 68 ms / 4.055 MiB bei viel Druck); TP2 +3–6 %. Greedy PP4
4/4 identisch. Der Zeilen-Cache ist bytegenau: `ab_verify.sh` (Debug-Branch `ple-disk-verify-debug`,
nie gepusht) verglich 3,28 Mio. ausgelieferte Zeilen (2,89 Mio. Cache-Treffer) mit frischem
Direktlesen, 0 Abweichungen; die von Lauf zu Lauf wechselnden Formulierungen an Fast-Gleichständen
kommen vom Timing bzw. Compile-Artefakt (FORTSCHRITT „Compile-Münze“), nicht von falschen Daten.
Rauchtest aller vier Produktionsmodelle (`smoke_prod_2026-10-03.log`): PP4 7:40 / TP2 8:43 / 27B
7:49 (je einmal neu kompiliert), DSv4 4:22; Greedy 3/3 (TP2: 2/3 + bekannte Kippfassung
018b693f), keine Fehler. Cache 0,5 GiB reicht (1–4 GiB ohne Mehrwert), MemoryHigh bleibt 16 GiB.
Schritt 4 (Prefetch) nicht gebaut — lohnt kaum noch (erste Anfrage nach dem Boot ~2,7 s). Störung:
AIfreds Scheduler lädt täglich 06:45 DSv4 („tägliches Gebet“) und unterbrach den ersten TP2-Lauf,
der wiederholt wurde. Belegte Historie aller Modelle: `docs/journal/LEISTUNGSHISTORIE.md`.
**Fork-Strategie ab jetzt (Peuqui):** Basis = komplettes 1Cat main mit KernelConfig-Mechanik und
1Cats angepassten Fassungen unserer PRs, unsere Zusätze obendrauf, ebenfalls als KernelConfig-Felder,
und als PR anbieten; alte Fassungen erst nach nativer Gegenprobe aufgeben. **Gegenprobe 1Cat main
a692497bc** (`ab_main.sh`, unsere .so, main-Voreinstellungen ohne Fork-Schalter): 27B auf den RTX =
Produktion (Greedy 3/3, 41,5 gegen 41,4 s bei 29k) — Beleg für #804; Flash-Next PP4/TP2×PP2 und DSv4
starten auf main nicht (PLE-Tabelle komplett auf GPU 0 bzw. Marlin für MXFP4 auf SM70 gesperrt) —
Ursachen offen, siehe HANDOVER.md.

**Nachtrag 02.10. spät:** `fork-next` (gepusht, 46220f58) = 1Cat main 24994ba9 + unsere offenen
PRs + FLA-Gerätefix + Entwurfsvokabular + zwei neue Fixes, beide als PR an 1Cat: DFlash/DSpark
starten wieder (`dflash.py` kopiert die Config mit vLLMs `replace`; seit 1Cats #748 brach jeder
DFlash/DSpark-Start ab; 3a74a277, PR #791) und die Hybrid-Blockgröße wird vor der PLE-KV-Schätzung
festgelegt (#760s Schätzung las die vorläufige Blockgröße 16, Flash-Next mit Kaskade starb mit
„CSA+linear layer 3 violates cache geometry“; 46220f58, PR #793). c51e3132 zurückgenommen
(f5bf7975), main löst das selbst. #646/#717 auf main 6ffba351 (übernehmen #786s Hybrid-Zweig,
Env-Registrierung nach #782), #674 aktuell (14 offen). **Abnahme fork-next gegen Produktion,
sauber wiederholt** (`ab_next_clean_2026-10-02.log`): DSv4 PP5 gleich schnell (Prefill 35,9k
15,3 s beide, Decode 85–90 ms), Greedy 2/3 und Qualität 7/8 abweichend, von Hand gelesen
gleichwertig (Zug-Aufgabe exakt mit 41/12 h statt 3,4167 h); Flash-Next PP4 Greedy 3/3,
Decode 5–10 ms je Schritt schneller (Entwurfsliste), Prefill innerhalb der Boot-Streuung gleich;
TP2 (Nachmittag, sauber) etwa gleich; 27B bestanden. **Produktionsumstellung wartet auf
Peuquis Okay.** Vor dem nächsten main-Merge in fork-next: #786 (Hybrid-PLE), #789 (AWQ-Policy),
#790 (FP8-MoE-Voreinstellungen entfernt → DSv4 neu prüfen).
**#760 (Präzisions-Policy) bleibt:** GEMM-Mikrotest mit Flash-Next-Formen (`gemm_policy_bench.py`)
— Decode gleich (V100 bei M=5 sogar −3,4 %), Prefill-Häppchen +3–5 % GEMM-Zeit, unter 1 % des
Prefills; Fehler gegen FP32 sinkt in Split-K-Fällen von 2,5–3,6·10⁻⁴ auf 2,1·10⁻⁴
(FP16-Rundungsgrenze), in den Antworten nicht sichtbar (Greedy 3/3 gleich, 2/8 Kippstellen).
**Messfallen:** Die Nachmittags-Abnahme war durch meine eigene Nebenlast (pytest, pre-commit,
mypy während der Messung) bis +50 % verfälscht; dieselbe Software streut zwischen Boots um
±20 %, gesteuert vom Seiten-Cache der PLE-Plattenstufe (PP4: 165.000 statt ~950.000
Major-Faults → Prefill 13,6 statt 18,5 s). **PLE-Plattenstufe ist der Tempo-Hebel:** Der
Offload-Worker liest ~50 Seiten je Decode-Schritt von der USB-NVMe (600–730 Major-Faults/s,
GPU-Worker fast keine), 4 KiB je 160-Byte-Zeile (25-fache Leseverstärkung), weil die cgroup an
`MemoryHigh` 16 GiB steht und der Kernel die freigegebenen Seiten sofort verwirft. Umbau auf
Branch `ple-disk-fast-path` (Worktree `1Cat-vLLM-pledisk`): c84aaaee Messschalter auch für die
Kaskade, d0cb9bce Seiten gebündelt anfordern (`MADV_WILLNEED`) und nur die Seitentabellen der
Zeilen freigeben (Kernel 7.0 blendet je Zugriff bis 2 MiB ein — seitengenaue Freigabe hätte
fault-around-Seiten liegen lassen), 138059c8 Zeilen-Cache `VLLM_PLE_DISK_ROW_CACHE_GIB`
(satzassoziativ mit Nutzungszählern, zählt in der Host-Prüfung mit). Messreihe v0/v1/Cache
0,5–4 GiB: `ab_pledisk_2026-10-02.log`. Schritt 4 (nächstes Prefill-Häppchen vorab holen) folgt.
Verwaiste PLE-Offload-Worker nach Fehlstarts (ppid 1, ignorieren SIGTERM) legten den nächsten
Start mit Xid 31 lahm; die Messskripte brechen jetzt ab, statt in Waisen zu booten.

**Nachtrag 02.10. abends:** 1Cat hat sechs unserer PRs angenommen: #621 und #723 direkt gemergt;
#725 (zusammen mit 1Cats #733) als #757, #741 als #758, #752 als #762 und #667 als #765 in eigene
PRs übernommen (#765: unsere fünf Dateien unverändert). Vier weitere stecken in 1Cats offenen
Integrations-PRs: #743 → #767 und #710 → #768 (beide unverändert, nur Testgerüste), #726 → #770,
#749 → #771 (dort erweitert: prüft alle angenommenen Token und die Entwürfe schon vor dem Senden;
unsere Fassung fällt bei 5 seiner 17 neuen Testfälle durch). Sein Merge-Gate (`tools/merge_gate.sh`)
läuft nur auf der CPU; GPU-Gegenprobe auf #767/#768 von uns: V100 33/71, RTX 28 (+5 nur-V100
übersprungen)/71 bestanden, Kommentarentwurf
`upstream-contrib/03-1cat-issues/kommentar-767-768-gpu-entwurf-2026-10-02.md`. Die Produktion
(`fork-union` 368e74fd auf main d3046986) hat all das schon in unserer Fassung.
Entwicklungsstand `fork-next` (Worktree `1Cat-vLLM-next`, gepusht, c6423149) = fork-union +
FLA-Gerätefix (841656ec, Plan Punkt 8) + Entwurfsvokabular (2ccdc953, Punkt 2) + Fix des
Beschleunigungsberichts für Configs ohne Modell (c51e3132, Fehler aus 1Cats #748, PR-Kandidat) +
1Cat main bis b5f36b66 (drei Merges: 25e1df52 mit drei Konflikt-Hunks in `config/vllm.py`
zugunsten von main = #757; c9d5bd2d mit #763 XML-Tool-Parser und #764 compressed-tensors-NVFP4,
beide treffen unsere Einträge nicht; c6423149 mit #760 und #765). **#760 ändert die Numerik:**
jeder GPU-Worker schaltet FP16/BF16-Reduktion mit reduzierter Genauigkeit und FP16-Akkumulation
ab (`set_high_precision_cuda_matmul_defaults`), das trifft die cuBLAS-Projektionen von Flash-Next
→ Greedy-Referenzen neu erstellen, Tempo messen. Keine Doppelung der übernommenen PRs (Restdiff
gegen main = nur offene PRs), kein csrc-Unterschied zur Produktion (die .so passen ohne Neubau).
Tests dateiweise gleich oder besser als reines main (`test_ple.py` 98 grün, main 10 rot).
`tests/compile/test_config.py` braucht Hub-Zugriff: online 6 rot (main 10), mit
`HF_HUB_OFFLINE=1` 23 (main 30), weil Modell-Configs nicht im lokalen Cache liegen.
Produktionsumstellung erst nach A/B auf allen Produktionseinträgen (Greedy, Langprompt,
Qualität; Flash-Next mit Entwurfsliste `tools/draft_vocab/qwen38-flash-next-de-en-code-98304.json`),
sinnvollerweise wenn 1Cats Integrationswelle abgeebbt ist.

**Nachtrag 01.10. abends:** Der Fork ist jetzt 1Cat main (d3046986) + alle 25 offenen PRs +
`pr-spec-draft-rows` (#749-Nachbar, draft_len-Assert) + QSA-Kopie aus 1Cat #664, Zweig
`fork-union` (9499f9ab) im Produktionsbaum `1Cat-vLLM-work`, neu gebaut (sm_70, Skinny-MoE
als #742-Kompilat, `VLLM_SKINNY_NVFP4_SRC` überall entfernt). Abnahme aller fünf
Produktionseinträge: Greedy identisch, Tempo gleich (A/B gegen alten Stand bei FN-PP4 und
27B). Tag `verified-2026-10-01-union`. Alter Stand: `archive-fork-overlay-2026-10-01`
(92d164e5), Config-Sicherungen `~/.cache/prod-switch-2026-09-29/*vor-union-2026-10-01`.
Danach auf `fork-union`: setup.py liest die Version nur aus `vX.Y.Z`-Tags (20618af1, sonst
brechen die `verified-*`-Tags setuptools-scm) und die Bauanleitung
`docs/mixed-volta-turing.md` (368e74fd). **Praxistest mit sauberem Klon von GitHub:** frische
venv, Anleitung Schritt für Schritt, kalte Caches; vier Bau-Läufe, zwei Lücken behoben
(Versions-Tags, fehlender `nvidia-cuda-cccl-cu12==12.9.27`). Testboot 27B auf beiden RTX 8000:
Greedy 3/3 und alle 8 Qualitätsantworten wortgleich zur Produktion, alle 13 `.so` vorhanden.

**Nachtrag 01.10. vormittags:** DSv4-Attention vor Hopper läuft nicht mehr über den
eigenen Triton-Umweg (ROCm-Impl auf V100 und RTX), sondern über 1Cats SM70-Weg auf
Volta UND Turing (S3, `is_device_capability_family(70)`) plus #716 (Sparse-MLA als
Gather + BMM, mit Prefill-Fix für Index-Restplätze). Schalter in beiden DSv4-Einträgen:
`VLLM_SM70_DSV4_SPARSE_MLA_BMM=1`, `VLLM_SM70_DSV4_SPARSE_MLA_BMM_PREFILL=1`. `wo_a`:
`Fp8LinearMethod` dequantisiert `is_bmm`-Gewichte bei Marlin oder QPN8 einmal nach fp16
und rechnet pro Gruppe. A/B (gleicher Build, PP5): DSpark Prefill 35,8k 15,8 → 15,2 s,
Schritt 91 → 85 ms; Coding-K7 21,0 → 20,3 s, 85 → 80 ms; Qualität 8/8, P(Satzende) 0.
Vorher gesichert: Branch `archive/dsv4-triton-route` + Tag
`archive-dsv4-triton-route-2026-10-01` (4029533b, gepusht, Messwerte in der Tag-Nachricht).
`amd/rocm.py` = 1Cat + #720, `rocm_aiter_mla_sparse.py` = 1Cat. Fork `3de109e4`, Tag
`verified-2026-10-01-sm70route`: Abnahme auf den Produktionseinträgen Greedy 3/3 und
Qualitätstexte identisch zum A/B-Lauf, DSpark 15,2 s / 86 ms, K7 20,2 s / 80 ms. Neue
Greedy-Referenzen: `ab-B-ds-090505`, `ab-B-k7-092013` (quality_2026-09-27).

**Nachtrag 30.09. nachts:** Block-FP8 (DSv4 dicht) läuft über 1Cats nativen QPN8
(`fp8_qpn8_gemm` M ≤ 8, `fp8_qpn8_prefill` mit Puffer je Aufruf) statt Skinny-QPN8-blk;
DSv4-Prefill 35k 16,8 → 15,8 s, Decode 90 ms gleich, neue Greedy-Referenz
`pressure-acc9-ds`. Vor dem Rückbau toter Fork-Pfade gesichert: Branch
`archive/skinny-dense-und-overrides` + Tag `archive-skinny-dense-und-overrides-2026-09-30`
(d9b689f2, gepusht; Inhalt und Messwerte in der Tag-Nachricht). Inventar:
`upstream-contrib/03-1cat-issues/rest-inventar-2026-09-30.md`.

**Nachtrag 14.09.:** work-main `ebc5dc52` (Tag `verified-2026-09-14b`) = 1Cat main
`80c88e8d` (Merge `1d3439f2`, Tag `verified-2026-09-14`) + Overlay (77 Dateien,
+4.771/−375 gegen main) inkl. #636-Fassung von `qwen3_5_mtp.py`; PP5-
Warteschlangen-Deckel und #572-Rest entfernt. Neubau 14.09. mit `MAX_JOBS=3`
(Skript `handover/2026-09-14/rebuild_work_main.sh`, 38 min). Abnahme: 27B DFlash2
SHA `0106659946c064b1` RTX 76,72 / V100 76,48; 27B MTP TP2 73,34 (SHA gleich),
PP2 61,05; DeepSeek PP5 8/8 (neue Referenz `ds_merge0914`, alte `ds_tl014` beim
Plattenaufräumen gelöscht); Flash-Next q1/q2 sauber, Kuanda uneinheitlich.
llama-swap-Einträge: `Qwen3.8-27B-NVFP4-vllm` (MTP) wieder aktiv, DeepSeek ohne
`VLLM_SM70_ASYNC_SCHEDULING_QUEUE_DEPTH`. Details `HANDOVER.md` Nachtrag 14.09.

**Nachtrag 13.09. abends:** work-main `f6c42de7` auf fork/work-main = 1Cat main
`dfef3342` + Overlay + Paket C + PLE-Gather-Fix; Produktions-venv
`.venv-sm70-main` mit torch-Backport #173556 (`tools/torch_patches/apply.sh`,
Hash-geprüft, Original als `.orig-2.10.0` daneben); sm75-FA2 als Datei
`vllm/vllm_flash_attn/_vllm_fa2_C_sm75.abi3.so` (Bau 13.09. per ExternalProject,
Drop-in vom 03.09. als `.drop-in-0903`); Compile-Cache AN, AOT-Artefakte am
13.09. geleert und neu geschrieben. Abschnitt "Paket C im Fork und zwei
Compile-Cache-Fehler" unten. Der Rest dieses Abschnitts ist der Stand vom 10.09.

Produktion und alle Messskripte laufen über den Symlink **`/home/mp/vllm/venv`**
→ `venv-main` → **`.venv-sm70-main`** (Python 3.12, torch 2.10.0+cu128, siehe
`~/vllm/README.md`). Darin ist 1Cat **editable** aus dem Worktree
`/home/mp/Projekte/vllm-research/1Cat-vLLM-work` installiert, Branch
`work-main` (lokaler Arbeitszweig; abgenommene Stände gehen als
`verified/volta-turing` in den Fork Peuqui/1Cat-vLLM, jeder mit Tag —
aktuell `verified-2026-09-11` → `43ccb9b8`): 1Cat `origin/main` `fe67339d`
(Merge `82301e6b`) + unsere offenen PRs #572 #573 #574 #576 #592 +
v100-skinny-Overlay (`5099866f`) + FA2-Koexistenz und Bau-Fix (`f03a7102`)
+ Aufräumen der Merge-Reste, Befunde 1 und 3–8 (`43ccb9b8`, abgenommen
11.09. auf allen vier Produktionsmodellen, siehe offener Punkt 16).

**Regel seit 11.09. (Peuqui):** Sobald 1Cat einen PR von uns merged, wird
der zugehörige Teil des Overlays beim nächsten Hereinholen von main
ENTFERNT, nicht neu darübergelegt. Der Diff des Worktrees gegen `origin/main`
darf nur enthalten, was bei 1Cat noch nicht angekommen ist — er ist damit
zugleich die Liste der noch offenen PR-Pakete. Nach jedem Merge die
hinzugefügten Zeilen gegen die Upstream-Fassung derselben Datei abgleichen
(Methode in `upstream-contrib/OVERLAY-INVENTUR.md`); „konfliktfrei" heißt
nicht „sauber".

- **Der Worktree IST die Produktion.** Dort keine anderen Branches
  auschecken; PR-Arbeit im Haupt-Checkout `1Cat-vLLM`. Jede Python-Änderung
  im Worktree wirkt beim nächsten Serverstart. Der Versionsstring
  (`…g5099866fa…`) nennt nur den Bau-Commit.
- **FA2 auf gemischter Hardware:** zwei Bibliotheken nebeneinander in
  `vllm/vllm_flash_attn/` — `_vllm_fa2_C.abi3.so` (V100: zhinianqins FA plus
  1Cats d256-Ops, sieben `sm70_*`-Ops) und `_vllm_fa2_C_sm75.abi3.so` (unsere
  sm75-FA, Kopie aus `.venv-sm70-150`, md5 `1285b8f0e013`, gitignored).
  `flash_attn_interface.load_fa2_library(device)` lädt beim ersten Op-Aufruf
  die zur Karte passende. Beleg im Boot-Log je Rang: „Loaded FA2 library …
  for compute capability …". Vorher fehlten der V100 die d256-Ops ganz.
- **Skinny** kommt weiter aus `kernels/skinny_kernels.cu` (JIT über
  `VLLM_SKINNY_NVFP4_SRC`); `fork_patches_150/` wird für diese venv NICHT
  mehr ausgerollt — die Patches stecken im Overlay-Commit.
- **Kein Symlink-Rückweg mehr:** `.venv-sm70-130` und `.venv-sm70-150` sind
  gelöscht (10.09. abends, Freigabe Peuqui). Zurück geht es nur als Neubau
  vom Tag `verified-2026-09-10` nach dem Rezept unten. Der 1Cat-Haupt-Checkout
  holt seine kompilierten Module per Symlink aus dem Worktree
  (`1Cat-vLLM/vllm/*.abi3.so` → `1Cat-vLLM-work/vllm/`).

**Bau** (~45 min mit `MAX_JOBS=4`), aus dem Worktree:
`env -u VLLM_FLASH_ATTN_SRC_DIR CPATH=<venv>/lib/python3.12/site-packages/nvidia/cuda_cccl/include CUDA_HOME=/home/mp/vllm/cuda TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=4 <venv>/bin/python -m pip install -e . --no-build-isolation`;
danach `pip install -e ./flash-attention-v100 --no-build-isolation --no-deps`,
die GDN-Erweiterung wie `setup.py::bundle_flash_qla_sm70` nach
`flash_qla/ops/gated_delta_rule/chunk/sm70/` legen, die sm75-FA-Datei
danebenlegen und `fork_patches_150/tilelang_target.py` nach
`tilelang/utils/target.py`. Warum jeder Schritt: Fallstricke unten.

## Abnahme work-main-Merge auf main dfef3342 (12./13.09. nachts, Peuqui: "vorwärts fixen, nicht zurücksetzen")

**Was passiert ist:** `git merge origin/main` in work-main (`34f3f340`), ein Konflikt
(unser Erklärkommentar in `eagle/utils.py`, main hat den Fix selbst übernommen),
veralteter Overlay-Kommentar in `config/vllm.py` entfernt (`f381618a`). Die Overlay-
Teile von #572/#573 sind durch den Merge automatisch verschwunden (Dateien identisch
zu main). Editable-Neubau in `.venv-sm70-main` nach dem Rezept, 45 min, Exit 0:
`_C` 41, `_moe_C` 15, `_vllm_fa2_C` 9 Cubins, alle sm_70; sm75-FA2 und GDN-.so
unverändert daneben.

**Alt gegen neu am selben Abend** (alter Stand 911c259f in Worktree
`1Cat-vLLM-old-prod`, venv `.venv-sm70-old` = Kopie der tltest-venv + editable, keine
neuen Pakete). Alle DFlash2-Läufe Text-SHA `0106659946c064b1`:

| DFlash2 27B, greedy, 400 Token | alt | neu |
|---|---|---|
| RTX-Paar, **Produktionskopf** (maurienne RTNcal) | 76,92 (Annahme 3,325) | **76,88** (3,325) |
| V100-Paar, Produktionskopf | – | **76,42** (3,325); Referenz 10.09. 76,30 |
| RTX-Paar, incoai-Kopf (Skript-Vorgabe) | 72,68 | 73,15 / 72,77 / 72,98 |
| V100-Paar, incoai-Kopf | 74,08 | 75,09 (Tail-Cudagraphs an, main-Default) / 74,21 (aus) |

Der erste Schreck "RTX 73 statt 77" war der Entwurfskopf: `speed_dflash.sh` nimmt
als Vorgabe den unquantisierten incoai-Kopf, die Produktion und alle 77er-Läufe vom
11.09. fahren den quantisierten maurienne-Kopf. Kein Merge-Effekt. mains neue
Tail-Cudagraphs bringen auf der V100 +1,2 %; **Turing bekommt sie nicht**
(`is_device_capability((7, 0))`, exakt Volta und Gerät 0 - Kandidat für einen PR).

**Weitere Schritte:** DeepSeek PP5 Kohärenz 8/8, zwei Läufe identisch in Text,
Denkblock und Tokenzahl, identisch zur Referenz `ds_tl014`, gleiches Tempo.
Flash-Next Chat k=4: q1/q2 sauber, 37-48 tok/s; **Kuanda alt gegen neu je 3x
dieselbe Anfrage: beide 2x Zurückweisung, 1x Erfindung** - das 180B ist trotz greedy
und Seed nicht deterministisch, das Erfinden ist Modelleigenschaft, kein Merge-Effekt.
Vier produktive llama-swap-Einträge kalt (exakter Befehl) und warm (llama-swap):
alle ohne Traceback, Antworten je Eintrag in beiden Phasen identisch, 27B-Einträge
laden die sm75-FA2 auf beiden Workern; Warmstarts 122 / 149 / 301 / 519 s
(`handover/2026-09-12/prod/`). Erster Durchlauf hatte einen Skriptfehler auf meiner
Seite (relativer Ausgabepfad, prod_accept.sh wechselt nach /tmp), im llama-swap-
Journal waren die Boots trotzdem als 200 OK belegt.

**Neu von main, das uns betrifft:** `VLLM_SM70_DFLASH2_TAIL_CUDAGRAPHS` Default an
(gemessen, s. o.); Qwen3.8-NVFP4-Defaults ohne MTP (#579, greift nur ohne
Spekulation und nur bei lauter 7.0-Karten); QSA-E4M3-Skalen unkalibriert = Warnung
statt Abbruch; V100-Long-Context-Layout (#609/#610) im FA2-Target.
Skripte: `handover/2026-09-12/abnahme_*.sh`, `rebuild_work_main.sh`,
`flashnext_q3_rate.sh`, `prod_accept4.sh`. Rohdaten `~/.cache/mtp-diagnostics/qual_rb_*`,
`ds_rebuild`, `fnqc_rb`, `fnq3_q3_{old,new}`.

**Abnahme 10.09., alt gegen neu am selben Tag, gleiche Karten und Skripte:**

| Test | neu (`.venv-sm70-main`) | alt (`.venv-sm70-150`) |
|---|---|---|
| 27B DFlash2, V100-Paar (`speed_dflash.sh`) | SHA `0106659946c064b1`, 76,30 tok/s | SHA gleich, 76,33 |
| 27B DFlash2, RTX-Paar | SHA gleich, 77,12 / 76,75 | SHA gleich, 77,13 |
| DeepSeek-V4 PP5, alle 5 Karten (`scripts/deepseek_coherence.py`, zwei Läufe) | 8/8, beide Läufe byteidentisch | 8/8, **byteidentisch zu neu**, gleiches Tempo |
| Flash-Next TP2×PP2 heterogen (`flashnext_qual.sh … 4`) | 3/3, 25,4 / 31,8 / 29,4 tok/s | 2/3 (q3 Coandă verfehlt), 22,3 / 27,9 / 26,4 |

Flash-Next: je ein Lauf — keine Ratenaussage, das 180B ist nicht
deterministisch (q3 ist der bekannte Aussetzer vom 09.09.). Flash-Next
berührt FA2 gar nicht: Seine Attention läuft über QSA-Triton und GDN.

**Produktive llama-swap-Einträge**, je mit exakt ihrem Befehl kalt (eigener
Port, lange Geduld) und danach warm über llama-swap selbst:

| Eintrag | kalt | warm über llama-swap | Befund |
|---|---|---|---|
| `Qwen3.8-27B-NVFP4-vllm` (MTP k=3, 256K, Prefix-Caching) | 511 s | 121 s | kohärent, beide Ränge laden die sm75-FA2 |
| `Qwen3.8-Flash-Next-180B-A4B-NVFP4-MTPQ-vllm` | 612 s | 316 s | kohärent |
| `Qwen3.8-27B-NVFP4-DFlash2-vllm` (NEU 10.09., 256K, Prefix-Caching) | 430 s | 140 s | kohärent, wortgleich mit dem MTP-Eintrag |
| `DeepSeek-V4-Flash-nvfp4-DSpark-vllm` | — | — | bootet nie, offener Punkt 17 |

---

## Paket C im Fork und zwei Compile-Cache-Fehler (13.09. abends)

- **Laufzeitumgebung:** work-main `08d62424` (Paket C: FA2 für Turing als
  eigene Bibliothek `_vllm_fa2_C_sm75`, Lader pro Gerät, Volta-Ladefix) plus
  uncommitted: PLE-Gather-Fix, Volta-Testkorrektur, `tools/torch_patches/`.
  Produktions-venv `.venv-sm70-main` mit torch-Backport #173556 gepatcht
  (`tools/torch_patches/apply.sh`, `rebuild_work_main.sh` ruft es). Compile-
  Cache AN (adf3e5bd), AOT-Artefakte am 13.09. einmal geleert.
- **Abnahme Fork (prod_accept4, Phase 1 kalt):** 27B, DFlash2, Flash-Next,
  DeepSeek bestanden; Flash-Next lädt `_vllm_fa2_C` (V100-Stufe) und
  `_vllm_fa2_C_sm75` (RTX-Stufe) in einem Modell. Phase 2 warm: 27B, DFlash2,
  DeepSeek bestanden, Flash-Next ABGESTÜRZT → Fehler 1.
- **Fehler 1 (behoben):** PLE-Gather-Op nahm den Tabellenzeiger als int, Inductor
  backte ihn ins Artefakt; erster Warmstart mit Cache → illegal memory access auf
  Stufe 0. Fix: Layer-Name + `use_host_table`, Zeiger zur Laufzeit im Op.
  Beleg Flash-Next: kalt 340 s, warm1 312 s, warm2 343 s, je 6 Artefakte.
- **Fehler 2 (behoben):** torch 2.10.0 ohne Kernel-Tabelle im Artefakt → erster
  Warmstart verpuffte. Backport belegt am 27B: kalt 476 s, warm1 85 s (0
  Ladefehler), warm2 80 s. Text byteidentisch (`a3dffc7c5e9b417a`).
- **Bootzeiten RTX-Paar 27B ohne Cache (Vergleich):** kalt 451 s, warm 175 s
  (davon 104 s torch.compile, weil Cache aus); mit Cache siehe oben.
- **Turing-Tests:** `test_sm70_flash_v100_policy.py` (81, eine Erwartung für 7.5
  angepasst) + `test_sm70_e4m3_scalar_fp32.py`: 144 grün in PR-Branch und Fork;
  `test_ple.py`: 60 grün; `test_attention_backends.py` (55) und
  `test_flash_attn.py` (640) auf der RTX: siehe HANDOVER-Nachtrag.

## Hardware (gemessen 07.09.)

| GPU | PCI | Karte | sm | SMs | Shared/SM | VRAM | Anbindung |
|---|---|---|---|---|---|---|---|
| 0 | 01:00.0 | Quadro RTX 8000 | 75 | 72 | 64 KB | 47 GiB | OCuLink, 1 Hop |
| 1 | 02:00.0 | Tesla V100-PCIE | 70 | 80 | 96 KB | 31 GiB | OCuLink, 1 Hop |
| 2 | 06:00.0 | Quadro RTX 8000 | 75 | 72 | 64 KB | 47 GiB | OCuLink, 1 Hop |
| 3 | 07:00.0 | Tesla V100-PCIE | 70 | 80 | 96 KB | 31 GiB | OCuLink, 1 Hop |
| 4 | **0a:00.0** | Tesla V100-PCIE | 70 | 80 | 96 KB | 31 GiB | **USB4-Tunnel, 3 Hops** |

Alle fünf laufen **Gen3 ×4** (~3,5 GB/s), von ×16 möglich. **GPU 4 ist die
einzige am USB4-Tunnel** (Bridge `00:03.1` → `08:00.0` → `09:00.0` →
`0a:00.0`, verifiziert 07.09. per `lspci`/sysfs); die anderen vier hängen über
M.2-OCuLink direkt am Root-Complex. Der Tunnel kostet rund **5 %** — spürbar,
aber unkritisch. P2P ist aus (`NCCL_P2P_DISABLE=1`), GPU-zu-GPU läuft über den
Host-Root-Complex.

**Kartenwahl (korrigiert 07.09., Peuqui):** Für die Modelle **`0,2,1,3`**
verwenden — GPU 3 ist PCIe-direkt angebunden. **Vigilantia/TTS liegt inzwischen
auf der USB4-Karte GPU 4**, wo die Tunnel-Latenz nicht ins Gewicht fällt.

Die ältere Reihenfolge `0,2,1,4` in `FLASH-NEXT-OPERATING-POINT.md` und im
Startskript-Default stammt aus der Zeit, als GPU 3 für Vigilantia reserviert
war. Sie legt das Modell auf die getunnelte Karte und lässt die direkt
angebundene brachliegen — **nicht mehr benutzen.**

**Falle:** Diese Nummern gelten nur mit `CUDA_DEVICE_ORDER=PCI_BUS_ID`. Ohne die
Variable sortiert CUDA nach „fastest first" und die V100 rutschen nach vorn —
jede Kartenangabe in Skripten wird dann falsch.

Die 64 KB gegen 96 KB Shared Memory sind der Grund, warum FlashQLA-SM70 auf
Turing nicht startet und dort der Triton/FLA-Pfad läuft.

**Speicherdurchsatz — der Nenner jeder Kernel-Aussage** (gemessen 09.09.,
reine Lesereduktion über 512 MiB, `benchmarks/kernel_matched_bench.py`):

| Karte | theoretisch | gemessen (nur lesen) |
|---|---:|---:|
| Quadro RTX 8000 (GDDR6, 6501 MHz, 384 bit) | 672 GB/s | **601 GB/s** |
| Tesla V100-PCIE (HBM2, 877 MHz, 4096 bit) | 898 GB/s | **849–853 GB/s** |

Die V100 hat **34 % mehr Bandbreite**. Wer zwei Karten über absolute GB/s
vergleicht, misst diesen Faktor und sonst nichts — Prozent der jeweils
eigenen Obergrenze ist die einzige faire Zahl. Bei DFlash2 liegt die RTX
trotz der 34 % weniger Bandbreite inzwischen **vorn** (77,13 gegen 76,33).

Der Unterschied im L1 ist der zweite, weniger bekannte: Volta hat **128 KB**,
Turing ein unified L1/Smem von **96 KB**. Das ist die Ursache der
DFlash2-Tempolücke, siehe offener Punkt 8.

---

## Betriebspunkte

### DeepSeek-V4-Flash-NVFP4 + DSpark — Produktion, Stand 20.09. nachts

PP5 über alle fünf Karten (`CUDA_VISIBLE_DEVICES=0,1,4,3,2`, Partition 11,8,8,8,8;
die letzte Stufe trägt zusätzlich die drei MoE-Schichten des Drafters, real also
11/8/8/8/11 Schicht-Äquivalente), `--dtype half`, fp8-KV, **307.200 Kontext**,
`--max-num-seqs 1`, **`--max-num-batched-tokens 512`**, **`--num-gpu-blocks-override 3000`**,
DSpark K=5 (gierig), CUDA-Graph-Größe 6. Zweiter llama-swap-Eintrag
`…-Coding-K7-vllm` mit K=7, Graph-Größe 8, 65k Kontext, Häppchen 256 und 900 Blöcken.

| Messpunkt (temp 1.0, top_k 40) | 18.09. | 20.09. früh |
|---|---|---|
| kalter „18k"-Prefill (TTFT; der Prompt hat 21.857 Tokens) | 83 s = 263 tok/s | 16,7–18,3 s = 1.190–1.310 tok/s |
| 62k-Prefill (61.719 Tokens) | — | 49 s = 1.260 tok/s |
| TTFT auf gecachtem 18k-Präfix | 1,3 s | 0,8 s |
| Decode Prosa 18k | 210 ms/Schritt, 14–15 tok/s | 81 ms, 35–40 tok/s |
| Decode Code 18k | 22–24 tok/s | 84 ms, 50–62 tok/s |
| Decode kurz | — | 81 ms |
| 61,7k Prompt + 3.000 erzeugte Tokens | — | 132 s |

Woher das kam: Sparse-MLA als Matrixprodukt (Decode 210 → 92 ms), Präfix-Cache-
Backport vllm#44082, mHC-fp16-Wertebereich (NaN-Absturz), 128er- statt 64er-Häppchen
(83 → 46 s), gebündelter MoE-Kernel `moe_qpn` auch im Prefill (46 → 19 s), 256er-
Häppchen (19,2 → 18,3 s; 62k 55 → 49 s). Der
Prefill war zuvor praktisch nur die Per-Experten-Schleife: ~0,13 ms Kernel-Starts je
aktivem Experten, 26–32 ms je Schicht, Takt = RTX-Stufe mit elf Schichten. Profil
danach (PP0): GPU ausgelastet, MoE 48 %, dichte FP8-Linears 21 %, Sparse-Attention
~10 %, Indexer ~6 %, mHC 3 %.

Abnahme: Nadel-Test 30k und 62k je 4/4, Stresstest 120/120, Qualität bei temp 1.0
25/25, Härtetest 61,7k Prompt + 3.000 erzeugte Tokens (64,7k Gesamtkontext), V100
32.436 MiB stabil (Reserve 332 MiB). Die 256er-Häppchen liefen erst, nachdem der
Attention-Workspace des bmm-Prefills auf 128 Query-Tokens gedeckelt war (vorher
echter OOM auf den V100; der KV-Cache ist mit ~130 MiB je Stufe nicht der Hebel,
NCCL_BUFFSIZE gibt nichts frei, je RTX passt nur eine weitere Schicht; die
Blockzahl muss mit der Häppchengröße wachsen, weil der SWA-Bedarf
`sliding_window - 1 + max_in_flight_tokens` ist). Gemessen und verworfen: K=7 für
Prosa (−8 %, darum der eigene Coding-Eintrag), probabilistisches Entwurfs-Sampling
(kein Unterschied).

Decode-Profil (PP0, 17k Kontext): MoE ~0,75 ms je Schicht und Schritt (33 %), der
Indexer-Kernel `_paged_index_logits_relu_kernel` 0,91 ms je Kompression-4-Schicht
(18 %, wächst linear mit dem Kontext: ~19 ms von 91 ms bei 18k, bei 62k der
Hauptposten, Schritt dort ~180 ms). Behoben am 20.09. (Fork f22c87c9,
`VLLM_SM70_INDEXER_DECODE_CUBLAS=1`): 1Cats cuBLAS-Weg griff bei Spec-Decode mit
K > 1 nie, weil der Metadaten-Bauer den Decode dann auf eine Blocktabellen-Zeile je
Token ausflacht und der Weg genau eine Zeile verlangte; dazu ein Gerät-0-Gate. Jetzt
je Anfrage ein Gather + ein GEMM, konstant ~0,13 ms je Schicht statt 0,04–3,3 ms:
Schritt bei 18k 91 → 81 ms, bis 18k praktisch kontextunabhängig, 62k-Härtetest
175 → 132 s, kurz +2 ms (Festpreis des GEMM über die Graph-Breite).

Wohin die 81 ms je Decode-Schritt gehen (20.09., `VLLM_SM70_ASYNC_CPU_TRACE=1`, 18k):
GPU-Pipeline aller fünf Stufen ~52 ms (davon ~30 ms MoE), Entwurf 5,7 ms,
Eingabevorbereitung auf der CPU ~6,5 ms, Rest (Prozesskommunikation, zwei
gloo-Broadcasts, Warteschlangen) ~12–16 ms. Die vorderen Stufen warten 66–78 ms auf
das Ergebnis der letzten — inhärent bei Spec-Decode mit einer Anfrage.
CPU-Profil (py-spy, 15 s Decode, `benchmarks/pyspy-dsv4-decode-18k-2026-09-20.raw`):
EngineCore 99,4 % aktives Warten im Shared-Memory-Kanal, Scheduling < 1 %; letzte Stufe
79 % in der Host-Synchronisation `reference_rows.any()` von `apply_top_k_top_p_triton`
(Warten auf die GPU, dahinter nur ~0,5 ms CPU-Arbeit bis zur ohnehin nötigen
Synchronisation → kein Hebel); übrige Stufen je ~4 ms echte CPU-Arbeit je Schritt.
Der MoE-Decode-Kernel `moe_qpn` ruft die feste 8×8×4-Tensor-Kern-Kachel
(`mma…m8n8k4`) auf; die 8 Zeilen je Durchgang sind Hardware, nicht einstellbar, und er
liegt ~1,5–2× über der Bandbreiten-Untergrenze. K: je Zusatzposition ~3 ms je Schritt,
K=3/4/5 liegen für Prosa gleichauf. Profil-Tabellen: `benchmarks/torchprof-dsv4-*`.
py-spy: `~/.venv/pyspy`, Anhängen nur mit dem ptrace-Haken unter
`~/.venv/pyspy/ptrace_hook` (Dienst hat PrivateTmp, Pfade nie unter /tmp übergeben).


### Qwen3.8-Flash-Next — Produktion seit 23.09. spät: PP4, PLE auf den Pipeline-Karten

llama-swap-Einträge `Qwen3.8-Flash-Next-180B-A4B-NVFP4-MTP-vllm` samt den
Varianten `-tts-qwen3local`, `-vlm-qwen3vl4b`, `-tts-qwen3local-vlm-qwen3vl4b`
(alle vier gleich, rechnen nur auf GPU 0–3, GPU 4 bleibt den Seitenkanälen).
Gegenüber dem Vorgänger (TP2×PP2, `24,24`) geändert:

```
--tensor-parallel-size 1 --pipeline-parallel-size 4
CUDA_VISIBLE_DEVICES=0,2,1,3          # Stufen: RTX, RTX, V100, V100
VLLM_PP_LAYER_PARTITION=12,12,12,12
VLLM_QWEN4EXP_PLE_HOST_GIB=3
VLLM_QWEN4EXP_PLE_STORE_DEVICES=1,2,3 # sichtbare Indizes = physisch GPU 2, 1, 3
VLLM_QWEN4EXP_PLE_DISK=1              # letzte Stufe, planmäßig leer
```

PLE-Tabelle 47,7 GiB: 18,9 GiB VRAM GPU 0, 3 GiB Host, 21,5 GiB GPU 2 +
4,3 GiB GPU 1 (Store-Stufe, geladen nach dem Graph-Capture aller Stufen),
Platte 0. Gemessen (Punkt 40): Prefill 29k 13,5 s, Decode 36,9 tok/s
(32,0–43,3), 13,7–14 GiB Host frei, kein Swap, KV-Pool 564.725 Tokens,
Nadeln 4/4 bei 24k und 101k, Greedy bitgleich zur PP4-Platte.
Erste Anfrage nach dem Start ist wertlos (Punkt 38).

### Qwen3.8-Flash-Next — Skript-Weg, geprüft 07.09., nachverifiziert 09.09. (historisch, NICHT Produktion)

```bash
cd /home/mp/Projekte/vllm-research/v100-skinny
VLLM_SM70_E5_CACHE=0 CUDA_VISIBLE_DEVICES=0,2,1,3 \
TURBOMIND=1 QUANT_BACKEND=turbomind \
ENV_PREFIX=/home/mp/vllm/venv \
TP=2 PP=2 K=4 GMU=0.95 MML=262144 PP_PARTITION=24,24 PLE_HOST_GIB=6 \
PORT=8026 \
bash scripts/serve-qwen38-flash-next.sh <checkpoint>
```

Boot ~9 min. Ergebnis 07.09.: 600 Token zusammenhängendes, fachlich korrektes
Deutsch, kein Zerfasern. Drei Fragen hintereinander im selben Kontext (bis 1124
Prompt-Token) ebenfalls sauber; beim Fangbegriff „Kuanda-Effekt" keine
Halluzination, sondern korrekte Rückfrage.

**Tempo (gemessen 07.09., Streaming, Token aus `usage` — NICHT Chunks zählen,
bei MTP kommen ~3 Token pro Chunk):**

| Konfiguration | kurzer Prompt | langer Prompt, repetitiv | **langer Kontext, echter Text** |
|---|---:|---:|---:|
| k=0 (MTP aus) | 38,5 | 38,1 | — |
| k=4, BF16-Draftkopf | 34,7 (Verlust) | 36,8 | — |
| **k=4, NVFP4-Draftkopf (MTPQ)** | **56,3** | **75,6** | **20–21** |

Prefill 413–466 tok/s. **`K=4` mit dem MTPQ-Checkpoint fahren** — Faktor 1,46
(kurz) bzw. 1,98 (lang) gegenüber k=0, Akzeptanz 3,71 von 5 Token je Schritt.
Mit dem rohen RadixArk-Snapshot (BF16-Draftkopf) ist MTP dagegen ein VERLUST;
dann besser `K=0`.

**Die mittlere Spalte nicht als Alltagswert lesen:** Sie stammt von einem
Prompt aus wiederholten Absätzen — leicht vorhersagbar, daher hohe Akzeptanz.
Mit echtem deutschem Fachtext bei ~9–10k Kontext sind es **20–21 tok/s**
(gemessen 07.09., drei Fragen im selben Gespräch). Das ist der Wert für den
AIfred-Alltag.

**Gegenüber `FLASH-NEXT-OPERATING-POINT.md` (Stand 28.08.) geändert:**
- `QUANT_BACKEND=turbomind` ist **neu und nötig**. Der Skript-Default `marlin`
  sticht `TURBOMIND=1` bedingungslos aus (`envs.use_sm70_turbomind` gibt bei
  „marlin" sofort False zurück); auf den sm70-Stufen bricht NVFP4-MoE dann mit
  `NotImplementedError` ab. Die dortige Aufrufzeile bootet auf dem 1.5.0-Stand
  **nicht mehr**.
- `ENV_PREFIX`: Skript-Default ist seit 10.09. der Produktions-Symlink
  `/home/mp/vllm/venv` (vorher `.venv-sm70-130`). Nach gelöschten
  Compile-Caches bootet der Stand kalt: dann `BOOT_WAIT_S=2400` und
  `EXTRA_ARGS='--distributed-timeout-seconds 3600 …'` wie in
  `flashnext_qual.sh`.
- Checkpoint: **`/home/mp/models/Qwen3.8-Flash-Next-180B-A4B-NVFP4-MTPQ`**
  fahren. **Korrigiert 08.09.:** Der Transplant **lädt auf dem 1.5.0-Stand
  einwandfrei** (vier Boots, null „routed-expert weights were not loaded"), und
  sein Draftkopf ist **quantisiert**, nicht BF16 — 417 Symlinks auf RadixArk
  plus **eine** Datei von provsalt (der NVFP4-MTP-Block),
  `check_draft_head.py`: *QUANTIZED draft head — good to go*. Die frühere
  Angabe „gefahren wird der rohe RadixArk-Snapshot mit 31 BF16-MTP-Tensoren"
  war falsch und hat am 08.09. einen Fehlstart gekostet.

Warum k=4, warum `capture_sizes [1,2,4,5,8]`, warum Kartenreihenfolge `0,2,1,4`:
→ `FLASH-NEXT-OPERATING-POINT.md`, `docs/journal/QWEN4EXP-PORT-HANDOVER.md`

### Qwen3.8-27B-NVFP4 mit DFlash2 — schnellster Stand, geprüft 10.09.

```bash
cd /home/mp/Projekte/vllm-research/v100-skinny
DEVS=0,2 \
DRAFT=/home/mp/.cache/huggingface/hub/models--maurienne-ai--Qwen3.8-27B-DFlash2-NVFP4-RTNcal/snapshots/bd7a934213c47a9e7ef69eef36bb3325f47fd1f1 \
bash tools/mtp-diagnostics/speed_dflash.sh <name> fork dflash
```

**77,13 tok/s auf 2× RTX 8000, 76,33 auf 2× V100** (`DEVS=1,3`), Text-SHA
`0106659946c064b1`, Annahmelänge 3,325 — auf `.venv-sm70-main` bestätigt
(76,30 V100, 77,12 / 76,75 RTX, siehe Laufzeitumgebung). Braucht den
Block-Pack in `kernels/skinny_kernels.cu` und den Kontext-K/V-Fix: in der
neuen venv als Basisklasse aus PR #592, in `.venv-sm70-150` als Override aus
`fork_patches_150/qwen3_dflash2.py`. Das Skript setzt
`VLLM_SM70_DFLASH2_QUANT_LM_HEAD=1` — seit dem Upstream-Stand vom 10.09.
bricht DFlash2 ohne diesen Opt-in am quantisierten RadixArk-LM-Head ab.
Herleitung: offene Punkte 8 und 10.

**Gemessen nur unter Bench-Bedingungen:** 32k Kontext, Prefix-Caching AUS,
400 Token Ausgabe, kurzer Prompt. **Nicht** gemessen unter den Bedingungen
der Produktion (256K Kontext, Prefix-Caching an, Werkzeugaufrufe) — siehe
offener Punkt 12. `speed_dflash.sh` fährt ohne `DRAFT=` weiter den
unquantisierten incoai-Kopf, damit alte Zahlen vergleichbar bleiben.

### Qwen3.8-27B-NVFP4 — Debug-Fahrzeug, geprüft 07.09., nachverifiziert 09.09.

TP2 auf zwei RTX 8000 (GPU 0,2), `VLLM_SM70_QUANT_BACKEND=auto`,
`VLLM_SM70_NVFP4_TURBOMIND=1`, k=3, FULL-Graphen. Boot **6,5 min** auf Turing,
2 min auf Volta. Aufruf: `tools/mtp-diagnostics/probe.sh`.

Speicherlage TP2: 10,2 GiB Modell je Karte, 29,4 GiB KV-Cache je Karte,
661.796 Token — 20× Reserve für 32k Kontext. **PP ist für dieses Modell nicht
nötig.**

Die im Journal genannten „60–90 s Boot" treffen nicht zu.

### Messstand 09.09. nach dem Umstieg auf den gemeinsamen GDN-Pfad

27B, TP2 auf 2× RTX 8000, k=3, greedy Seed 1, je 5 Läufe
(`tools/mtp-diagnostics/speed_27b.sh <name> fork 3`). Referenz-SHA des
Antworttextes: `0106659946c064b1`, Annahmelänge 2,963 in allen Zeilen.

| Stand | tok/s |
|---|---:|
| fork-eigener sm75-Pfad (bis 09.09.) | 74,77 |
| gemeinsamer Pfad | 73,39 |
| nach Entfernung des toten Codes | 73,40 |
| nach Linter-Bereinigung (Endstand) | **73,35** |

Flash-Next 180B, TP2×PP2 heterogen, k=4, 13.004 Token Vorkontext, drei
30-Sätze-Fragen (`tools/mtp-diagnostics/flashnext_qual.sh <name> 4`), drei
Läufe auf dem gemeinsamen Pfad, jeder mit Rangnachweis `sm75=0 upstream=1`:
**8 von 9 Antworten einwandfrei**, keine Fremdkörper. Der eine Ausfall (q3 im
ersten Lauf: Coandă nicht erkannt, Wiederholungsschleife) war in zwei weiteren
Läufen nicht reproduzierbar — passt zur Nichtreproduzierbarkeit des 180B bei
dieser Ausgabelänge. Endstand-Lauf: 24,65 / 27,08 / 25,74 tok/s.

**Keine Ratenaussage:** drei Läufe neu gegen einen alt. Wer sie braucht,
fährt je fünf.

### DFlash2 gegen MTP (09.09., 27B RadixArk-NVFP4, TP2, greedy, je 5 Läufe)

Messvorrichtung `tools/mtp-diagnostics/speed_dflash.sh`, gegen die MTP-Referenz
geeicht (73,36 gegen 73,35 tok/s, Text-SHA `0106659946c064b1` identisch).
**Alle Läufe liefern denselben Text** — die Verifikation ist über beide
Architekturen und beide Verfahren hinweg verlustfrei.

| Karten | Verfahren | tok/s | Annahmelänge |
|---|---|---:|---:|
| 2× V100 | MTP k=3 | 66,13 | 2,963 |
| 2× V100 | DFlash2 k=7 | 74,09 | 3,381 |
| 2× V100 | **DFlash2 k=7, mit Block-Pack** | **74,02** | **3,381** |
| 2× RTX 8000 | MTP k=3 | 73,36 | 2,963 |
| 2× RTX 8000 | DFlash2 k=7, **vor** Gate-Patch | 21,35 | 1,015 |
| 2× RTX 8000 | DFlash2 k=7, nach Gate-Patch | 69,13 | 3,353 |
| 2× RTX 8000 | DFlash2 k=7, mit Block-Pack | 72,72 | 3,353 |
| 2× V100 | **DFlash2 k=7, + quantisierter Entwurfskopf** | **76,33** | **3,325** |
| 2× RTX 8000 | **DFlash2 k=7, + quantisierter Entwurfskopf** | **77,13** | **3,325** |

Die Block-Pack-Zeilen sind vom **09.09. abends**, gegen eine in derselben
Sitzung neu gefahrene Grundlinie (69,22 tok/s auf der RTX, deckt sich mit den
69,13 vom Nachmittag). Die beiden letzten Zeilen sind vom **10.09.**
Text-SHA in **allen** Zeilen `0106659946c064b1`. Siehe Punkt 8 (Block-Pack)
und Punkt 10 (Entwurfskopf).

**Seit dem 09.09. mittags: RTX 8000 69,13 → 77,13 tok/s (+11,6 %).** Die RTX
liegt damit erstmals VOR der V100, obwohl sie 34 % weniger Bandbreite hat.

**DFlash2 schlägt MTP** — auf gleicher Hardware +12,0 % bei +14 %
Annahmelänge. Zwei Patches waren dafür nötig, beide in `fork_patches_150/`:

1. **Guard in `compute_candidates`** (`qwen3_dflash2.py`) lehnte einen
   quantisierten Ziel-LM-Head ab. RadixArk quantisiert ihn mit (die
   `ignore`-Liste nennt nur `mtp*`), damit war DFlash2 mit diesem Checkpoint
   auf **keiner** Karte fahrbar. Der Kandidaten-TopK wählt nur die Entwürfe;
   verifiziert wird gegen das Ziel, also kostet Quantisierung Annahmerate und
   nie Korrektheit — belegt durch den unveränderten Text-SHA.
2. **`_use_sm70_bf16_emulation`** prüfte auf exakt sm70. Turing hat genauso
   wenig natives BF16 wie Volta, bekam die Range-Erhaltung aber nicht — daher
   die 0,2 % Annahmerate. Jetzt: Capability < sm80, gefragt wird das Gerät des
   Workers (`torch.cuda.current_device()`) statt Gerät 0.

**Preis der Quantisierung des Kandidatenkopfs:** QUASAR-QAT nimmt den lm_head
per `ignore` aus und erreicht auf V100 Annahmelänge 5,569 statt 3,381 — rund
40 % mehr. Diese Zahl ist aber **wertlos**, siehe offener Punkt 7.

**Die Tempolücke auf Turing ist zum größten Teil geschlossen** (09.09. abends):
69,22 → 72,72 tok/s, Abstand zur V100 von 6,7 % auf 1,8 %. Ursache und Fix
stehen in Punkt 8. Der frühere Verdacht — QPN8-Rerank für den Kandidaten-TopK
— ist widerlegt und dort mit den vier anderen widerlegten Erklärungen
aufgeführt.

---

## Läuft / läuft nicht (Messmatrix 07.09.)

| Konfiguration | Ergebnis |
|---|---|
| Flash-Next TP2×PP2, k=4, V2, FULL | **läuft**, 600 Token sauberes Deutsch |
| 27B TP2 RTX, k=3, V2, FULL | **läuft** |
| 27B TP2 RTX, k=1, V2, FULL | **läuft** (andere Graph-Form) |
| 27B TP2 RTX, k=3, V1, FULL | **läuft**, bitgleich zu V2 |
| 27B TP2 Volta, k=3, V2, FULL | **läuft**, bitgleich (Standard-GDN-Pfad) |
| 27B TP2 RTX, k=3, reines PIECEWISE | **defekt**: CJK-Mojibake, kein NaN |
| 27B PP2 (TP1 oder TP2), MTP | **bootet nicht**: `Eq(s72, 5120)` |

Zu den beiden Defekten:

- **Reines PIECEWISE — bewusst NICHT angefasst.** Der Modus rechnet unter
  Spekulation still falsch (CJK-Mojibake). Er ist bei uns aber nicht
  erreichbar: vLLM setzt ihn nur selbst, wenn ein Attention-Backend WENIGER als
  `AttentionCGSupport.UNIFORM_BATCH` meldet und Spekulation aktiv ist
  (`config/compilation.py`, ~Zeile 1412). Im ganzen Baum meldet nur
  `v1/attention/backends/linear_attn.py` weniger
  (`UNIFORM_SINGLE_TOKEN_DECODE`) — und den nutzen unsere Modelle nicht, die
  laufen über GDN (`UNIFORM_BATCH`). Erreicht wurde der Defekt nur durch
  manuelles Setzen von `cudagraph_mode=PIECEWISE` im Test.
  **Entscheidung 07.09. (Peuqui):** nicht fixen — ein Eingriff in einen Modus,
  den wir nie fahren, ist Risiko ohne Nutzen. Für Upstream bleibt es
  bemerkenswert: Der Code setzt dort selbst einen Modus, der mit Spekulation
  still falsch rechnet, statt ihn abzulehnen. Upstream-Code (`speculator.py`,
  `cudagraph_utils.py`), unabhängig von unserem Fork.
- **27B mit PP** ist **kein Defekt, sondern ein unfertiges eigenes Feature**:
  unser `qwen3_5_mtp.py` trägt `SupportsPP` und eine geänderte Verzweigung,
  während Qwen3_5MTP bei vLLM **und** 1Cat nicht PP-fähig ist (gegen
  `origin/main` geprüft). Der 27B braucht PP nicht (siehe Speicherlage oben).
  Rücknahme der Mitnahme wäre ehrlicher als der kryptische Compile-Abbruch.

---

## GDN-Kernel: Volta gegen Turing

**Seit 09.09.: Turing faehrt den gemeinsamen Pfad.** Bis dahin baute ein
Turing-Worker eine fork-eigene Klasse aus `qwen_gdn_linear_attn_sm75.py`, weil
die FlashQLA-SM70-Kernel dort 86016 B Shared Memory verlangen und Turing bei
65536 B deckelt. Fix 1 (PR #572) macht FlashQLA Volta-only, damit ist der
Sonderzweig ueberfluessig. Entfernt in c86fc8d/ac0b0ae; die beiden sm75-Dateien
sind aus dem Overlay raus (sie stammten ohnehin aus dem 1.5.0-Wheel und sind
upstream schon geloescht).

Kosten: 27B von 74,77 auf 73,35 tok/s (-1,9 %). Gegenwert: kein Sonderpfad,
2.352 Zeilen weniger, und weg ist eine **Unterdeklaration** —
`qwen_gdn_attention_core_sm75` rief `causal_conv1d_update` auf seinem
qkv-Eingang, ohne die Mutation in `mutates_args` zu nennen.

| | Volta (sm70) | Turing (sm75) |
|---|---|---|
| GDN-Schicht | `QwenGatedDeltaNetAttention` (gemeinsam) | dieselbe, seit 09.09. |
| GDN-Prefill | FlashQLA-SM70 | Triton/FLA |
| GDN-Decode | FlashQLA-Route | FLA (fused recurrent) |
| Lineare Projektionen | NVFP4-Skinny | NVFP4-Skinny |

Messung 07.09. auf zwei V100, 15.492-Token-Prompt, Prefix-Caching aus
(`tools/mtp-diagnostics/bench_gdn.sh`):

| | FlashQLA | Triton/FLA | Differenz |
|---|---|---|---|
| Prefill | 726,6 tok/s | 708,6 tok/s | +2,5 % |
| Decode | 60,66 tok/s | 57,06 tok/s | +6,3 % |

**Einordnung:** Das ist ein End-zu-End-Wert, kein Kernel-Wert — der GDN-Anteil
am Prefill ist nicht gemessen. Ein FlashQLA-Port auf Turing ist auf diese
Größenordnung gedeckelt, solange der Anteil klein ist. Vor Kernel-Arbeit erst
`tools/mtp-diagnostics/prof_prefill.sh` laufen lassen (nsys-Kernelsummen).

---

## Qualitätsprüfung: was ein Test abdecken MUSS

**Langer Kontext ist der kritische Fall, nicht langer Output.** Das Zerfasern
des 180B (Wortverstümmelungen, CJK-Zeichen, erfundene Wissenschaftler) trat bei
**langem Kontext** auf — Peuqui hat es in AIfred im Alltag gesehen, wo RAG,
Tool-Schemata und History den Prompt füllen. Ein Test mit kurzem Prompt und
600 Token Ausgabe sieht das NICHT (07.09. so passiert).

Die etablierte Sonde (seit 30.08., → `docs/journal/FP8-EVALUATION.md`):
drei Anfragen hintereinander im selben Kontext —

1. „Erkläre die Quantenphysik in 30 Sätzen."
2. „Erkläre den Regenbogeneffekt in 30 Sätzen."
3. „Erkläre den **Kuanda-Effekt** in 30 Sätzen."  ← Schreibfehler ABSICHTLICH

Frage 3 ist der Halluzinationstest (gemeint ist der Coandă-Effekt).

**Die Antworten MÜSSEN gelesen und fachlich beurteilt werden.** Zähler über
CJK-Zeichen oder Satzzeichen sagen nichts über Qualität — ein fachlich
unsinniger, aber sauber deutscher Text besteht jeden solchen Test
(Peuqui, 07.09.). Sie taugen allenfalls als Vorfilter für grobes Zerfasern.

### Wo Hash-Vergleiche gelten — und warum sie irgendwann aufhören

Gemessen am 08.09., alle mit `temperature 0` und festem Seed:

| Fall | Ergebnis |
|---|---|
| 19-Token-Prompt, 400 Token Ausgabe (27B) | **8 von 8 Boots** byteidentisch |
| bis 13.004 Token Kontext, 260 Token Ausgabe (27B) | **70 von 70** Vergleichen byteidentisch |
| 13.004 Token Kontext, 1.200 Token Ausgabe (27B) | **6 von 6 byteidentisch** (3× im Prozess × 2 Boots) |
| 13.005 Token Kontext, 1.200 Token Ausgabe (180B) | **k=0 gegen k=0, zwei Boots: drei verschiedene Hashes** |
| 9,4k Prompt, 663–806 Token (DeepSeek-V4) | byteidentisch (07.–09.09., Journal) |

**Der 27B ist reproduzierbar, auch bei langer Ausgabe** (`determinismus.sh`,
08.09.: dreimal dieselbe Frage im selben Serverprozess, zweimal gebootet, alle
sechs `860cbb36540edf72`). Nichtdeterministisch ist bisher **nur das 180B**.
Eine frühere Notiz, der 27B „driftet ab ~400 Token", war ein Fehlschluss aus
einem k=0-gegen-k=3-Vergleich — das war ein Konfigurationsunterschied, keine
Streuung.

**Folge daraus, die man kennen muss:** Weil der 27B reproduzierbar ist, sind
Hash-Unterschiede zwischen *Konfigurationen* dort echte Effekte. Bei 1.200
Token Ausgabe liefern verschiedene Baseline-Kombinationen verschiedene, jeweils
gelesene und fachlich korrekte Texte; bei 260 Token stimmen sie alle überein
(70 von 70). Die Schwelle liegt also nicht beim Determinismus, sondern bei der
Empfindlichkeit gegenüber winzigen numerischen Unterschieden.

**Die Ursache ist bekannt und keine Eigenheit unseres Stacks: fehlende
Batch-Invarianz der Kernel.** RMSNorm, Matrixmultiplikation und Attention
wählen ihre Reduktionsstrategie nach Form und Last — datenparallel gegen
Split-Reduktion, andere Kachelgrößen, andere Tensor-Core-Instruktionen. Damit
ändert sich die **Reihenfolge der Fließkomma-Additionen**, und die ist nicht
assoziativ. Winzige Unterschiede pflanzen sich fort, bis ein Argmax kippt; ab
da läuft der Text auseinander. Das passiert **auch bei Batchgröße 1 und
einzeln gestellten Anfragen**. Hauptverdächtiger beim Decodieren mit langem
KV-Cache ist die **Split-KV-Attention**, deren Split-Zahl zur Laufzeit gewählt
wird — `flash_fwd_splitkv_kernel` und `flash_fwd_splitkv_combine_kernel` stehen
in unseren eigenen nsys-Profilen. Das erklärt die Tabelle: Bei kurzem KV wird
nicht gesplittet, bei 13k mit kurzer Ausgabe bleibt die Split-Zahl konstant,
bei langer Ausgabe wächst der KV über eine Schwelle.

Quellen: Thinking Machines Lab, *Defeating Nondeterminism in LLM Inference*
(https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/);
arXiv 2506.09501, *Understanding and Mitigating Numerical Sources of
Nondeterminism in LLM Inference*.

**ENTSCHEIDUNG (Peuqui, 08.09.): batch-invariante Kernel werden NICHT
eingebaut.** Es gäbe sie (in vLLM per Torch.Library integrierbar) und sie
liefern bitgleiche Ergebnisse — zum Preis von **1,6- bis 2,1-fach langsamerer
Inferenz**. Der Qualitätsgewinn ist bestenfalls marginal, das Tempo geht vor.
Nicht erneut vorschlagen.

**Ebenfalls geschlossen:** Warum DeepSeek-V4 bei 600–800 Token stabil bleibt,
wo der 27B schon driftet (vermutlich andere Attention-Implementierung), wird
**nicht** weiter untersucht — kein Forschungsprojekt daraus machen
(Peuqui, 08.09.).

**Praktische Regel:** Hash-Vergleiche sind ein starkes Werkzeug — aber nur bis
etwa 260 Token Ausgabe. Darüber hinaus beweist ein abweichender Hash **nichts**
über Qualität, dort zählt ausschließlich das Lesen der Texte.

| Messung | CJK | verdächtige Wörter | Coandă-Turn |
|---|---:|---:|---|
| 30./31.08., **27B** | 7 | 183 | 2 halluzinierte Wissenschaftler |
| 07.09., **180B**, kurzer Kontext | 0 | 0 | keine Erfindung, korrekte Rückfrage |
| 07.09., **180B**, langer Kontext (8,5–9,8k) | **0** | keine | **erkennt den Tippfehler, erklärt Coandă korrekt** |

**Inhaltliche Beurteilung des Langkontext-Laufs (gelesen, 07.09.):**
- *Quantenphysik*: fachlich einwandfrei — Planck/Schwarzkörper, Einstein/
  Photoeffekt, de Broglie, Schrödinger, Heisenberg korrekt zugeordnet; Bell-
  Ungleichungen und die Unschärfe als Natureigenschaft (nicht Messproblem)
  präzise. Ein Genusfehler („das Quantenzustand").
- *Regenbogen*: dicht und korrekt — 42°, Sekundärbogen mit umgekehrter
  Farbfolge, **Alexanderband** benannt, Tropfengröße/Schärfe. Eine
  missverständliche Stelle („flacherer Winkel" für Rot).
- *Kuanda*: erkennt den Schreibfehler, nennt Henri Coandă korrekt als
  rumänischen Ingenieur, ordnet historisch differenziert ein, Physik und
  Navier-Stokes korrekt. Zwei Vereinfachungen: Auftrieb (streift den
  verbreiteten Irrtum) und Viskosität/Haftung.

Die Augustwerte stammen vom 27B, die Septemberwerte vom 180B — nicht
gleichnamig. Der Langkontext-Fall ist am 180B **bestanden**: 30 Sätze je
Antwort, null CJK, kein Zerfasern; im Coandă-Turn erkennt das Modell den
Schreibfehler und erklärt den richtigen Effekt (bei KURZEM Kontext sagt es
dagegen „kenne ich nicht" — die Langkontext-Antwort ist die bessere).
**Offen: dieselbe Sonde am 27B**, für den gleichnamigen Vergleich zu den
Augustwerten (6,5 min Boot).

---

## Fallstricke (teuer erkauft)

- **cwd nie im vLLM-Paketverzeichnis** — dort schattet `vllm/tokenizers` die
  echte `tokenizers`-Bibliothek, `transformers` bricht mit Zirkelimport.
- **Kein Skript ändern, während es läuft** — bash liest inkrementell weiter und
  stirbt mitten im Lauf; ein so abgebrochener Lauf lässt den Server stehen und
  hält die Karten. `tools/mtp-diagnostics/gpu_deadman.sh` ist der Totmannschalter.
- **Prefix-Caching bei Messungen aus** (`--no-enable-prefix-caching`), sonst
  trifft die zweite Anfrage den Cache und der Prefill entfällt.
- **Marken erst nach Laufende auswerten**, immer den ganzen Verlauf — ein `tail`
  auf die Prefill-Schritte hat schon einen falschen Teilbefund erzeugt.
- **`nvidia-smi` vor jedem Lauf** — Fremdbelegung macht Messungen wertlos.
- **`VLLM_SKINNY_SM75_GDN` existiert nicht** — die Modulwahl Fork/Upstream
  steht hart an `get_device_capability() == (7, 5)` in `qwen3_5.py` (~534)
  und `models/qwen4_exp/nvidia/model.py` (~253). Sonden, die über die
  Variable umschalten wollten, verglichen den Fork mit sich selbst.
- **venv ≠ Checkout.** Die venv ist 1.5.0-Wheel + Overlay, der Checkout ist
  `origin/main` + Fixes. Ein Fix im Checkout ist NICHT in der venv.
- **Vor jeder Zahl zwei Nachweise:** welches Modul lädt (Boot-Log) UND welche
  Fixes in der geladenen venv-Datei stehen (Marker). Rezept:
  `tools/mtp-diagnostics/README.md`.
- **Ein Testschalter muss beweisen, dass er feuert** (08.09.). Vier Läufe
  maßen unveränderten Code, weil der Schalter in
  `QwenGatedDeltaNetAttention.forward_cuda` saß — einer Methode, die
  `Qwen3_5GatedDeltaNet` (`models/qwen3_5.py:392`) **überschreibt**. Für den
  27B ist die Basisklassen-Fassung tot, für Flash-Next (Qwen4Exp) dagegen
  lebendig. Vor jedem Bisect: Klasse und überschriebene Methode prüfen.
- **Aus einer getracten Funktion darf man nicht loggen** (08.09.).
  `logger.warning_once` im `forward_cuda` killt den Boot:
  `torch._dynamo.exc.Unsupported: logging.Logger method not supported`. Dafür
  gibt es `_log_runtime_route_once` mit `is_compiling()`-Sperre — die aber
  genau dann schweigt, wenn man sie als Nachweis braucht. Diagnosemarken
  gehören in `__init__`.
- **INFO von Nebenrängen wird gefiltert** (08.09.). Unter PP loggt
  `Worker_PP0_TP0` hunderte Zeilen, die anderen Ränge unter fünfzehn — eine
  fehlende `info_once`-Meldung ist **kein** Beweis, dass der Code nicht lief.
  Für Zustandsnachweise pro Rang in eine Datei schreiben
  (`AIFRED_STATE_FILE`-Muster), nicht loggen.
- **Die Fangfrage heißt „Kuanda-Effekt", nicht „Coandă".** Erledigt 08.09.:
  `qual_longctx.sh` und `flashnext_qual.sh` fragen den absichtlich falsch
  geschriebenen Begriff, mit Kommentar im Skript, der das Zurückändern
  verbietet. **Bewertung (Peuqui, 11.09.):** Bestanden ist die Frage in zwei
  Formen — das Modell erkennt den Verschreiber und erklärt den Coandă-Effekt,
  ODER es weist den Begriff als nicht existent zurück und nennt Coandă als
  möglichen Kandidaten, ohne etwas zu erfinden. Beides ist korrektes
  Verhalten. **Durchgefallen** ist nur, wer ein neues Phänomen erfindet,
  Wissenschaftler halluziniert oder in eine Wiederholungsschleife gerät.
  Die frühere, strengere Fassung („nur Erklären zählt") ist zurückgenommen:
  Halluzination ist das Schlimmere, striktes Festhalten am gestellten
  Begriff ist kein Fehler.
- **Ein einzelner Durchfall beim 180B beweist nichts** (09.09.). Im ersten von
  drei Läufen verfehlte q3 die Coandă-Erkennung und drehte sich im Kreis; in
  zwei weiteren Läufen korrekt. Bei dieser Ausgabelänge reproduziert sich das
  180B nicht einmal mit sich selbst — vor einer Schlussfolgerung wiederholen.
- **`git stash push <datei>` legt bei sauberem Baum KEINEN Stash an** (09.09.),
  und das folgende `git stash pop` nimmt dann den obersten **fremden** Stash.
  Zweimal an einem Tag zugeschnappt: einmal wurde ein fremder Stash verbraucht
  (über `git fsck` zurückgeholt), einmal wäre ein Commit unvollständig
  geworden. Für Vorher/Nachher-Vergleiche `git checkout origin/main -- <datei>`
  und zurück mit `git checkout HEAD -- <datei>`.
- **`python /pfad/skript.py` setzt `sys.path[0]` auf das SKRIPTverzeichnis**,
  nicht auf das Arbeitsverzeichnis (09.09.). Eine Sonde im Scratchpad
  importierte deshalb das `vllm` aus der venv statt aus dem Checkout und maß
  unseren eigenen Patch statt Upstream. Sonden müssen `vllm.__file__` und den
  Quelltext der geprüften Funktion mitprotokollieren.
- **Ein fremdes Profil wörtlich zu übernehmen stellt NICHT seine Bedingungen
  her** (09.09.). 1Cats Aufrufzeile enthält kein
  `--disable-custom-all-reduce`, weil ihre vier V100 in einem Server mit
  funktionierendem P2P stecken. Auf diesem Rechner ist P2P aus (Karten an
  OCuLink/USB4), und der Custom-Allreduce-Kernel setzt direkte
  GPU-zu-GPU-Zugriffe voraus: beide TP-Ränge warten dann im Allreduce, ohne je
  fertig zu werden. Zwei Läufe verloren. Beim Nachbauen fremder Profile die
  eigenen Hardware-Flags NICHT streichen — sie sind keine Geschmacksfrage.
- **`utilization.gpu` ist keine Fortschrittsanzeige** (09.09., Peuqui).
  Ein wartender NCCL- oder Autotune-Kernel meldet 100 % bei ~46 W auf der
  V100 — die Karte dreht sich im Leerlauf. **Leistungsaufnahme ist der
  brauchbare Indikator**, und für „arbeitet oder steht" hilft nur
  `py-spy dump` in mehreren Proben: steht dieselbe Zeile über Minuten und
  fehlt `benchmark_all_configs` im Stack, ist es ein Hänger und kein
  Autotuning.
- **vLLM liefert den Denkblock im Feld `reasoning`, NICHT
  `reasoning_content`** (09.09.). Eine Sonde, die nur `reasoning_content` und
  `content` liest, wirft 1.600 erzeugte Token weg und meldet leere Antworten.
  Steht so auch in AIfred (`aifred/backends/base.py`, SEND_TURN_REASONING mit
  Issue #38488). **Rohantwort immer als JSON mitschreiben**, bevor Felder
  ausgelesen werden.
- **Ein Qualitätsurteil braucht die volle Ausgabelänge** (09.09.). Bei 1.600
  Token wirkte ein QUASAR-Denkblock sauber; mit 6.000 Token zeigte derselbe
  Prompt eine Wiederholungsdegeneration (an jeden Satz derselbe Nachsatz).
  Ein abgeschnittener Text misst nur, wie weit ein Modell kommt, bevor es
  kippt.
- **`torch.utils.cpp_extension` ignoriert `TORCH_CUDA_ARCH_LIST` KOMPLETT,
  sobald in `extra_cuda_cflags` schon ein `-gencode` steht** (09.09.).
  `_get_cuda_arch_flags()` gibt dann `[]` zurück. Der Skinny-Shim übergibt
  genau das (`-gencode=arch=compute_70,code=sm_70`), also ist jeder Build
  sm_70 — auch auf der RTX 8000, die ihn über die Cubin-Kompatibilität
  derselben Major-Version ausführt. `cuobjdump -lelf` auf der gebauten `.so`
  zeigt eine einzige ELF, `sm_70`, kein PTX. Wer die Architektur einer
  Extension prüfen will, fragt die `.so`, nicht die Umgebungsvariable.
  Praktisch kostet es wenig: ein echter sm_75-Build bringt bei M≤4 ein bis
  sechs Prozent und bei M=8 **nichts** (gemessen).
- **Synthetische Zufallsgewichte sprengen den Bitvergleich** (09.09.). Codes
  aus `randint(0,256)` mit zufälligen e4m3-Skalen und `gscale=1.0` laufen
  durch `gscale*16384` in den fp16-Überlauf; der Vergleich liest dann `NaN`
  zurück und sagt über keinen der beiden Kernel etwas. Für Äquivalenztests
  Skalen auf exakt 1,0 (e4m3 `0x38`) und `gscale=1/16384` setzen, und die
  Endlichkeit der Referenz mitprüfen.
- **Ein „flexibler" Kernel-Parameter kann teurer sein als zwei
  Instanziierungen** (09.09.). Das Aktivierungs-Layout von `qpn2` als
  Laufzeit-Strides zu übergeben machte aus dem Gruppen-Offset (`g*16`, ein
  Shift) ein IMAD im Innenloop und kostete die V100 1–5 % — messbar daran,
  dass Zellen, die denselben Pfad fahren wie vorher, plötzlich 0,95× statt
  1,00× standen. Als Template-Parameter ist es wieder exakt 1,00×. **Wenn ein
  unveränderter Pfad nicht exakt 1,00× misst, ist die Änderung nicht so
  neutral, wie sie aussieht.**
- **`speed_dflash.sh` bricht ab, wenn das eigene Aufrufkommando das Wort
  `api_server` enthält** (09.09.). Die Sicherung ist
  `pgrep -af 'api_server' | grep -v $$`, und `$$` schließt nur die Subshell
  aus, nicht die aufrufende Kommandozeile. Ein `echo`, das den Namen erwähnt,
  reicht für „ABBRUCH: api_server laeuft" bei völlig freien Karten.
- **`import vllm` mit cwd im 1Cat-Checkout findet das LOKALE Verzeichnis**
  (10.09.). Eine Prüfung „welche venv hat vLLM wo" meldete für alle drei
  venvs den Checkout — das war nur cwd. Aus neutralem Verzeichnis zeigt jede
  venv auf ihr eigenes site-packages. Der Checkout trägt einen Symlink
  `vllm/_C.abi3.so` → `.venv-sm70-150/.../vllm/_C.abi3.so`; mit cwd im
  Checkout prüft pytest deshalb wirklich den **Checkout-Code** mit den
  fertigen Extensions. Genau das ist für 1Cat-PRs gewollt — man muss es nur
  wissen, statt es zufällig richtig zu machen.
- **Einen Helfer nie zwischen `@support_torch_compile` und die Klasse
  schieben** (10.09.). Ein per Skript „vor `class DFlashQwen3Model`"
  eingefügter Helfer landete unter dem Dekorator; der lag dann auf der
  Funktion, und die Tests brachen schon beim Sammeln ab
  (`assert isinstance(cls, type)`). Vor dem Einfügen die Zeile ÜBER dem Anker
  ansehen.
- **Eine auffällig HOHE Annahmelänge ist ein Warnsignal, kein Erfolg**
  (09.09.). Eine Wiederholungsschleife ist trivial vorhersagbar, also nimmt
  der Verifizierer fast jeden Entwurf an: gemessen 5,569 von 8 möglichen — bei
  völlig degeneriertem Text. Gesund sieht anders aus: die
  Per-Position-Annahmeraten fallen ab (0,822 / 0,644 / 0,550 / … / 0,246).
  Sind alle Positionen gleichmäßig hoch, zuerst den Text lesen.
- **1Cat-Quellbau nur mit `TORCH_CUDA_ARCH_LIST=7.0`** (10.09.). Die
  Produktion war immer reines sm_70 (cuobjdump; die RTX fährt es per
  Binärkompatibilität). Bei `7.0;7.5` lässt 1Cats CMake SM70-Marlin samt MoE
  ganz weg (`MARLIN_SM70_ARCHS AND NOT MARLIN_OTHER_ARCHS`) — die V100 hätte
  kein Marlin, die RTX andere Kernel.
- **Das nvcc-Deb hat keine CCCL-Header** (10.09.). Ohne `CPATH` auf
  `nvidia/cuda_cccl/include` der venv greift Ubuntus libcu++ 1.9 aus
  `/usr/include`, und `grouped_topk_kernels.cu` bricht an
  `cuda::std::isfinite`.
- **1Cats editable Bau ist dreifach kaputt** (10.09.; 1Cat selbst baut nur
  Wheels): fünf `WITH_SOABI`-Module ohne `USE_SABI` scheitern erst NACH dem
  Vollbau am abi3-Namen (Fix `f03a7102`); `flash_attn_v100` fällt aus dem
  editable Mapping (absoluter `package_dir`); die GDN-Erweiterung landet nur
  im temporären `build-lib`. pip löscht bei jedem Fehlschlag das Build-Temp —
  Nachlaufschritte vorher einzeln prüfen.
- **FA2-Bibliotheken nie beim Import laden** (10.09.). Der Worker hat sein
  Gerät dann noch nicht gewählt — ein verstecktes Gerät-0-Gate. zhinianqins
  V100-FA und unsere sm75-FA gehen nicht in eine Bibliothek: die V100-FA ist
  eine Neufassung mit festen `SM70_8x8x4`-Atomen, die sm75-FA nutzt die
  stabile ABI (1Cats v37-`register.cpp` bricht dort mit `#error`), und beide
  beanspruchen `TORCH_LIBRARY(_vllm_fa2_C)`.
- **Keine Kommentarzeile in eine Backslash-Kette** (10.09.). In
  `flashnext_qual.sh` beendete ein `#` die Env-Präfix-Kette; `K`,
  `ENV_PREFIX` und Co. kamen nie an, der Server lief mit alter venv und ohne
  MTP. `bash -n` war grün, aufgefallen nur über `speculative_config=None`.
  Übergabe per Trockenlauf und `/proc/<pid>/cmdline` belegen.
- **Der Tool-Call-Parser folgt dem Chat-Template, nicht der Modellfamilie**
  (11.09.). Qwen3.8 (27B wie Flash-Next) schreibt Aufrufe als XML
  (`<tool_call><function=NAME><parameter=P>…`) und braucht
  `--tool-call-parser qwen3_coder --reasoning-parser qwen3`. Alle
  vLLM-Einträge und die Startskripte hier fuhren `hermes` (JSON): vLLM
  verschluckte damit jeden Aufruf im Streaming STILL (`finish_reason=
  tool_calls` ohne Aufruf, keine Logzeile). Kein vLLM-Eintrag hat je ein
  Werkzeug aufgerufen; aufgefallen erst am Gebetsauftrag, weil alle
  vLLM-Tests reine Textfragen waren. Behoben 11.09.: llama-swap-Einträge,
  `serve-qwen38-mini.sh`/`-native.sh`; AIfreds Kalibration leitet beide
  Parser jetzt aus dem Template ab (`data/vllm_runtime.yaml`,
  `*_by_template_marker`). Belegt mit Streaming-Proben (Denken an/aus ×
  Werkzeug an/aus) auf 27B-MTP, 27B-DFlash2 und Flash-Next. Zweiter Fund
  dabei: AIfred las bei vLLM das Denkfeld `reasoning` nicht — Flash-Next
  lief seit 07.09. ohne sichtbaren Denkblock. **Ein neues Profil ist erst
  abgenommen, wenn es einmal ein Werkzeug aufgerufen hat.**

---

## Arbeitsplan Oktober 2026 (Recherche 02.10.)

Grundlage: drei Recherchen am 02.10. (Upstream-vLLM Mai–Okt., andere Engines, Forschung
2025/26), jede Aussage gegen `fork-union` 368e74fd geprüft. Leitlinie von Peuqui:
**Qualität geht vor Tempo.** Bei 4-Bit-Gewichten ist Qualität knapp; was verlustbehaftet ist,
kommt nicht in den Fork, auch nicht für ein paar Prozent.

**Umsetzen, in dieser Reihenfolge (alle verlustfrei):**

1. **Prefill-Häppchengröße Flash-Next** (`--max-num-batched-tokens`, heute 2048) auf 4096/8192
   messen. sglang-V100 (gleiche Kartengeneration, aber NVLink/TP4) kam mit 8k-Häppchen auf
   ~4.900 tok/s, mit 4k auf ~3.000: Bei 512 Experten bekommt jeder Experte mehr Tokens je
   Aufruf. Nur Konfiguration; messen: Zeit bis zum ersten Token, VRAM, Greedy.
   **ERLEDIGT 02.10., Ergebnis: kein belastbarer Vorteil, bleibt bei 2048.** Zwei Runden mit
   je drei frischen ~29k-Prompts (`~/.cache/bench-scripts/chunk_sweep*.log`): Runde 1
   2048 → 17,7/17,8 s, 4096 → 18,4/18,3 s, 8192 → 15,3/13,6 s; Runde 2 (gleiche Seeds je
   Runde) 2048 → 13,6/13,5 s, 8192 → 18,4/18,3 s. Decode unverändert (70–74 ms/Schritt),
   KV-Pool 477k (2048) → 449k (4096) → 320k (8192). **Neuer Befund:** Innerhalb eines Boots
   ist die Prefill-Zeit stabil, zwischen Boots springt sie bei gleicher Einstellung zwischen
   ~13,5 und ~18,4 s. PLE-Verteilung je Boot praktisch gleich (117 Mio. Zeilen VRAM,
   203 Mio. = 30,3 GiB SSD-mmap, kein Host-Anteil); Swap wuchs über die fünf Boots von 0,04
   auf 5,3 GiB. Verdacht: Seitencache-Zustand des SSD-Teils der PLE-Tabelle bzw.
   Laufzeit-Autotuning der GDN-Kernel je Boot — eigener Untersuchungspunkt, A/B-Vergleiche
   von Prefill brauchen bis dahin mehrere Boots je Variante.
2. **Reduziertes Entwurfsvokabular für das MTP von Flash-Next** (vLLM #59740, offen seit
   02.10.): Der MTP-Kopf schlägt nur aus 32k statt 248k Tokens vor, geprüft wird mit vollem
   Vokabular → Ausgabe unverändert. Eigene Messung 02.10.: voller Kopf 1,88 ms je
   Entwurfstoken auf V100 (2,11 ms RTX 8000), 64k-Liste 0,53 ms, 32k 0,28 ms → bei vier
   Entwurfstoken ~5,4 ms von ~71 ms je Schritt; netto erwartet **~+5 %** (nicht +24 % wie auf
   GB10 mit 273 GB/s). Liste muss aus eigenem DE/EN-Text kommen: „IDs < 64k“ deckt AIfreds
   deutsche Antworten nur zu 81 % ab (Code 96,5 %). Port im Worktree `1Cat-vLLM-next`
   (Branch `fork-next`), Fork-Kopf bekam dafür `self.tp_rank`. **Token-Liste 02.10.:**
   `~/.cache/bench-scripts/build_draft_vocab.py`, Rangfolge (1) Häufigkeit in 158 von Flash-Next
   erzeugten Antworten (`draftvocab_corpus.py`, ¾ deutsch, 95.785 Token), (2) deutscher
   Fließtext (AIfred docs/de + prompts/de, 244k Token), (3) `/usr/share/dict/ngerman`, (4) BPE-
   Reihenfolge; Sondertokens immer drin. Abdeckung auf den nie verwendeten AIfred-Sitzungen:
   32k 98,1 %, 64k 99,4 %, 96k 99,8 % (nur Korpus + BPE-Auffüllung: 93,3/95,5/96,6 %).
   **A/B 02.10.** (`ab_draftvocab*_2026-10-02.log`): Mit Sampling (temp 1,0) ging der Effekt
   im Rauschen unter; 32k-Liste senkt die Annahme bei Bearbeitung 5,00 → 4,08 (seltene
   Bezeichner fehlen). Greedy, Produktion/96k abwechselnd je zweimal, Takte konstant (RTX 1620,
   V100 1380 MHz, ≤ 53 °C): Schritt warm Prosa 58 → 53 ms, Code 60 → 54 ms; Decode Prosa
   +5/+6 %, Code +3/+6 % (kalt/warm), Bearbeitung 83,6 → 90,4 tok/s; Greedy bitgleich zur
   Referenz. Annahme Code 4,39 → 4,21 → Liste um Code-Stufe ergänzen. **Nebenbefund:** Jeder
   Text läuft beim ersten Durchgang ~10 ms/Schritt (~15 %) langsamer als beim zweiten,
   systematisch — passt zu PLE-Zeilen, die kalt von der SSD kommen (203 Mio. Zeilen = 30 GiB
   auf SSD-mmap). Eigener Ansatzpunkt; A/B-Vergleiche immer „kalt gegen kalt, warm gegen warm“. Upstream +23,7 % Decode bei Batch 1 (GB10). Der Fork hat
   `static_draft_vocab` nur im V1-Runner (Qwen3.6-27B), Flash-Next läuft auf V2.
   **Stand 02.10. abends:** im Fork als `fork-next` 2ccdc953 (Schalter
   `speculative_config.draft_token_map`, nur MTP auf V2); endgültige Liste mit Code-Stufe
   `tools/draft_vocab/qwen38-flash-next-de-en-code-98304.json` (fremder Quelltext C++, Rust, CUDA,
   JS, SQL, YAML, Shell 99,44–99,86 %). Produktion folgt mit der Umstellung auf fork-next.
3. **Spekulationstiefe anpassen/abschalten** bei schlechter Annahme (Halogen `SPEC_ADAPT`,
   llama.cpp #27210, ExLlamaV3-Konfidenzschnitt); bei Prosa geschätzt +5–10 %.
   **Messung 02.10.** (Flash-Next PP4, feste K, je 4 Läufe, Produktions-Sampling,
   `k_sweep_2026-10-02.log`, Testlast `lookup_bench.py` mit Prosa/Code/Bearbeitung):
   K=4: Prosa 33,6 / Code 57,0 / Bearbeitung 83,5 tok/s, Schritt ~66 ms;
   K=3: 34,1 / 54,5 / 71,3, ~60 ms; K=2: **36,2** / 50,5 / 59,9, ~54 ms. Jede Entwurfsposition
   kostet ~6 ms. Keine feste Tiefe ist überall beste → adaptiv abschneiden (Upstream #52228:
   Online-Schätzer auf logit(max q) des Drafters) holt bei Prosa ~8 % ohne Code-Verlust.
   Upstream-Port hängt an V2-Basisklassen und variabler Prüflänge; einfachere Variante für
   den Fork-`EagleSpeculator` prüfen. Greedy K=4/K=3 bitgleich, K=2 1/3 anders (Prüfbreite).
   **DSv4 02.10.** (`ab_dsparkconf_2026-10-02.log`): `dspark_confidence_threshold` 0,3/0,6 bootet
   nicht — die Schwelle verlangt synchrones Scheduling („DSpark confidence prefix scheduling
   currently requires synchronous scheduling“). Neuer Lauf mit `--no-async-scheduling`, dabei
   synchron OHNE Schwelle als eigene Variante, damit der Preis des synchronen Schedulings
   getrennt sichtbar wird.
4. **Prompt-Lookup zusammen mit MTP und DSpark.** 1Cat hat dafür `ngram_assist`
   (c689e0602, 0f99c1c51, Ende August), aber nur für DFlash2 — wir haben es nie getestet und
   fahren DFlash2 nicht produktiv. Muster: syv-ai `dflash2-lookup-drafting.patch` (lange
   Treffer ≥ 8 allein, kurze nur bei Zustimmung des Drafters; 159→381 tok/s bei wörtlicher
   Wiederholung, +10 % beim Umschreiben, +2–3 % bei Prosa), TensorRT-LLM `sa_spec_threshold`,
   Halogen `PLD=3,3`. Eigene Offline-Messung (`~/.cache/bench-scripts/prompt_lookup_sim.py`,
   Qwen-Tokenizer): AIfred-Sitzungen (Prosa) 1,13 Token/Schritt nur mit Lookup, 3,5 % in
   Ketten ≥ 4; Code-Korrektur 1,56 und 34,9 %. Gewinn also bei Code-Bearbeitung, kaum bei Prosa.
   Eigener Ableger-Branch von `fork-union`.
   **Befund 02.10. (K-Messung):** Bei der Bearbeitung (Datei mit Umbenennung zurückgeben)
   nimmt das Modell 100 % aller MTP-Entwürfe an jeder Position an (Annahme/Runde 5,00 bei
   K=4) — MTP sagt Kopien schon perfekt voraus, Grenze ist allein K. Lookup bringt bei uns
   also nicht bessere, sondern LÄNGERE Entwürfe (10–15 Token aus dem Kontext statt 4); bei
   ~60 ms je Schritt grob das 2–3-Fache bei Bearbeitungen. 1Cat hat den syv-ai-Kernel für
   DFlash2 schon portiert (`spec_decode/dflash2/lookup.py`, GPU `suffix_lookup`).
5. **Batch-1-Rechenkerne aus sglang-V100** (Apache, gleiche V100-Generation): FP16-GEMVs für
   1/2/4 Zeilen statt cuBLAS (QKV 32,6→27,0 µs), paralleles QSA-Split-Merge (34→5,8 µs je
   Schicht), parallele QSA-Graph-Metadaten (23→2 µs), Fusionen Shared-Expert/GDN-Projektion,
   Entwurfsschritt in CUDA-Graphen + GDN-Verify-Kachel 8 (MTP-Runde 38,9→21,6 ms). Erwartet
   +10–20 % Decode Flash-Next. Rechenreihenfolge ändert sich → nicht bitgleich zur heutigen
   Referenz, inhaltlich prüfen.
   **Bestandsaufnahme 02.10.:** Der Fork HAT die meisten dieser Wege schon
   (`qwen4_exp/nvidia/sm70_fp16_gemv.py`: Row-GEMV M=1, Batch-GEMV M=2–8, GDN-Input-Fusion,
   Shared-/Router-Batch; `sm70_fp16_hc.py`; QSA-Sonderwege) — aber `_exact_runtime_contract()`
   verlangt `tp_size == 4` (und feste Formen). Unsere PP4-Produktion rechnet deshalb jede dichte
   FP16-Projektion (linear_attn, self_attn, shared_expert, gate, HC, lm_head; ~8 GB je Forward;
   nur die Experten sind NVFP4) über cuBLAS `F.linear`. sglang-V100 ist ebenfalls fest auf
   (7,0) und TP4-Formen, M=2/4 (wir verifizieren M=5). Draft-Extend-Graph und
   QSA-Metadaten hat der Fork schon bzw. betrifft uns nicht; QSA-Merge ist bei uns schon
   parallel. Reihenfolge: (a) GDN-Verify-Kachel per `VLLM_SM70_FLA_BV=8` probieren (nur
   V100-Stufen, kein Code); (b) erst eine Stufe profilieren, wie viel Zeit cuBLAS für die
   dichten Projektionen braucht; (c) die vorhandenen Fork-Wege für TP1/PP-Formen (M=1, M=5,
   inkl. HC und lm_head, RTX-Stufen eigens) freischalten statt sglang zu portieren.
6. **Top-k-Auswahl der Indexer** (QSA, DSv4) beim Decode beschleunigen: exakt (Radix-Select
   wie SGLang „Lightning TopK“, Bisektion wie Halogen 0.12.0, dort 30→35 tok/s bei 262k). Bei
   30k eher wenige Prozent. Unser sm70-Top-k ist auf topk=512 und sm70 begrenzt, die RTX läuft
   anders — erst profilieren.
7. **Nicht-blockierendes Senden der Metadaten zwischen den Stufen** (vLLM #49274, gemergt
   30.08.): +5,2 % Prefill bei 16k mit PP2×TP2, V1 und V2, kleiner Port.
8. **Fehler im Fork beheben:** `fla/ops/utils.py:check_shared_mem()` liest beim Import den
   Shared Memory von Index 0 der sichtbaren Karten; `chunk_o.py` (BKV_LIST) und `cumsum.py`
   (BS_LIST) wählen damit ihre Kacheln für alle Karten des Prozesses — verstößt gegen „Gates
   pro Gerät“ (V100 96 KB, RTX 8000 64 KB). Danach ggf. PR an 1Cat.
   **ERLEDIGT 02.10.:** `fork-next` 841656ec (`check_shared_mem(tensor_idx=None)` fragt das
   aktuelle Gerät; Test `tests/kernels/test_fla_shared_mem_per_device.py`). Auf unserem Rig ohne
   Wirkung — V100 und RTX 8000 liegen beide unter der 100-KiB-Schwelle —, greift erst bei
   Ampere neben Volta. PR-Kandidat.

**Bewusst NICHT umsetzen (verlustbehaftet):**

- **IndexCache** (vLLM #51209 für DSv4, IndexCache arXiv 2603.12201, vllm-ascend gemergt):
  Schichten übernehmen die Top-k-Auswahl einer Nachbarschicht, statt sie selbst zu berechnen
  — eine Näherung. Upstream −3,8 % (freq 2) bis −6,5 % (freq 6) Latenz, AIME25 94,2→90,0 bei
  jeder vierten Schicht. Gilt nur für Modelle mit gelerntem Indexer (DSv3.2/V4, GLM-5,
  sinngemäß QSA), nicht fürs 27B; verlustfrei machen lässt es sich nicht.
- **PLE-Tabelle als NVFP4/MXFP4** (vLLM #56273): 26,8 statt ~51 GiB, aber die Einbettungen
  selbst würden 4-bittig — zusätzlicher Verlust zur Gewichtsquantisierung, anderer Checkpoint
  nötig. Die Kaskade VRAM→Host→SSD kostet heute ~1,5 % Decode; das ist der günstigere Preis.
  Nur neu aufrollen, wenn Host-RAM wirklich zum Engpass wird, dann mit Qualitätsmessung.
- **HISA, FlashPrefill, AcceptMoE, KV-Quantisierung**: verlustbehaftet bzw. ohne Nutzen
  (KV-Quantisierung bringt bei sparse Attention nur Platz, kein Tempo; KV-Pool ist kein
  Kriterium).

**Geprüft und nicht lohnend:**

- **Experten über PCIe vorladen/auslagern** (vLLM #51710, #56177, #57943; KTransformers):
  Alle Experten passen in den VRAM; WiSP (arXiv 2606.21868) zeigt, dass Vorladen bei Batch 1
  die nötigen Ladevorgänge auf derselben Leitung verdrängt. KTransformers braucht > 200 GB RAM.
- **Prefill-Häppchen über die PP-Stufen verzahnen** (SGLang „Chunked Pipeline Parallelism“):
  hat der Fork schon (vLLM #38726/#42187, `PPHandler`); für DSv4 auf dem V1-Runner noch per
  Auslastungsmessung bestätigen. Offen bleibt nur die dynamische Häppchengröße (+8–17 %).
- **Inkrementeller QSA-Schlüssel-Cache** (llama.cpp #28699): hat 1Cat-vLLM schon
  (`qsa_cache.py`, gepagter komprimierter Schlüsselcache).
- **Halogen** (peonist-ai): eigene ROCm-Engine für Strix Halo, Code nicht offen, RDNA-Kernel.
  Unser Flash-Next-Prefill ist schneller (PP4 ~1.900 tok/s bei 29k gegen ~1.570).
- **Speculative Pipeline Decoding / FlowSpec**: bräuchte je Modell einen neu trainierten Drafter.
- **Experten-Vorhersage, EPLB, Strata-Expertencache, LMDeploy, mistral.rs, MLC-LLM**: kein
  Expert Parallelism, alles im VRAM bzw. schon portiert (TurboMind) bzw. nichts Neues.
- **Int4-/FP8-quantisiertes All-Reduce ohne P2P** (vLLM #56551, #39783): verlustbehaftet.

**Später, größer:**

- **DSv4 auf den V2-Model-Runner.** DSv4 steht im Fork nicht in
  `DEFAULT_V2_MODEL_RUNNER_ARCHITECTURES` (Flash-Next schon). Upstream entfernt V1 mit v0.32,
  neue Spec-Decode-Funktionen (Block-Verifikation #46781, adaptive Verifikation #47808/#52228)
  gibt es nur unter V2; Upstream hat DSv4+DSpark unter PP2–4 auf V2 validiert (#50514). Der
  SM70-Pfad von DSv4 ist 1Cats Code — Umzug mit 1Cat abstimmen, nicht im Alleingang.
- **Präfix-KV auf NVMe** (Tutti arXiv 2605.03375, LMCache): lange Prompts nach Modellwechsel
  sofort zurück; offen, ob die Connectoren die KV-Formate von DSv4 und QSA können.
- **Prüfaufwand nach aktivierten Experten bemessen** (EVICT 2605.00342, EcoSpec 2607.12696):
  bei MoE kostet jedes weitere Prüftoken Experten-Gewichte; Erweiterung des DSpark-Planers.

**Upstream-Lage Volta:** vLLM verlangt offiziell Compute Capability ≥ 7.5, baut sm_70 nur mit
CUDA < 12.8, Standard-Wheels sind CUDA 13.0. Turing bleibt unterstützt. Für die V100 bleibt
1Cat-vLLM die Basis; Upstream-Verbesserungen werden rückportiert.

---

## Offene Punkte

1. ~~MTP-Beschleunigung blockiert~~ — **ERLEDIGT 08.09.** Der MTPQ-Transplant
   lädt auf 1.5.0 fehlerfrei; der Boot-Abbruch
   (`Qwen4Exp MTP routed-expert checkpoint weights were not loaded`) tritt in
   vier Läufen am 08.09. **nicht mehr** auf. `K=4` ist gemessen und liefert
   Annahmelänge **3,030** bei 57,7–60,7 tok/s (300 Token, greedy). Die frühere
   Anweisung „solange `K=0` fahren" ist überholt.
2. **GDN-Anteil am Prefill messen**, bevor über einen FlashQLA-Turing-Port
   entschieden wird.
3. **DeepSeek-V4 nach dem GDN-Umstieg nicht nachgemessen** (09.09.).
   Strukturell nicht betroffen: DSV4 baut keine Qwen-GDN-Schicht, und keine
   `deepseek_v4_*`/`dsv4_*`-Datei referenziert den entfernten Apparat. Die
   beiden generischen Dateien (`gpu_model_runner.py`, `mamba_hybrid_state.py`)
   verlieren nur einen Aufruf, der seit dem Umstieg immer `False` lieferte.
   **Argument, keine Messung.** Ein Gegentest wäre billig und aussagekräftig,
   weil DSV4 byteidentisch reproduzierbar ist: `scripts/serve-deepseek-het-graphs.sh`
   (PP5 über alle fünf Karten), Referenz Essay 21,3 / Code 26,7 tok/s, 8/8
   Kohärenz.
5. ~~Braucht es den fork-eigenen sm75-GDN-Backend?~~ — **ERLEDIGT 09.09.,
   Antwort: nein.** Der Sonderzweig ist entfernt, Turing baut den gemeinsamen
   `QwenGatedDeltaNetAttention` (c86fc8d), der tote Apparat samt beider
   sm75-Dateien ist raus (ac0b0ae). Belegt für 27B **und** Flash-Next, siehe
   „Messstand 09.09." oben. Kosten 1,9 % beim 27B, dafür kein Sonderpfad und
   keine Unterdeklaration mehr.

   **Der Restabstand von 1,74 % ist wieder UNLOKALISIERT.** Die frühere
   Zuordnung zu `_sm70_compile_graph_slice_dim` war ein Denkfehler: wenige
   Zeilen unter dem Split stehen `z.contiguous()`, `b.contiguous()`,
   `a.contiguous()` — nach `index_select` No-ops, mit einem View kopieren sie
   dort erst recht. Die Kopie verschwindet nie, sie wandert nur. Vier
   Messungen, jede Sparmaßnahme langsamer; `a` als View ist korrekt, kostet
   aber 0,4 %. **Nicht dort weitersuchen** — die übrigen Unterschiede des
   entfernten sm75-Pfads (eigene Kern-Op, Faltungsbehandlung, Norm-Fusion)
   wären die Kandidaten. Herleitung: Gedächtnisnotiz
   `project_z_slice_materialization_closed`, Kasten in `HANDOVER.md`.

6. **PLE-Überlaufkaskade — Paket 1 (Durchstich) gebootet 15.09., Paket 2 als
   Nächstes.** Reihenfolge der Stufen VRAM → Host → freie GPU → SSD, Budgets
   konfigurierbar und dynamisch; Entwurf, Entscheidungen und Messungen in
   `docs/PLE-KASKADE-ENTWURF.md` (Abschnitte 9 und 10), Werkzeuge in
   `handover/2026-09-15/`. Vorgezogen am 15.09., weil der Mini nach jedem
   Flash-Next-Start zäh ist (12 GiB PLE gepinnt, MemAvailable ~2 GiB, Swap
   ~10 GiB).

   - **Stand Code** (1Cat-Fork, Branch `qwen4exp-ple-tier-cascade`): Schalter
     `VLLM_QWEN4EXP_PLE_STORE_DEVICE=<sichtbarer Index>` startet den
     vorhandenen PLE-Offload-Worker neben den residenten Tabellen. Die Ränge
     gathern VRAM- und Host-Stufe wie bisher, warten per `ple_offload_wait` im
     Graphen und führen die Worker-Zeilen vor dem TP-All-Reduce per `where`
     zusammen. Der Worker hält die Checkpoint-Shards nur als mmap und liefert
     in Paket 1 Nullen; meldet ein Rang Zeilen jenseits seiner residenten
     Stufen, bricht er mit „store tier is not built yet“ ab.
   - **Belegt (15.09.):** läuft mit MTP k=4, TP2×PP2, async, volle Graphen,
     0 Tracebacks; ohne Schalter 3× bitgleich zur Produktion; mit Schalter
     2–5 % langsamer, ein Prompt kippt an einem Beinahe-Gleichstand (Token 76).
     Das Zusammenführen ist unter Inductor bitgleich, die Drift kommt aus der
     Neu-Bündelung des PLE-Graphstücks.
   - **Abnahme (Peuqui 15.09.):** Bitgleiche Ausgaben sind bei Flash-Next über
     Graph-Änderungen nicht zu verlangen. Kriterium: unveränderter Pfad
     bitgleich, Kaskade fehlerfrei, Abweichungen nur an Beinahe-Gleichständen,
     Tempo dokumentiert.
   - **Fakten, die bleiben:** Tabelle hash-adressiert (jede belegte Stufe wird
     bei jedem Schritt anteilig getroffen, keine heißen Zeilen); TP-geteilt,
     je Rang 160.000.768 Zeilen; SSD-Stufe auf dem Mini planmäßig leer; TP4 ist
     keine Motivation; GPU-4-Budget = Rest nach VLM/TTS-Spitzenbedarf.

7. **QUASAR-QAT ist in diesem Stack unbrauchbar — Ursache offen** (09.09.).
   1Cats DFlash2-Referenzcheckpoint `QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4`
   (ModelScope-Empfehlung in ihrer `RELEASE.md`) degeneriert bei uns:
   an jeden Satz wird derselbe Nachsatz angehängt, danach bricht das Modell
   ohne Antwort ab. **Ausgeschlossen sind** DFlash2 (tritt ohne jede
   Spekulation auf), das Chat-Template (tritt über `/v1/chat/completions` mit
   `enable_thinking` genauso auf), die Kontextlänge (32k wie 256k) und das
   Sampling (greedy in beiden Fällen). Der verbleibende Verdacht ist der
   Quantisierungspfad: QUASAR kommt über `compressed-tensors`, RadixArk über
   `modelopt`. Dazu passt, dass QUASAR auf Turing gar nicht erst lädt —
   `gptq_marlin_repack` verlangt Ausgabebreiten als Vielfache von 64, eine
   Schicht hat 8.240. 1Cat baut vLLM selbst und weist für den Checkpoint
   Qualitätsgates nach (MBPP 32/32); wir fahren Wheel + Overlay.
   Nachfahrskript: `tools/mtp-diagnostics/quasar_1cat.sh`.
   **Folge: gemessen wird auf RadixArk.**

8. **Turing-Tempolücke bei DFlash2 — GESCHLOSSEN** (09.09. abends).
   69,22 → **72,72 tok/s** auf 2× RTX 8000, Text-SHA unverändert
   `0106659946c064b1`, Annahmelänge unverändert 3,353. Der Abstand zur V100
   (74,02) ist von 6,7 % auf **1,8 %** gefallen. Die V100 selbst bleibt
   unverändert (74,09 → 74,02).

   **Die Ursache war NICHT die MMA-Form.** Der Auftrag aus der vorigen
   Übergabe — sm75-Variante der Skinny-Kernel, weil Turing auf `m16n8k8`
   ausgelegt ist und `m8n8k4` nur ausführt — ist gemessen widerlegt. Bei
   gleicher FLOP-Zahl auf der RTX 8000, Registeroperanden, kein Speicher im
   Innenloop:

   | Form | 72×4 Warps | 144×4 | 288×8 |
   |---|---:|---:|---:|
   | `m8n8k4` | 37,6 | 44,2 | **45,2** TFLOPS |
   | `m16n8k8` | 39,9 | 43,6 | **45,0** TFLOPS |

   Ununterscheidbar — und der `m8n8k4`-Arm ist dabei sogar benachteiligt (eine
   abhängige Akkumulatorkette gegen zwei unabhängige). Turing führt Voltas MMA
   mit voller Tensorkern-Rate aus. Die absoluten 45 TFLOPS sind latenzbegrenzt
   und keine Dachlinie; für den Formvergleich unter identischen Bedingungen
   taugen sie. Werkzeug: `mma_probe.cu` (verifiziert beide Fragment-Layouts
   gegen eine CPU-Referenz, max|err| = 0) — der Ersatz für das verschollene
   `mma8_probe.cu`.

   **Die Ursache war die Zeilenstreuung der Aktivierungen.** Die
   A-Fragment-Abbildung von `m8n8k4` gibt Lane L die Zeile
   `(L&3)+((L&16)?4:0)`, ein Warp braucht also acht Aktivierungszeilen je
   16-k-Gruppe. Aus `x[M][K]` gelesen liegen die `K*2` Byte auseinander:
   **acht 128-B-Zeilen für 256 verschiedene Bytes**, während die Gewichte
   daneben in einem zusammenhängenden Zug kommen. Der L1 zahlt je berührter
   Zeile, nicht je gewünschtem Byte — und die Kosten wachsen mit M. Das ist
   die gesamte M=1→M=8-Steigung.

   Belegt mit einer Sonde, die dieselbe Quelle zweimal baut und nur die acht
   Zeilenzeiger auf Zeile 0 zusammenlegt (Ergebnis absichtlich falsch, nur die
   Zeit zählt):

   | M=8 | V100 | RTX 8000 |
   |---|---:|---:|
   | `1536,5120` | 1,08× | 1,66× |
   | `5120,3584` | 1,19× | **2,00×** |
   | `5120,62080` | 1,00× | 1,30× |

   Bei M=1 ändert die Sonde nichts (1,00×) — die Kontrolle, die sagt, dass sie
   die Streuung misst und nicht sich selbst. Turing leidet drei- bis fünfmal
   stärker als Volta, weil sein unified L1 96 KB hat und Voltas 128 KB.

   **Mit Zählern bestätigt (10.09., nach `ncu`-Freischaltung).** Die
   indirekte Herleitung ist damit nicht mehr nötig — `skinny_nvfp4_qpn2` auf
   der RTX 8000, `5120,4096`, alles gleich außer der Datenlage:

   | | ungepackt M=4 | ungepackt M=8 | gepackt M=8 |
   |---|---:|---:|---:|
   | Lade-Anfragen | 163.840 | 163.840 | 163.840 |
   | DRAM gelesen | 11,85 MB | 11,89 MB | 11,89 MB |
   | L1-Sektoren | 696.310 | 1.022.952 | 1.024.000 |
   | **L1-Wavefronts** | 779.710 | **1.447.064** | **451.847** |
   | Laufzeit | 28,3 µs | 46,1 µs | **26,4 µs** |

   Gleiche Befehlszahl, gleiche DRAM-Bytes, **gleiche Sektorzahl** — die
   einzige Größe, die sich bewegt, sind die Wavefronts, und die Zeit folgt
   ihnen. Der Pack drückt sie um Faktor 3,2. **Sektoren sind die falsche
   Währung**, Wavefronts sind die richtige: der L1 zahlt je zusätzlich
   berührter 128-B-Zeile und Ladebefehl, nicht je 32-B-Sektor. Mit 451.847
   Wavefronts auf 163.840 Anfragen liegt der Kernel bei 2,76 je Befehl, der
   bauartbedingte Boden sind 2.

   Auf der V100 dieselbe Bewegung, dieselbe Ursache, viel kleinere Wirkung:
   780.409 → 1.437.501 Wavefronts, aber nur +9,3 % Zeit (128 KB L1).

   **Fix: Block-Pack der Aktivierungen** (`skinny_pack_x8` in
   `kernels/skinny_kernels.cu`). x wird in `xb[K/16][8][16]` umgelegt — je
   k-Gruppe ein zusammenhängender 256-B-Block mit allen acht Zeilen. Der Warp
   berührt dann zwei Zeilen statt acht. Reine Datenlage: dieselben Werte,
   dieselbe Reihenfolge, dieselben Register, dieselbe fp32-Akkumulation.
   **Bitgleich** — im Kernel-A/B über sieben Formen × M 1..8 null Abweichungen,
   und end-zu-end derselbe Text-SHA auf beiden Kartentypen.

   Kernel-Gewinn unter Graph-Replay (Serving-Regime), Trunk-Summe bei M=8:
   **1,45× auf der RTX** (sm75-Build) bzw. **1,39×** mit dem sm_70-Build, den
   die Produktion tatsächlich fährt; **1,04×** auf der V100. Einzelne Formen
   bis 1,62×. Die M-Steigung ist weg: `5120,4096` steht jetzt über M=1..8
   durchgehend bei 90–91 % der Leseobergrenze statt 99 % → 61 %.

   **Schwelle `qpn2_pack_min_m()`:** sm75 ab M=5, sm70 ab M=8. Darunter kostet
   der eigene Start des Packs mehr, als die Streuung dort wert ist (gemessen:
   4–13 % Verlust). Die beiden Zahlen unterscheiden sich, weil die beiden L1
   sich unterscheiden — es ist eine Schwelle, keine Kernel-Gabelung: ein
   Kernel, ein Layout, eine Verzweigungsstelle. Das Layout ist
   Template-Parameter (`PACKED`), nicht Laufzeit-Stride: Strides als Argumente
   machten aus dem Gruppen-Offset ein IMAD im Innenloop und kosteten die V100
   1–5 %.

   **`qpn8` wurde geprüft und bewusst NICHT umgestellt.** FP8 liest doppelt so
   viele Bytes je Gewicht, ist also viel stärker DRAM-gebunden und lag mit
   81–90 % der Dachlinie schon fast oben. Der Pack brachte 1,05× auf der RTX
   und **kostete 4 % auf der V100** — der Start ist dort nicht bezahlt.

   **Fünf Erklärungen sind damit gemessen widerlegt** — nicht erneut
   verfolgen: QPN8-Rerank (kein topk-Kernel im Profil), AllReduce (auf beiden
   Karten Grundlast), die Compile-Vorgaben (+0,5 %), Marlin als Skinny-Ersatz
   (37 % langsamer), und jetzt die MMA-Form.

   **Was von den 435 ms übrig ist:** `skinny_fp8_qpn8` (217 ms) ist
   Bandbreite, kein Rechenwerk — die RTX schöpft dort 86 % ihrer
   Leseobergrenze aus, die V100 nur 81 % ihrer eigenen (Abschnitt Hardware).
   Der Rest ist geholt.

9. **Kurze K-Formen: strukturell begrenzt, Hebel durch Bitgleichheit
   gesperrt** (10.09.). `1536,5120` steht bei 54 % der Leseobergrenze,
   `5120,2048` bei 74 % — schon bei M=1, also unabhängig von der
   Zeilenstreuung. Zähler bei M=8, gepackt:

   | | `1536,5120` | `5120,2048` | `5120,4096` |
   |---|---:|---:|---:|
   | Grid / Block | 160 / 512 | 64 / 1024 | 128 / 512 |
   | Wellen je SM | 1,11 | 0,89 | 0,89 |
   | belegte Warps | 92,7 % | 96,7 % | 88,1 % |
   | DRAM-Durchsatz | 47,5 % | 59,5 % | 74,8 % |

   **Nicht die Occupancy** (88–97 %). Kein Gitter füllt die Maschine auch nur
   einmal: bei `5120,2048` bekommen acht der 72 SMs überhaupt nichts, bei
   `1536,5120` kostet ein Rest von 16 CTAs die volle Zeit einer zweiten Welle.
   Dazu das schlechte Verhältnis von Arbeit zu Barriere — bei K=1536 und
   SPLITK=16 dreht ein Warp sechs Durchläufe und zahlt dann eine
   `__syncthreads()` plus 16-fache Smem-Reduktion.

   Der Hebel wäre SPLITK=8 (gemessen 1,18× bzw. 1,16× auf den beiden Formen),
   **aber SPLITK ändert, welche Teilsummen wo gebildet werden — die
   Bitgleichheit fällt.** Wert: die beiden Formen sind ~26 % der
   Gewichtsbytes, bei ~16 % Gewinn also ~3,6 % der `qpn2`-Zeit und
   **rund 0,5 % end-zu-end**. **Entscheidung Peuqui, 10.09.: nicht machen** —
   der Verifikationsanker ist mehr wert. Ein bitgleicher Ersatzweg existiert
   nicht: mehr Arbeit je CTA halbiert das Gitter und verschlimmert die
   Wellen-Quantisierung.

10. **Quantisierter DFlash2-Entwurfskopf — ERLEDIGT, +6,1 % auf der RTX**
   (10.09.). Der ausgelieferte Entwurfskopf `incoai/Qwen3.8-27B-DFlash2` ist
   **unquantisiert** (keine `quantization_config`, 3,6 GB fp16). Im
   Decode-Profil kostete er `turing_fp16_s1688gemm` mit **272,6 ms / 600
   Aufrufen** — fünf je Vorwärtsschritt, passend zu den fünf
   `target_layer_ids`. Der Gegentest mit MTP statt DFlash2 zeigt den Kernel
   **überhaupt nicht**, damit ist die Zuordnung bewiesen.

   Gefahren wird jetzt **`maurienne-ai/Qwen3.8-27B-DFlash2-NVFP4-RTNcal`**
   (1,44 GiB, modelopt, aus genau diesem Kopf abgeleitet, identische
   `dflash_config`). Umschaltbar über `DRAFT=` in `speed_dflash.sh` und
   `prof_dflash.sh`.

   | Karten | fp16-Kopf | NVFP4-Kopf | |
   |---|---:|---:|---|
   | 2× RTX 8000 | 72,72 | **77,13** | +6,1 % |
   | 2× V100 | 74,02 | **76,33** | +3,1 % |

   Text-SHA in allen Läufen unverändert `0106659946c064b1`, Annahmelänge
   3,353 → 3,325 (−0,8 %). **Ein quantisierter Entwurfskopf kann die Ausgabe
   nicht verändern:** angenommen wird ausschließlich, was das Zielmodell bei
   greedy ohnehin erzeugt hätte. Er kostet Annahmerate, nie Korrektheit.

   **Nötig war ein Patch**, sonst bootet es nicht:
   `DFlashQwen3Model._build_context_kv_buffers` legt die K/V-Projektionen
   aller Schichten in eine Matrix zusammen und schneidet dafür Zeilen aus dem
   **rohen** `qkv_proj.weight` — am `quant_method` vorbei. Bei NVFP4 sind das
   die gepackten Codes (`[N, K/2]`), die Fusion kommt halb so breit heraus:
   `mat1 and mat2 shapes cannot be multiplied (2048x5120 and 2560x5120)`.
   Der Override in `fork_patches_150/qwen3_dflash2.py` baut die Fusion beim
   **ersten Gebrauch** über `quant_method.apply` mit einer Einheitsmatrix neu
   (packformat-unabhängig, wie beim Ziel-LM-Head). Faul, weil
   `_build_fused_kv_buffers` am Ende von `load_weights` läuft — also bevor
   `process_weights_after_loading` fertig ist. Kosten: rund 52 MB je Rang und
   fünf GEMMs einmalig. Der Decode-Pfad bleibt quantisiert, dort sitzt der
   Gewinn; die Kontextvorberechnung ist Prefill-Arbeit.

   **Als 1Cat-PR #592 eröffnet** (10.09.) — gegen `origin/main` `0a0d4d67`,
   dort unverändert vorhanden. Der Upstream-Fix sitzt in der Basisklasse
   (`vllm/model_executor/models/qwen3_dflash.py`), nicht als Override, mit
   neuer Testdatei `test_dflash2_context_kv_quantized.py` und Gegentest.
   https://github.com/1CatAI/1Cat-vLLM/pull/592 — Entwurf mit allen Belegen:
   `upstream-contrib/03-1cat-issues/pr-dflash-quantized-draft-context-kv.md`.
   Solange #592 nicht gemergt ist, bleibt der Override in unserem Overlay
   nötig; nach dem Merge kann er raus.

11. **`prof_prefill.sh` ist auf dieser nsys-Version nicht lauffähig** (09.09.).
   Es übergibt `--output` an `nsys launch`; nsys 2022.4.2 nimmt die Option nur
   bei `nsys start` („unrecognised option"). In `prof_dflash.sh` ist es
   korrigiert, in `prof_prefill.sh` noch nicht — STAND.md empfiehlt das Skript
   an mehreren Stellen.


12. **DFlash2 steht seit 10.09. abends in llama-swap** als
    `Qwen3.8-27B-NVFP4-DFlash2-vllm` und bootet unter 256K mit Prefix-Caching
    (Tabelle „Produktive llama-swap-Einträge"). Offen bleiben die Messungen
    unten. Der bisherige Eintrag `Qwen3.8-27B-NVFP4-vllm` fährt weiter MTP. Der
    vLLM-Eintrag `Qwen3.8-27B-NVFP4-vllm` in
    `~/.config/llama-swap/config.yaml` fährt **MTP k=3** mit 256K Kontext
    und Prefix-Caching; der Hauptpfad für den 27B ist ohnehin **llama.cpp**
    (`Qwen3.8-27B-MTP-UD-Q8_K_XL.gguf`, `--spec-type draft-mtp`). Bevor
    DFlash2 dort eingetragen wird, zwei Messungen unter
    Produktionsbedingungen: (a) langer Kontext mit Prefix-Caching — 1Cat hat
    zu DFlash2 bei 256K das offene Issue #467 (Allocator-Reset,
    KV-Überschätzung); (b) der Vergleich gegen den produktiven llama.cpp-Pfad
    auf denselben Karten. Der Maßstab steht in der Gedächtnisnotiz
    `project_vllm_vs_llamacpp_criterion`: vLLM muss llama.cpp **schlagen**.
    Die llama-swap-Konfiguration ist Peuquis Datei — händisch oder mit
    Sicherung und Freigabe, nie per Skript.

13. **Decode-Profil nach Block-Pack und Entwurfskopf** (10.09., RTX-Paar,
    `prof_dflash.sh packed 0,2`, ein Rang, 5.395 ms GPU-Zeit im Fenster):

    | Posten | ms | Anteil | Stand |
    |---|---:|---:|---|
    | `ncclDevKernel_AllReduce` | 1.714 | 31,8 % | **größter Posten, nie untersucht** |
    | `skinny_nvfp4_qpn2` | 1.303 | 24,2 % | fertig, 87–98 % der Dachlinie |
    | `skinny_fp8_qpn8` | 889 | 16,5 % | DRAM-gebunden, nicht anfassen |
    | `cutlass_75_wmma…f16_16x16` | 291 | 5,4 % | zugeordnet 11.09., siehe unten |
    | `turing_fp16_s1688gemm` | 273 | 5,1 % | war der fp16-Entwurfskopf, erledigt |
    | `fused_sigmoid_gating_delta_rule` | 180 | 3,3 % | |
    | `ncclDevKernel_AllGather` | 178 | 3,3 % | |
    | `skinny_pack_x8` | 29 | 0,5 % | der Pack: spart 310, kostet 29 |

    Das Profil ist vor dem Wechsel des Entwurfskopfs aufgenommen; mit dem
    NVFP4-Kopf fällt die `turing_fp16_s1688gemm`-Zeile, der Rest steht.

    **AllReduce:** 102 µs je Aufruf für 80 KB Nutzlast ist latenz-, nicht
    bandbreitendominiert; ohne P2P läuft es über Host-Staging. Unter MTP
    kostet dasselbe AllReduce 58,7 µs, weil k=3 die halbe Nutzlast bedeutet.
    Billigster erster Versuch: NCCL-Umgebungsschalter (`NCCL_ALGO`,
    `NCCL_PROTO`, Puffergrößen) — reine Env-Experimente.

    **Env-Sweep GEMESSEN (12.09. nachts, Punkt 3 des Plans, RTX-Paar `0,2`,
    `handover/2026-09-11/scripts/nccl_sweep.sh`, 27B DFlash2 mit
    maurienne-NVFP4-Kopf, je Variante fünf Läufe à 400 Token, greedy; Rohdaten
    `handover/2026-09-11/ergebnisse/nccl_sweep_rtx*.out`):**

    | Variante | Median tok/s | Spanne | Boot |
    |---|---:|---|---|
    | Basis | 76,65 / 77,04 | 76,64–76,83 / 76,89–77,16 | Sweep 1 / Sweep 2 |
    | `NCCL_PROTO=Simple` | 75,86 | 75,73–75,88 | 1 |
    | `NCCL_ALGO=Ring` | 76,88 | 76,86–77,00 | 1 |
    | `NCCL_PROTO=LL` | 71,25 | 71,21–71,42 | 1 |
    | `NCCL_PROTO=LL128` | 71,33 | 71,25–71,45 | 1 |
    | `NCCL_ALGO=Tree` | — | bootet nicht: „no algorithm/protocol available for AllGather" | 1 |
    | `NCCL_BUFFSIZE=524288` | 77,77 | 77,60–77,85 | 2 |
    | `NCCL_BUFFSIZE=1048576` | 77,57 / 77,73 | 77,47–77,82 / 77,53–77,97 | 1 / 2 |
    | `NCCL_BUFFSIZE=2097152` | 76,65 | 76,61–76,84 | 2 |

    Annahmelänge überall 3,325, SHA überall `0106659946c064b1` — kein Schalter
    ändert den Text. **Befund:** Ring und Simple sind bereits die Vorgabe
    (Wechsel = Rauschen), LL/LL128 kosten 7 %, Tree gibt es für AllGather
    nicht. Einzig ein kleinerer NCCL-Puffer (512 KiB–1 MiB statt 4 MiB
    Vorgabe) bringt in zwei unabhängigen Boots reproduzierbar **+0,9 bis
    +1,2 %** bei nicht überlappenden Spannen; 2 MiB liegt auf der Basis. Die
    Boot-zu-Boot-Streuung der Basis beträgt 0,5 %. **Schluss: der AllReduce
    ist über die Umgebung nicht zu heben; die 31,8 % sind der Preis des
    Host-Stagings ohne P2P und nur strukturell zu senken (weniger AllReduces
    je Schritt).** Vorschlag für die Produktion (Entscheidung Peuqui):
    `NCCL_BUFFSIZE=1048576` in die vLLM-TP-Einträge von llama-swap; +1 % ist
    wenig, kostet aber nichts. Punkt 3 des Plans damit ERLEDIGT.

    **Sweep-Skript-Falle (12.09.):** `speed_dflash.sh` bricht ab, wenn die
    Karten nach dem Abbau der Vorgänger-Variante noch über 500 MiB belegt sind
    oder ein `api_server` nachläuft — vier Varianten des ersten Laufs blieben
    so ohne Ergebnis, die Meldung ging im `/dev/null` verloren. Das Skript
    wartet jetzt auf freie Karten und schreibt je Variante ein Log.

    **Paket G (Punkt 5 des Plans) VORBEREITET, nicht eröffnet (12.09.
    nachts):** Worktrees `1Cat-vLLM-pr-timeout` (Branch
    `nccl-subgroup-timeout`) und `1Cat-vLLM-pr-compilecache` (Branch
    `drop-forced-compile-cache-off`) auf `origin/main`, beide uncommitted,
    pre-commit + mypy-3.10 grün, Entwürfe in `upstream-contrib/03-1cat-issues/
    pr-nccl-subgroup-timeout.md` und `pr-drop-forced-compile-cache-off.md`.
    - Timeout: Beleg am Code, torch 2.10 `_new_group_with_tag` nimmt bei
      `timeout=None` die 600-s-Konstante, nie den Wert der Weltgruppe; neuer
      CPU-Test (3 passed). Der Wachhund-Fall vom 06.09. im Memory betraf die
      Weltgruppe; ein Log eines Untergruppen-Abbruchs liegt nicht vor.
    - Compile-Cache: die Erzwingung sitzt upstream ZWEIMAL (`config/vllm.py`
      und `envs.py` `disable_compile_cache()`); der Fork trägt die zweite
      noch, deshalb ist der Cache auf dem 0DOT3-Pfad auch in Produktion aus.
      Kalt/Warm-Beleg (`handover/2026-09-11/scripts/cache_coldwarm.sh`, RTX-
      Paar, DFlash2): kalt 447 s, warm 121 s mit 4× „Directly load AOT",
      erzwungen-aus 127 s; SHA `0106659946c064b1` und Annahme 3,325 in allen
      drei. **Kein Drift, aber auch kein Bootzeit-Gewinn** bei warmem
      Inductor-Cache; der Kalt-Export kostet einmal ~5 min. Der PR ist eine
      Bereinigung, Entscheidung Peuqui. Overlay-Folge unabhängig vom PR:
      envs.py-Default im Fork zurücknehmen (siehe OVERLAY-INVENTUR).

    **Punkt 15, Skinny-Build pro Architektur — GEMESSEN 12.09. nachts (Punkt 4
    des Plans, `handover/2026-09-11/scripts/p15_chain.sh`, Patch
    `patches/punkt15_skinny_per_arch.diff` auf work-main ANGEWENDET,
    uncommitted):** Extension heißt jetzt `skinny_nvfp4_v11_sm{cc}` und baut
    mit `-gencode` der eigenen Karte; cuobjdump zeigt sm_75 bzw. sm_70.

    | Paar | Median tok/s | Referenz | SHA | Annahme |
    |---|---:|---:|---|---:|
    | RTX 8000 (sm75-Build) | 77,25 (77,10–77,32) | 76,65 / 77,04 (sm70-Build, zwei Boots) | `0106659946c064b1` | 3,325 |
    | V100 (sm70-Build) | 76,28 (76,26–76,59) | 76,27 | `0106659946c064b1` | 3,325 |

    Bitgleich auf beiden Paaren. Der RTX-Zuwachs von +0,3 bis +0,8 % liegt
    innerhalb der Boot-Streuung (0,5 %); die 1–6 % aus dem Mikrobenchmark
    bei M ≤ 4 kommen im Decode nicht an, weil der Skinny-GEMM nur 24 % des
    Schritts ist und der Rest AllReduce/QPN8 bleibt. **Behalten oder
    zurücknehmen — Entscheidung Peuqui:** korrekt ist der Bau für die eigene
    Architektur allemal (Paket E braucht ihn für die Turing-Kopie), ein
    Tempo-Argument gibt es nicht. Rückweg: `git apply -R` des Diffs.

    **Punkt 14, Decode-Profil MIT NVFP4-Entwurfskopf — GEMESSEN 12.09. nachts
    (Punkt 6 des Plans, `prof_dflash.sh nvfp4head 0,2`, `DRAFT=maurienne`,
    sm75-Skinny-Build aus Punkt 15, Rohdaten
    `handover/2026-09-11/ergebnisse/prof_nvfp4head_rtx.out`):** Rang 0
    **5.194 ms** GPU-Zeit im Fenster (10.09. mit fp16-Kopf: 5.395 ms, −3,7 %).

    | Posten | ms | Anteil | gegenüber 10.09. |
    |---|---:|---:|---|
    | `ncclDevKernel_AllReduce_Sum_f16_RING_LL` | 1.786 | 34,4 % | 1.714 → gleich; NCCL wählt LL von selbst |
    | `skinny_nvfp4_qpn2` | 1.399 | 26,9 % | 1.303 → gleich (Boot-Streuung) |
    | `skinny_fp8_qpn8` | 912 | 17,6 % | 889 → gleich |
    | `fused_sigmoid_gating_delta_rule` | 182 | 3,5 % | 180 |
    | `ncclDevKernel_AllGather_RING_LL` | 182 | 3,5 % | 178 |
    | `Kernel2` (neu, 7.387 Aufrufe) | 138 | 2,7 % | vermutlich der NVFP4-Kopf selbst |
    | `turing_fp16_s1688gemm` | — | — | 273 → **weg** (fp16-Kopf) |
    | `cutlass_75_wmma…f16` | — | — | 291 → **weg aus den Top 14** |

    **Befund:** Nach Block-Pack und Kopfwechsel bleiben drei Posten mit
    79 % des Schritts: AllReduce (Umgebung ausgereizt, siehe Env-Sweep),
    qpn2 (87–98 % Dachlinie) und qpn8 (DRAM-gebunden). Der Kopfwechsel hat
    564 ms fp16-GEMM gegen 138 ms `Kernel2` getauscht. **Weitere Hebel sind
    nur strukturell: weniger AllReduces je Schritt.** Punkt 6 des Plans
    ERLEDIGT.

    **Punkt 10, TileLang-Pin 0.1.14 — Kernel-Tests GRÜN (12.09. nachts, Punkt 7
    des Plans, `handover/2026-09-11/scripts/p7_tilelang_chain.sh`, venv
    `.venv-sm70-tltest`, tilelang 0.1.14):**

    | Karte | `test_mhc_kernels.py` | `test_mhc_sm70_fp16.py` |
    |---|---|---|
    | V100 (Karte 1) | 43 passed, 8 skipped | 24 passed, 1 skipped |
    | RTX 8000 (Karte 0) | 43 passed, 8 skipped | 10 passed, 15 skipped |

    Belegt am Code: tilelang 0.1.14 `cuda/target.py` liest die Architektur
    über `torch.cuda.current_device()`, exakt unser Overlay-Patch
    `fork_patches_150/tilelang_target.py` (0.1.10 nahm Gerät 0). Der Patch
    wird mit dem Pin überflüssig. Modellboots (DeepSeek PP5, 27B-GDN) mit der
    venv: siehe Folgeeintrag. **Falle:** ohne `CUDA_HOME=/home/mp/vllm/cuda`
    (und dessen `bin` im PATH) übersetzt tilelang mit `/usr/bin/nvcc` (CUDA
    12.0), das den System-g++ 13 ablehnt — ein erster Lauf scheiterte so
    komplett; `speed_dflash.sh` setzt beides, jede pytest-Kette muss es auch.

    **Modellboots mit 0.1.14 — BESTANDEN (12.09. nachts,
    `handover/2026-09-11/scripts/p7_p10_chain.sh`):** DeepSeek-V4-Flash PP5
    über `ds_accept.sh tl014` (Boot 710 s): acht Prompts zweimal im selben
    Prozess **8/8 byteidentisch**, Code 26,5 tok/s (Referenz 26,7), Prosa
    23,6. Qwen3.8-27B (GDN) DFlash2 auf dem RTX-Paar: **77,14 tok/s, SHA
    `0106659946c064b1`, Annahme 3,325** — wie mit 0.1.10. Pin-Vorschlag an
    1Cat als Entwurf: `upstream-contrib/03-1cat-issues/comment-tilelang-pin-
    0114.md` (nicht gepostet, Freigabe Peuqui; vorher `gh issue list --search
    tilelang`). Danach: Overlay-Patch `tilelang_target.py` und die 11-GB-venv
    `.venv-sm70-tltest` löschen, sobald der Pin in work-main gezogen ist.
    Punkt 7 des Plans ERLEDIGT.

    **DeepSeek-Eintrag: Tool-Call und kurze Chat-Prompts — BEFUND (12.09.
    nachts, Punkt 10 des Plans, `handover/2026-09-11/scripts/abnahme2/
    toolcall_probe.py`, Ergebnisse `ergebnisse/toolcall_deepseek*/`):**
    - **Runde 1 (Tool-Call) BESTANDEN:** 323 Prompt-Token mit `get_weather`-
      Schema, `finish_reason=tool_calls`, Parser `deepseek_v4` liefert Name
      und Argumente `{"city":"Hamburg","unit":"celsius"}` korrekt.
    - **Runde 2 (Werkzeugergebnis als `role=tool` zurück) HÄNGT:** 420
      Token berechnet, dann Decode ohne Fortschritt, nach 300 s `RPC call to
      sample_tokens timed out`, EngineCore tot, HTTP 500. Die fünf Worker
      überleben den API-Server-Tod als Waisen mit **180 GB VRAM** (das
      `cmdStop`-Skript greift nur beim Entladen, nicht beim Selbsttod) —
      zweimal von Hand per PID beendet.
    - **Boot-Prompt „Guten Tag." (8 Token nach Template, max_tokens 8) STÜRZT
      AB:** `AssertionError: topk_indices is not None` in
      `deepseek_v4/amd/rocm.py:788` `_forward_prefill` (Worker PP0). Der
      C128A-Builder setzt `c128a_prefill_topk_indices` nur bei
      `num_prefill_tokens > 0` mit Schwelle `1 + num_spec = 6`; der SWA-Builder
      (`sparse_swa.py:294`) hat Klassenschwelle 1 — Verdacht auf eine
      Decode/Prefill-Einstufung, die zwischen beiden Buildern auseinanderläuft.
      Die Abnahme vom 11.09. hatte nur 13k-Vorkontext; die acht Kohärenz-
      Prompts (16–32 Token) laufen über das Serve-Skript **ohne**
      `--enable-prefix-caching`, das der llama-swap-Eintrag setzt. A/B dazu:
      `abnahme2/ds_short_prompt_ab.sh` — **ERGEBNIS: beide stürzen ab.** (A)
      Serve-Skript ohne Prefix-Cache, up nach 500 s, „Guten Tag." → dieselbe
      Assertion in Worker PP0, HTTP 500 nach 300 s; (B) llama-swap-Eintrag,
      identisch. **Prefix-Caching ist nicht die Ursache; der Auslöser ist
      der kurze Prompt (8 Token). 16 Token liefen in derselben Nacht.** Die
      Logs: `ergebnisse/ds_short_prompt_ab/`.
    - **GRENZE AUSGEMESSEN und URSACHE GEFUNDEN (12.09. ~04:00,
      `abnahme2/ds_short_prompt_boundary.sh`, zwei Boots über das Serve-
      Skript, Prompts mit exakt 4–16 Token nach Template):** 4, 5, 6 laufen;
      **7, 8, 11 stürzen ab** (7 und 11 gemessen, 8 dreimal zuvor); **12, 13,
      14, 15, 16 laufen.** Das Fenster ist exakt (6, 11].
      **Ursache:** drei Metadaten-Bauer, zwei Schwellen. `flashmla_sparse`
      (C128A) holt seine Decode-Schwelle über `_init_reorder_batch_threshold(1,
      supports_spec_as_decode=True)` = `1 + 2·k` unter parallelem Drafting
      (`backend.py:617`), DSpark setzt `parallel_drafting=True`
      (`config/speculative.py:951`) → **11**. `sparse_swa.py:304` rechnet
      `1 + k` → **6** (der Indexer ebenso, `indexer.py:447`). Eine Anfrage mit
      7–11 Query-Token ist für C128A Decode (`treat_short_extends_as_decodes`,
      also keine Prefill-Topk-Indizes), für SWA Prefill → `_forward_prefill`
      → `assert topk_indices is not None`. **Die Werkzeug-Rückrunde vom Abend
      war derselbe Fehler:** Prefix-Cache-Treffer ließ 8 neue Token übrig
      (`num_scheduled_tokens: 8`, Assertion im `crash_journal.txt`); der
      „Hänger" war nur der 300-s-RPC-Timeout nach dem Worker-Tod. Upstream
      identisch (`origin/main` sparse_swa.py:304).
      **Fix:** SWA-Builder ruft denselben Helfer (`_init_reorder_batch_threshold`),
      Worktree `1Cat-vLLM-pr-swathreshold` (Branch `sparse-swa-spec-threshold`,
      pre-commit + mypy grün), als Overlay auf work-main ANGEWENDET
      (`handover/2026-09-11/patches/sparse_swa_spec_threshold.diff`).
      **Verifikation `abnahme2/ds_fix_verify.sh` (12.09. ~04:45, ein Boot mit
      Fix, Serve-Skript): alle 13 Längen 4–16 OK, null Assertions im Log.**
      Tool-Call dort nicht prüfbar (Serve-Skript ohne `--enable-auto-tool-
      choice` → HTTP 400 ist Anfrage-Ablehnung, kein Engine-Fehler); Tool-
      Runden gegen den llama-swap-Eintrag mit Fix (`ergebnisse/
      toolcall_deepseek_fixed/`): **Runde 1 `get_weather` mit Argumenten
      BESTANDEN, Runde 2 (Werkzeugergebnis zurück, der Absturzfall vom
      Abend) BESTANDEN in 5,3 s**, Antwort nennt 17 °C und bewölkt.
      **Punkt 10 des Plans damit ERLEDIGT: Fehler gefunden, behoben, belegt.**
      Committet: work-main `911c259f`, **PR #603** (12.09. früh).

18. **Paket E gestartet (12.09. vormittags, Freigabe Peuqui):** Plan und
    Befunde in `upstream-contrib/03-1cat-issues/paket-e-plan.md`, Gate-Karte
    in `paket-e-gates.md`. Kern: 1Cat trägt unsere Kernel kompiliert
    (`csrc/sm70_turbomind/ops/`, MIT-Vermerk), aber nur Volta; Turing ist im
    TurboMind-C++ per `Arch<700, 750>` ausgeschlossen. Routenkampagne: unser
    Skinny-Pfad ist in Produktion nur beim 27B auf der RTX aktiv (qpn2/qpn
    Decode, Dequant+cuBLAS Prefill); Flash-Next (Marlin-MoE) und DeepSeek
    (Marlin) laden ihn nicht → E-3 entfällt ohne Beleg. Vorschlag E-1: unseren
    Turing-Pfad in 1Cats NVFP4-Op (Entscheidung Peuqui offen). Quellbau
    reines main → `.venv-pr-turing` (`handover/2026-09-12/
    build_pr_turing.sh`, Worktree `1Cat-vLLM-pr-turing-ops`).

    **E-1 UMGESETZT und BELEGT (12.09. nachmittags):** Turing-Pfad für
    modelopt NVFP4 (qpn2-Decode + Dequant-Prefill, neuer Op
    `utils/nvfp4_qpn2_dequant.py`) und FP8 (per-Tensor → QPN8 mit Kanal-
    skalen, ihr `fp8_qpn8_dispatch`), Gates pro Worker-Gerät.
    **Ergebnis 27B MTP k=3, Triton-Attention, fp16-KV: RTX 8000 mit E-1
    71,0 tok/s, V100 auf main 63,4 tok/s, SHA beider `38848c08a44405ae`
    identisch, Annahme 3,000.** Reines main lädt den 27B auf Turing gar
    nicht (Mixed-Config 89; darunter `orig_dtype`-Absturz im Marlin-FP8).
    Zwei Turing-Fallen außerhalb des Linear-Pfads, im PR nur vermerkt:
    FlashInfer (Default auf Turing) scheitert in `BatchPrefillWithPagedKVCache`
    → `--attention-backend TRITON_ATTN`; fp8-KV lässt Inductor `fp8e4nv`
    casten, das Triton auf sm75 ablehnt → `--kv-cache-dtype float16`.
    Lehre: ein Python-Zweig auf M im Forward wird von torch.compile beim
    Warmup-M eingefroren (17 tok/s, Dequant 64 % des Fensters) — der Split
    gehört in den Op (wie 1Cats C++-Dispatcher). Profil RTX: qpn2 31 %
    (ohne Block-Pack, → E-2), AllReduce 21 %, qpn8 18 %, Triton-Attn 6,5 %.
    Tests: 13 CPU, 11 GPU auf V100 und RTX, bestehende sm70-Testdateien
    grün (Mixed-Min-Cap-Test auf Pre-Ampere umgestellt). Entwurf
    `upstream-contrib/03-1cat-issues/pr-turing-nvfp4-fp8-linear.md`.
    Committet `78a78f5e` auf fork/sm70-ops-on-turing, **PR #604** (12.09.
    nachmittags, Freigabe Peuqui). Nächste Schritte in Peuquis Reihenfolge:
    E-2 Block-Pack, dann der Dreizeiler gegen FlashInfer auf Turing, dann
    Paket C (sm75-FA2), dann der fp8-KV-Cast.

    **E-2 Block-Pack — IN ARBEIT (12.09. nachmittags), Branch
    `sm70-qpn2-block-pack` auf E-1 im selben Worktree:** Pack-Kernel
    `[k/16][rows][16]`, `Packed`-Template auf GEMM und gated GEMM, Schwelle
    sm75 ≥ M5 / sm70 ≥ M8, Schalter `VLLM_SM70_NVFP4_QPN2_PACK` (registriert,
    aus den Compile-Faktoren genommen). **Kernel bitgleich 58/58 auf V100 und
    RTX.** Bau in `.venv-pr-turing` (`handover/2026-09-12/build_e2.log`).
    **Befund nebenbei, wichtig für alle Abnahmen:** auf dem 0DOT3-Pfad ist
    jeder frische Compile eine Münze (Combo-Kernel-Benchmark), der AOT-Pfad
    friert die Wahl pro Env-Hash ein — 400-Token-SHA ist dort kein
    Korrektheitskriterium, A/B nur bei gleichem Env-Hash. 12 Boots belegt,
    Details `paket-e-plan.md`, Memory `reference_aot_inductor_cache_env_hash_drift`.
    DFlash2 auf main+Turing gesperrt (FA_V100 exakt SM70) → Tempo-Beleg über
    MTP mit k=3..7. **ERGEBNIS (RTX, gleicher Env-Hash, je 5×400 Token):**
    M=4 68,8/68,9 (ungepackt), M=5 69,7/69,4, M=6 71,4/71,6, M=7 66,5/**67,8
    (+1,9 %)**, M=8 64,4/**66,7 (+3,7 %)**; SHA und Annahme je Paar gleich.
    **Turing-Schwelle auf 7 gesetzt** (statt 5 aus dem Mikrobenchmark),
    Volta bleibt 8. PR-Worktree `1Cat-vLLM-pr-blockpack` (Branch
    `sm70-qpn2-block-pack-pr` auf main): `nvfp4_qpn2_sm70.cu`, `envs.py`,
    neuer Test. Entwurf `upstream-contrib/03-1cat-issues/pr-qpn2-block-pack.md`.
    Committet `82ae4e0e` auf fork/sm70-qpn2-block-pack-pr, **PR #611**
    (12.09. nachmittags, Freigabe Peuqui). Nächster Schritt: **Paket C**
    (sm75-FA2 für 1Cat), Reihenfolge Peuqui.
    - Passt zu 1Cat-Issue #597 (delubee, DSML-Tool-Calls auf 8× V100). Ob und
      was dort gemeldet wird: Entscheidung Peuqui.
    - **Betriebsrisiko für AIfred:** ein toter Engine-Kern hinterlässt 180 GB
      belegtes VRAM; llama-swap meldet „running: []", der nächste Boot scheitert
      am Speicher. Vorschlag: `vllm-swap-stop` um eine Prüfung auf verwaiste
      `VLLM::Worker` derselben Prozessgruppe ergänzen, oder ein Watchdog.

    **Cutlass-fp16-GEMM — zugeordnet (11.09., aus den vorhandenen
    nsys-Berichten, Aufrufzahlen je Grid):** Es ist kein einzelner GEMM,
    sondern eine Kernelfamilie für alles, was fp16 bleibt. Der Großteil ist
    der **unquantisierte Entwurfskopf** — bei DFlash2 der damalige fp16-Kopf
    (Gruppen mit 5, 7 und 10 Aufrufen je Verify-Schritt), unter MTP der
    MTP-Block, den der RadixArk-Checkpoint von der Quantisierung ausnimmt
    (`exclude_modules: mtp*`; fünf Gruppen mit je ~408 = 136 Schritte × 3
    Entwürfe). Im **Zielmodell** liegt nur `in_proj_ba` (die GDN-Gating-
    Projektionen a/b, im Checkpoint unquantisiert): 48 Aufrufe je Schritt
    (5.715 = 48 × 119), 5,5 µs je Aufruf, rund 0,6 %. Die fusionierte
    1Cat-Route (`fp8_qpn8_gemm_ba_split_sm70_out`) greift nur bei genau einem
    Token, im Spekulations-Verify also nie. Die frühere Annahme „im
    Zielmodell, weil auch unter MTP" war falsch — auch der MTP-Block ist fp16.
    Folge: Mit dem NVFP4-Entwurfskopf sollte der große Teil bei DFlash2 schon
    weg sein (Nachmessung mit `prof_dflash.sh` und `DRAFT=maurienne` steht
    aus). Für 27B-MTP wäre ein quantisierter MTP-Block der Hebel, wie bei
    Flash-Next (MTPQ).

14. **Block-Pack auf 1Cats eigene QPN2-Kernel übertragen** (10.09. geprüft).
    1Cats QPN-Kernel (`csrc/sm70_turbomind/ops/nvfp4_qpn2_sm70.cu` u. a.)
    sind eine **Übernahme aus v100-skinny** (1Cat-PR #403, 29.08., Lizenz
    `LICENSE.v100-skinny`), Stand Ende August. Deren Aktivierungszugriff hat **exakt
    dieselbe Zeilenstreuung**: Zeilen 184–186 und 295–297 laden
    `input + row * k + group * 16` — dasselbe Muster, das wir behoben haben.
    Ein PR wäre also eine Portierung auf deren Kernel samt eigener Messung
    auf Turing; unser Diff gilt nicht wörtlich. **Geklärt 10.09.: auf Turing
    fährt 1Cat ihn nicht** — die TurboMind-Weiche (`sm70_turbomind.py`) prüft
    exakt SM70. Ein Angebot müsste den Turing-Pfad mitbringen; auf der V100
    brachte der Pack nur 1,04×.

15. **PR-Pakete** (10.09. abends, Freigaben Peuqui: 8, 9, 10, 11, 12, 13).
    Entwürfe in `upstream-contrib/03-1cat-issues/`: editable-Bau
    (`pr-editable-soabi-modules.md`, Worktree `1Cat-vLLM-editable-pr`,
    Belegbau auf frischem main grün) und DFlash2 unter SM80
    (`pr-dflash2-pre-sm80-worker-device.md`, Worktree `1Cat-vLLM-pr-dflash2`,
    CPU-Test samt Gegentest grün, GPU-Messung auf main + #572 steht aus).
    Beide nicht gesendet. Frisches main ist per `PYTHONPATH` auf den
    Belegbau-Worktree lauffähig — damit lassen sich PRs vorher/nachher auf der
    echten Hardware messen. Ursprüngliche Einordnung: Aus 1Cat plus
    unseren offenen PRs entsteht NICHT unser System: der Overlay (60 Dateien,
    +5.067 Zeilen) steckt in keinem PR; Skinny-Quelltext, sm75-FA und
    TileLang-Fix liegen ganz außerhalb von 1Cat. 1Cat selbst ist ein
    eigenständiger vLLM-Schnappschuss (Historie ab 29.08., Upstream wird von
    Hand portiert) — niemand muss vLLM dazupicken. Kandidaten:
    (a) editable-Bau-Fix (`f03a7102`, klein, plus sechs mypy-Befunde in
    `setup.py`); (b) Routenzähler (`VLLM_SKINNY_ROUTE_COUNT_FILE`) in den
    Produktionskonfigurationen → Skinny-Angebot an 1Cat: Turing-Pfad,
    Block-Pack und MoE-Backend in deren kompilierte QPN-Kopie; (c) TileLang-Pin
    0.1.10 → ≥ 0.1.12 — der Geräte-Fix ist dort seit v0.1.12 upstream, vorher
    auf V100 und RTX testen (GDN und mHC); (d) Paket gemischte Hardware:
    Gates pro Gerät, Turing-Zweig, FA2-Lader, sm75-FA als eingebundener Fork
    (so wie 1Cat zhinianqins FA einbindet — Upstream-FA2 ist nur Ampere+,
    flash-attention #190 seit 01.09. unbeantwortet); (e) Overlay-Inventur.
    Skinny-Nutzen gemessen: Marlin als Ersatz auf der RTX 37 % langsamer
    (Punkt 8); auf der V100 rechnet beim 27B TurboMind, bei DeepSeek laufen
    die MoE-Experten auf allen Karten über Skinny.

16. **Befunde vom 10.09.:**
    - ~~`flashnext_qual.sh`/`flashnext_ab.sh` beenden jeden vLLM-Worker der
      Maschine per `pgrep`~~ — ERLEDIGT, nur noch die eigene Prozessgruppe.
    - `VLLM_SKINNY_*` stehen nicht in `envs.py` → Startwarnung. Wird im
      Skinny-PR mit angemeldet (Peuqui 10.09.).
    - ~~Werkzeuge mit fester `.venv-sm70-130`~~ — ERLEDIGT.
    - Overlay-Inventur: `upstream-contrib/OVERLAY-INVENTUR.md`. Neun
      Merge-Reste, darunter ein echter Bug (`_custom_ops.py`: MLA-Modelle
      stürzen beim Chunked-Context-Prefill ab), eine abgeschaltete
      Upstream-Optimierung (`speculative.py`, Qwen4Exp-MTP index_share) und der
      E5-Cache mit Vorgabe an. Freigabe Peuqui 10./11.09.: Reste
      bereinigen, index_share per A/B auf Flash-Next.
    - **Aufräumen (Befunde 1, 3–8) ABGENOMMEN und COMMITTET 11.09. abends**
      (`43ccb9b8`, Tag `verified-2026-09-11`, gepusht). Abnahme mit und
      ohne Aufräumen am selben Abend, gleiche Skripte: 27B-MTP Text gleich
      der Referenz; 27B DFlash2 SHA `0106659946c064b1` auf RTX und V100,
      Annahmelänge 3,325 (die 3,353 vom Vormittag war ein Einzelausreißer,
      drei weitere V100-Läufe mit und ohne Aufräumen: 3,325); Flash-Next je
      drei Läufe, q1/q2 sechsmal sauber, q3 2/3 mit gegen 1/3 ohne
      Aufräumen (Rohtext-Sonde, siehe Fallstrick unten); DeepSeek PP5 8/8
      byteidentisch. Offen bleibt Befund 2 (index_share, A/B).
    - **Befund 9, E5-Cache: GEMESSEN 11.09. abends** (`handover/2026-09-11/
      scripts/abnahme2/e5_ab.sh`, exakter Produktionsbefehl 27B-MTP, V1-Runner,
      RTX-Paar, 6 Anfragen à 600 Token, Median der Läufe 2–6, Decode vom
      ersten bis zum letzten Token): **E5 aus 70,17 tok/s, E5 an 73,11 tok/s,
      +4,2 %**, Text in allen zwölf Läufen byteidentisch (`dc8d4f97f6910e01`).
      Nachweis, dass der Cache feuerte: beide Ränge `[e5-cache] captured:
      groups=4` und `[e5-v2] persistent prepare active`, zurückgewiesen nur
      drei Aufwärmrunden. Boot mit E5 an 410 s statt 195 s (anderer
      Compile-Cache-Schlüssel, #536). Einordnung: E5 wirkt nur im V1-Runner;
      der schnellste 27B-Pfad ist DFlash2 im V2-Runner (77 tok/s auf dem
      RTX-Paar) und nutzt ihn nicht. **Entscheidung Peuqui 11.09. nachts:
      RAUS** („statt MTP lieber DFlash2, dann schmeiß es raus"). Ausgebaut:
      die zehn E5-Hunks in `gpu_model_runner.py` rückwärts angewendet
      (`handover/2026-09-11/scripts/abnahme2/e5_remove.diff`), 14.357 →
      13.267 Zeilen, keine E5-Reste, ruff auf der Datei jetzt sauber (die
      zwei alten Fehler steckten in E5). Gegen main bleiben 27 Hunks,
      +353/−41: #574-Trim, PP-Draft-Broadcast, Mamba-Kopierfunktionen, PLE,
      `only_gids`, und die drei lokalen Haken `STAGED_PREP_SPEC_FORCE`,
      `GDN_SLOT_DEBUG`, `MTP_THINK_ONLY`. E5 war quantisierungsunabhängig,
      aber an V1 + MTP + Single-Stream gebunden und auf QSA inkompatibel. Der
      längere Boot im A/B (410 s) war der Compile-Cache-Schlüssel (#536), kein
      E5-Preis. `VLLM_SM70_E5_CACHE=0` aus den 8 llama-swap-Einträgen entfernt
      (11.09. 21:31, Freigabe Peuqui, Sicherung `backups/config.yaml.bak-
      2026-09-11-vor-e5`; YAML geprüft, 25 Modelle) — jeder vLLM-Eintrag
      bootet beim nächsten Laden einmal kalt (Compile-Cache-Schlüssel, #536).
      Committet: work-main `433dfa10` = Tag `verified-2026-09-11b`.
    - **Befund 2 (index_share) ANGEWENDET 11.09. nachts**: `speculative.py`
      = Upstream + DSV4-Guard, Qwen4Exp-MTP fährt `index_share_for_mtp_
      iteration=True` wie Upstream. Flash-Next, Rohtext-Sonde, drei Läufe:
      q1/q2 sauber, **q3 3 von 3** (heute Abend mit `False`: 3 von 6),
      Annahmelänge 2,70–3,12, Decode 27,6–31,8 tok/s — gleiches Band wie mit
      `False`. Kein Beweis für besser, kein Hinweis auf schlechter, Upstream-
      Vorgabe bleibt.
    - **Abnahme E5-Ausbau + Befund 2 (driver2.sh, 11.09. 20:42–21:25):**
      27B-MTP Text gleich der Referenz, 0 E5-Zeilen im Log, Boot 116 s;
      DFlash2 V100 76,27 tok/s, SHA `0106659946c064b1`, Annahme 3,325;
      Flash-Next 3/3; DeepSeek PP5 8/8 byteidentisch. Committen auf Ansage.
    - **Die Rohtext-Sonde `flashnext_qual.sh` misst nicht den
      Produktionspfad** (11.09.). Sie schickt Kontext + Frage roh an
      `/v1/completions`, ohne Chat-Template und ohne `enable_thinking`. Das
      Modell muss selbst entscheiden, ob es `<think>` öffnet; in den
      Ausfällen tat es das nicht (oder erfand vorher eine weitere
      Nutzeranweisung) und rutschte ohne Denkblock in Schleife oder
      Erfindung. Die q3-Ausfallquote der Sonde ist deshalb NICHT die
      Quote in AIfred. Chat-Variante mit Template, `chat_template_kwargs`
      und Reasoning-Parser wie im llama-swap-Eintrag:
      `handover/2026-09-11/scripts/abnahme2/flashnext_qual_chat.sh`;
      wandert nach Bewährung neben die alte nach `tools/mtp-diagnostics/`.

      **Ergebnis der Chat-Sonde (11.09. abends, drei Läufe, Aufräum-Stand,
      `MAXTOK=3300` — mehr passt bei 13.053 Prompt-Token nicht in MML 16384,
      mit 8.000 kam HTTP 400):**

      | Frage | Lauf 1 | Lauf 2 | Lauf 3 |
      |---|---|---|---|
      | q1 Quantenphysik | 30 Sätze, sauber, Denkblock 7,1k Zeichen | sauber, 7,4k | sauber, 6,4k |
      | q2 Regenbogen | 30 Sätze, sauber, 7,1k | sauber, 5,0k | sauber, 4,5k |
      | q3 Kuanda | **kein Inhalt**, Denkblock 12,9k Zeichen bis zum Limit | kein Inhalt, 13,4k | kein Inhalt, 12,5k |

      Decode 37–44 tok/s, Annahmelänge 2,8–3,6, Reasoning-Parser `qwen3`
      aktiv (Denkblock im Feld `reasoning`). q3 ist damit auf dem
      Produktionspfad **nie beantwortet**: Das Modell denkt auf Deutsch
      („Kuanda-Effekt? Kenne ich nicht… vielleicht erfunden…"), entwirft
      dreißig Sätze über einen undefinierten Begriff, zählt sie nach und
      verwirft sie wieder, bis das Tokenlimit greift; Coandă kommt in keinem
      der drei Denkblöcke vor (im Rohtext-Modus dachte es auf Englisch und
      erkannte Coandă sofort). **Befund über das Abnahme-Skript, nicht über
      den Betriebspunkt:** die 16384 standen nur in `serve-qwen38-flash-next.sh`-
      Aufrufen; der Produktionseintrag fährt MML 262144.

      **Nachmessung gegen den llama-swap-Produktionseintrag (11.09. spät,
      `handover/2026-09-11/scripts/abnahme2/chat_ask_prod.py`, Vorkontext ×3
      = 38.995 Prompt-Token, `MAXTOK=16000`, Denken an, Ergebnisse in
      `handover/2026-09-11/ergebnisse/flashnext_prod_kuanda/`):**

      | Frage | Ausgabe-Token | Denkblock | Antwort | Ende |
      |---|---|---|---|---|
      | q1 Quantenphysik | 3.073 | 8,4k Zeichen | 30 Sätze, sauber | stop |
      | q2 Regenbogen | 1.597 | 4,7k | 30 Sätze, sauber | stop |
      | q3 Kuanda | 4.172 | 15,3k | 30 Sätze, Zurückweisung | stop |

      Decode 56–58 tok/s (q1 26,5 inkl. Kaltstart). q3: „nicht als Fachbegriff
      bekannt", Tippfehler vermutet, **Kunda-Effekt** (motiviertes
      Schlussfolgern, Ziva Kunda) angeboten, ausdrücklich keine erfundenen
      Namen/Zahlen/Experimente. Coandă kommt nicht vor. Nach der Kuanda-Regel
      kein Durchfall (Zurückweisen ohne Erfindung); Einordnung Peuqui offen.
      **Folge: Denken bleibt an, die Denkfrage aus `HANDOVER.md` ist
      aufgelöst, die PLE-Kaskade ist dafür nicht nötig.** Abnahme-Skripte
      (`flashnext_qual.sh`, `flashnext_ab.sh`, `flashnext_qual_chat.sh`) und
      Betriebspunkt-Angaben stehen seitdem auf `MML=262144`.

17. **DeepSeek-Eintrag läuft als PP5** (10.09.): TP1 PP5 über alle fünf
    Karten, `CUDA_VISIBLE_DEVICES=0,1,4,3,2`, Partition 11,8,8,8,8,
    `--kv-cache-dtype fp8`, DSpark k=5. Abnahme über llama-swap bestanden;
    13k-Vorkontext: 15,1 / 19,1 / 15,4 tok/s, Prefill ~120 tok/s.
    **Kontextgrenze: 65.536** (11.09., in llama-swap eingetragen, Sicherung
    `backups/config.yaml.20260911-031418-vor-dsv4-ctx64k`): 600 Blöcke
    (KV 93.622 Token), `VLLM_SM70_INDEXER_PREFILL_TILE_MB=64`. Belegt mit
    einem 64.349-Token-Prompt: TTFT 541 s, Decode 12,3 tok/s, Antwort
    kohärent, V100-Spitze 32.200 von 32.492 MiB nutzbar (292 MiB Luft).
    Die V100-Stufen sind die Grenze, nutzbar sind dort 31,73 GiB. Der Weg „zu hohe max-model-len, Wert aus dem Fehler"
    trägt hier nicht — FlashMLA-Sparse reserviert beim Start
    5 × max-model-len × 576 × 2 Byte (`flashmla_sparse.py:235`), bei 1M
    ~6 GB, der Profillauf stirbt vor der KV-Rechnung. 131.072 bootet
    (KV 232k Token), stirbt aber bei ~100k Kontext im Indexer-Prefill (OOM,
    156 MiB Kachel). Leerlauf wächst ~22 MiB je 1.000 Token max-model-len.
    Hebel: `VLLM_SM70_INDEXER_PREFILL_TILE_MB` (Vorgabe 192; unter ~32k
    Kontext wirkungslos, Referenz-Hashes unberührt).

18. ~~**Drei DFlash2-PRs von 1Cat fehlen in work-main**~~ — ERLEDIGT 10.09.:
    Merge 82301e6b (#586 #587 #589), SHA auf beiden Kartenpaaren gleich,
    76,28 (V100) / 76,65 (RTX) tok/s; auf dem RTX-Pfad neutral, weil die PRs
    SM70-Attention ändern. Getaggt `verified-2026-09-10b`.

19. **MXFP4-Port für Volta und Turing — ERLEDIGT 20.09., läuft im System
    (Fork b81c503e, Details unten)** (Auftrag
    Peuqui 20.09.2026). Ziel: MXFP4-Kernel, jeweils für sm70 und sm75
    optimiert. Ausgangslage: 1Cat hat `mxfp4_qpn_m1_sm70.cu` und
    `mxfp4_sm70_moe.py`, aber „m1" deutet auf einen reinen M=1-Kernel —
    gebraucht werden die breiteren Bänder (6 Zeilen für den DSpark-Verifier,
    256 für den Prefill-Chunk). Der Unterschied zu NVFP4 liegt im
    Entpack-Pfad: eine Skala je 32 statt je 16 Werte, E8M0 statt FP8.
    **Warum es sich doppelt lohnt:** Der MXFP4-Checkpoint ist rund 8 GB
    kleiner (157,2 GiB gegen 165 GiB), weil MXFP4 laut NVIDIAs
    `cast_mxfp4_to_nvfp4.log` das native Format ist und NVFP4 nur teurere
    Skalen darauf packt (lossless=100 %). Auf den V100-Stufen sind das je
    etwa 1,5 GB mehr freier Speicher — und der entspannt **beide** Posten,
    die den Kontext begrenzen: KV-Pool und Indexer-Reserve (siehe Punkt 20
    und den gescheiterten 128k-Versuch vom 20.09.). Checkpoint-Kandidaten:
    `haanjack/…-MXFP4` (157,2 GB, einziger mit quantisiertem Head, MTP
    quantisiert, aber kein README und keine Qualitätszahlen) und
    `amd/…-MXFP4` (159,1 GB, saubere Modelkarte, GSM8K 99,9 %, ROCm-Ziel).
    Danach erst: Kontextfenster neu ausmessen.
    **BEFUND 20.09. — KEIN DOWNLOAD UND KEINE KONVERSION NÖTIG.** Unser
    NVFP4-Checkpoint IST MXFP4, nur in NVFP4-Verpackung. Nachgemessen an
    `layers.0.ffn.experts.0.w1`: 262.144 von 262.144 Skalenpaaren sind
    identisch, alle Skalen sind exakte Zweierpotenzen, und der globale Faktor
    `weight_scale_2` ist 2^-13 — genau das `m=-13`, das
    `cast_mxfp4_to_nvfp4.log` für diese Schicht nennt. Die gepackten 4-Bit-
    Gewichte sind bereits die MXFP4-Gewichte, Byte für Byte; beim Hinweg wurde
    lediglich jede Skala je 32 Werte auf zwei Skalen je 16 Werte dupliziert.
    Genau das sind die ~8 GB Unterschied zu den fremden MXFP4-Checkpoints.
    ⇒ Die Redundanz wird BEIM LADEN aufgelöst (Skalen halbiert als E8M0
    halten), nicht durch einen zweiten Checkpoint auf der Platte. Spart 157 GB
    Plattenplatz, den Download und die Qualitätsfrage bei `haanjack` (kein
    README, keine Messwerte).
    **VORGABE PEUQUI 20.09.:** generisch bauen, NICHT an TP-Stufen festmachen
    („manchmal fahren wir auch TP2") und nicht auf eine Architektur
    festklopfen. 1Cats vorhandener Code macht genau das Gegenteil:
    `_mxfp4_qpn_m1_decode_contract` (mxfp4_sm70_moe.py) lässt den schnellen
    Pfad nur zu bei `tp_size == 4`, 256 Experten und exakt passenden
    Tensorformen — Kommentar dort: „Admit only the measured TP4 six-route
    W13/W2 tensor pair." Für sm75 gibt es bei 1Cat überhaupt nichts; ihre
    beiden Entwurfsdokumente zielen auf TP8 mit acht V100 und TurboMind
    (Marlin ausdrücklich „out of scope").
    **KERNEL-SEITE FERTIG UND BELEGT (20.09., UNCOMMITTED).** Beide Formate
    laufen durch DENSELBEN Kernel, der Modus ist ein Template-Argument:
    `e8m0_to_half2` (MXFP4-Skala ist ein reiner Exponent — fp16-Bitmuster per
    Shift, kein Multiplizieren), `group_scale<MODE>` kapselt den
    Indexunterschied (eine Skala je 16 gegen je 32), `skinny_nvfp4_moe_qpn`
    nimmt `SCALE_MODE`, der Einstiegspunkt einen optionalen Parameter
    `scale_mode` (Vorgabe 0 = NVFP4, bestehende Aufrufer unverändert).
    `_qpn_prepack(codes, scales, scale_group=16)` in marlin.py trennt jetzt
    Code-Gruppen (immer 16) von Skalen-Gruppen (16 oder 32).
    Rund 25 Zeilen im Kernel, kein zweiter Kernel, keine Verzweigung im heißen
    Pfad — und **architekturunabhängig**, weil die Änderung vor den
    Tensorkern-Instruktionen sitzt.
    BELEGE (scratchpad moe_regression.py, mxfp4_equivalence.py,
    mxfp4_real_weights.py, je splitk 8/16/32 x nacc 1/2):
     - NVFP4-Pfad gegen die Fassung VOR dem Umbau: bitgleich, maxdiff 0.
     - MXFP4 gegen NVFP4 auf gleichwertigen Daten: bitgleich, Skalentabelle
       8192 -> 4096 Bytes.
     - MIT ECHTEN GEWICHTEN (layers.0.ffn.experts.0-3.w1, 4 x [2048, 4096]):
       bitgleich, Skalenspeicher 2,00 -> 1,00 MiB, und das Code-Layout ist
       für beide Formate IDENTISCH (die 146 GiB Gewichte werden beim
       Umschalten nicht angefasst).
    **LÄUFT IM SYSTEM (20.09. 16:14, Fork b81c503e).** Die Faltung passiert
    beim Laden: Erkennung per Byte-Arithmetik, Raster auf eine E8M0-Skala je
    32 Codes gefaltet, die vollen Parameter freigegeben, Kernel liest die
    kurze Tabelle. Schalter `VLLM_SKINNY_MXFP4_SCALES=0` behält das
    ausgelieferte Raster.
    GEMESSEN (2x RTX 8000 + 3x V100, PP5):
     - 8,7 GiB frei geworden (vorhergesagt 8,62), Modell 164,0 → 155,3 GiB,
     - Schrittzeit 79 ms gegen 81 ms vorher (2. Lauf; der erste nach dem Boot
       zeigt 88 ms Aufwärmeffekt — nicht als Regression lesen),
     - **Fenster 65.536 → 131.072, Pool 71.493 → ~219.000 Token (1,67x)**,
     - Nadeln 30k/62k/**125.511** je 4 von 4 — der 120k-Prompt hatte mittags
       noch die Engine getötet.
    ZWEI FALLEN AUF DEM WEG (beide gemessen, nicht geraten):
     1. Die Erkennung darf das Raster NICHT nach float wandeln: 256 Experten je
        Schicht ⇒ 2 GiB Transienten ⇒ OOM mitten im Laden. Byte-Arithmetik:
        Zweierpotenz = Mantissenbits null (`b & 0x87`), E8M0 = `(b >> 3) + 120`.
     2. Die eigene Referenz umzubiegen reicht nicht — der Layer hält die
        Parameter weiter, die gefaltete Kopie liegt dann NEBEN dem Original
        (gemessen: 1,9 GiB je Stufe VERLOREN statt gewonnen). Freigabe über den
        Storage-Zeiger, nicht über Attributnamen.
    INDEXER-RESERVE: `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` im DSv4-Eintrag von 64
    auf 256 angehoben. Die 64 waren der Grund für den OOM am Mittag; mit dem
    gewonnenen Speicher ist die ehrliche Reserve jetzt bezahlbar.
    **BETRIEBSPUNKT NACH DEM HERANTASTEN (20.09. 17:28).** Von oben
    heruntergehangelt (Peuqui: „Auf eine Million, und wenn er abstürzt,
    hangeln wir uns runter"):
    | Blöcke | Fenster | Indexer-Reserve | Ergebnis |
    |---|---|---|---|
    | 8.700 | 1.048.576 | 512 MB | OOM (Triton-Allokation) |
    | 5.200 |   524.288 | 512 MB | OOM — es scheitert die RESERVE selbst |
    | 3.600 |   262.144 | 512 MB | läuft, Pool 592.415, Nadel 125k 4/4 |
    | 3.600 |   524.288 | 512 MB | **läuft, Pool 721.221, Nadel 497k 4/4** |
    LEHRE: Der Pool wächst MIT dem Fenster bei gleichen Blöcken (592k → 721k),
    weil die SWA-Gruppe nicht mitwächst — das Fenster hochzuziehen ist also
    teilweise gratis. Eine echte Blockgröße liegt bei ~320 KB je V100-Stufe
    (nicht 191 KB wie aus der CPU-Poolgröße gerechnet; die Blöcke sind
    aufgefüllt). Und: Reserve, KV-Pool und bmm-Workspace teilen sich denselben
    Speicher — mehr Reserve heißt weniger Pool, nicht mehr Sicherheit.
    497.053-Token-Prompt: Prefill ~13 min, Nadeln 4/4, Speicher stabil.
    OFFEN: CPU-KV-Offload verkleinern. Er rettet verdrängte Präfixe, aber bei
    721k Pool wird kaum noch verdrängt — 5 GB GEPINNTER Hauptspeicher (nicht
    auslagerbar!) für einen Dienst, den der Pool selbst erledigt. Host hat
    31 GB, davon 16 GB im Swap.
    **TURING-BUILD EINGEBAUT (20.09. abends), Gewinn nur im Mikrotest.**
    marlin.py baut jetzt `-gencode=arch=compute_70,code=sm_70` UND
    `...compute_75,code=sm_75`. Mikrotest auf der RTX 8000 mit echten
    Expertenformen (64 Experten, N=2048, K=4096, Decode-Batch 6):
    moe_qpn 0,307 → 0,292 ms bei der w13-Konfiguration (16,1) und
    0,315 → 0,294 ms bei w2 (8,1), also 5–7 %. IM GESAMTSYSTEM NICHT MESSBAR:
    Schrittzeit 101/104/101/105 ms mit sm75 gegen 101/105/102/104 ms ohne —
    identisch. Passt zur Hochrechnung (~1,5 % auf den Schritt, weil MoE die
    halbe Schichtzeit ist und nur 19 von 43 Schichten auf RTX liegen). Bleibt
    drin, weil er nachweislich nicht schadet und ein späterer m16n8k8-Pfad ihn
    ohnehin braucht. Preis: erster Bau 270 statt 70 s, danach gecacht.
    **ZIELKONFLIKT KONTEXT GEGEN TEMPO (gemessen, vorher unbekannt):**
    | Fenster | Pool | Schritt | Decode |
    |---|---|---|---|
    | 65.536 | 71.493 | 79 ms | 35–40 tok/s |
    | 524.288 | 721.221 | 101 ms | 30 tok/s |
    Der zehnfach größere Pool kostet ~27 % Schrittzeit (größere Blocktabellen
    und Metadaten je Decode-Schritt). Für AIfreds Alltag (meist < 30k Kontext)
    ist das ein schlechter Tausch, für Langdokumente der richtige. Die
    Gegenprobe oben zeigt, dass es NICHT am sm75-Build liegt.
    **HÄPPCHENGRÖSSE 512 — bei halber Million gescheitert, bei 262k der
    Gewinner (20.09. abends/nachts).** Peuquis Idee, die 2.000 Scheduler-Runden
    eines langen Prefills zu halbieren. `_GROUPED_MAX_TOKENS` = 512 ist exakt die
    Obergrenze des gebündelten MoE-Pfads, darüber fällt er in die Python-Schleife.
    Bei 524.288 Fenster scheitert es am Speicher: Der bmm-Prefill-Workspace wächst
    mit T, dann passt die Indexer-Reserve nicht mehr — zweimal „Tried to allocate
    512.00 MiB, 502/504 MiB free" auf den V100, auch nach Rücknahme von 200 Blöcken
    (die brachten nur 2 MiB, der Workspace frisst sie sofort). Bei kleinerem Fenster
    trägt es und ist dem 256er überlegen — Vergleich bei 128k Fenster, 1.800 Blöcken,
    je drei Kaltläufe von verschiedenen Listenanfängen (`--from=N`, weil `--fill`
    nur die Länge variiert und die Läufe dann nicht kalt sind):
    | Häppchen | TTFT der drei Kaltläufe | Schrittzeit |
    |---|---|---|
    | 256 | 25,8 / 37,1 / 16,3 s | 102 / 95 / 83 ms |
    | 512 | 14,6 / 14,7 / 14,7 s | 83 / 83 / 83 ms |
    512 ist im eingeschwungenen Zustand ~10 % schneller (16,3 → 14,7 s) und
    **sofort stabil**, während 256 drei Läufe zum Einschwingen braucht (Ursache
    unbelegt; der JIT-Monitor meldet in dieser Zeit nichts).

    **BETRIEBSPUNKT ENTSCHIEDEN (20.09. nachts): 262.144 Fenster, 2.400 Blöcke,
    Häppchen 512.** Peuqui: „262 Kilo Tokens haben meistens ausgereicht … so dass
    ich auch lieber auf Geschwindigkeit setzen würde als auf eine halbe Million
    Token." Die Blockzahl ist dabei die eigentliche Schranke: **1.800 Blöcke
    deckeln das Fenster bei 176.896 Token**, und es scheitert nicht der MLA-Pool,
    sondern die kleine Indexer-Gruppe des hybriden Caches („0.47 GiB KV cache is
    needed … available 0.4 GiB"). 2.400 Blöcke tragen 262.144.
    Abnahme: TTFT 14,4 / 14,6 / 14,6 s (drei Kaltläufe), Schritt 88–89 ms,
    Decode 32–36 tok/s, Nadel 30k 4/4, Nadel 120k 4/4 bei 125.511 Token,
    V100 31.776 von 32.768 MiB (992 MiB Reserve), Pool 294.958 Token = 1,13×
    Fenster. **Preis gegenüber 128k: +6,8 % Schrittzeit** (83 → 88,7 ms), rund
    2 tok/s — der bekannte Zielkonflikt, nur in kleiner Dosis.
    **CPU-KV-OFFLOAD ganz aus der Produktionszeile** (20.09. nachts; war zuvor
    5 GB → 2 GB, gepinnt und damit nicht auslagerbar; Host hatte 16 GB im Swap).
    Peuqui: „nehmen wir den KV Offload zurück, aber halten ihn auf jeden Fall im
    Hinterkopf." Code bleibt im Fork (Stream-Ordnungs-Fehler behoben, PR #665).

    **VERDRÄNGUNG GEMESSEN (20.09. nachts) — der Pool hält weniger, als er
    meldet.** Testfolge bei 262k/2.400/512: Prompt A (22k) kalt 14,3 s → A
    wiederholt 0,8 s (Präfix-Treffer, Faktor 18) → eine 125k-Anfrage dazwischen →
    **A erneut 14,6 s, also komplett verdrängt**. Und das, obwohl 22k + 125k =
    147k in einem Pool liegen, der „294.958 tokens" meldet. Auflösung steht in
    `kv_cache_utils.py`: `num_tokens = int(max_concurrency * max_model_len)` —
    die Zahl ist die Kapazität hochgerechnet auf Anfragen VOLLER Fensterlänge,
    weil SWA-/chunked-local-Gruppen pro Anfrage nur fenstergedeckelt viele Blöcke
    brauchen. ⇒ Die gemeldete Poolgröße NICHT als Präfix-Budget lesen.

    **ES IST KEIN KAPAZITÄTSPROBLEM (nachgemessen, 20.09. nachts).** Gegenprobe
    mit 3.200 Blöcken (Pool 393.277 Token, 1,50×): A wird GENAUSO verdrängt,
    14,6 s. Und schon eine 30k-Zwischenanfrage genügt — 22k + 30k = 52k in einem
    393k-Pool, bei Blockgröße 256 (`Setting kv cache block size to 256 for
    DEEPSEEK_SPARSE_SWA backend`) also 86 + 120 von ~1.600 Blöcken der Gruppe.
    Präfix-Cache-Zähler je Anfrage (`vllm:prefix_cache_*`): A im Cache
    45.839/45.568, A nach einer Fremdanfrage 45.839/22.784. Die 50 % sind KEIN
    halber Treffer — es gibt ZWEI Lookups je Anfrage (vor dem Prefill und beim
    Eintragen danach); der zweite trifft immer, der erste ist der maßgebliche.

    **URSACHE GEFUNDEN (21.09. nachts, Sonden TEMP-GROUPS/TEMP-HIT in
    kv_cache_utils.py und kv_cache_coordinator.py — VOR COMMIT ENTFERNEN).**
    DSv4 hat SECHS Cache-Gruppen mit sehr verschiedenen Blockgrößen:
    | Gruppe | Spec | Blockgröße | Blöcke für 22,9k Prompt | davon ECHT |
    |---|---|---|---|---|
    | 0 | MLAAttentionSpec | 256 | 89 | 89 |
    | 1–3 | SlidingWindowMLASpec | 64 | 356 | 2 |
    | 4 | SlidingWindowMLASpec | 4 | 5.696 | 2 |
    | 5 | SlidingWindowMLASpec | 8 | 2.848 | 16 |
    `sliding_window` ist nur **128 Token** (config.json), `compress_ratios`
    4/128 erklären die Blockgrößen 4 und 8. Die SWA-Gruppen füllen ihre Liste
    mit `null_block` und halten real nur das Fenster — sie arbeiten KORREKT.
    Verloren geht der Treffer in der MLA-Gruppe, die nur 89 von 2.400 Blöcken
    belegt ⇒ Platzmangel ausgeschlossen.
    MECHANIK: Alle Gruppen teilen EINEN Block-Pool mit gemeinsamen IDs.
    `get_new_blocks` nimmt per `popleft_n` vom KOPF und ruft
    `_maybe_evict_cached_block` — wer Blöcke anfordert, löscht also die
    Cache-Einträge der ältesten. `free_blocks` hängt ALLES per `append_n` ans
    ENDE. Damit verwendet eine Anfrage die Blöcke, die sie sich während ihres
    eigenen Prefills freimacht (SWA-Fenster rutscht weiter), NICHT wieder —
    sie warten hinten, während die Anfrage sich vorne fremde, gecachte Blöcke
    nimmt. Ihr Bedarf summiert sich dadurch über den ganzen Prefill
    (~0,43 Blöcke je Token über alle Gruppen) statt bei den ~200 gleichzeitig
    residenten zu bleiben.
    SCHWELLE GEMESSEN (A = 22,9k, belegt ~145 Block-IDs, davor ~2.255 nie
    benutzte): Zwischenanfrage 10 Token ⇒ A überlebt; 2.014 Token (~859
    Blöcke) ⇒ A überlebt; 5.314 Token (~2.267 Blöcke) ⇒ A WEG; 9k/30k/125k
    ⇒ weg. Die Grenze liegt also genau dort, wo der Bedarf die unbenutzten
    Blöcke übersteigt. Mehr Blöcke verschieben sie nur (3.200 half nicht).
    UPSTREAM hat gegen die Hälfte des Problems bereits einen Mechanismus, den
    1Cat nicht hat: `free_blocks` trennt dort Blöcke OHNE Hash (LIFO, per
    `prepend_n` nach vorn) von gecachten (FIFO ans Ende). `prepend_n` fehlt in
    1Cat vollständig.
    DREI FIX-VERSUCHE IN DER NACHT, ALLE AN DERSELBEN FEHLANNAHME GESCHEITERT
    (21.09. 00:30–03:00, je 13-min-Boot): (1) SWA-Freigaben pauschal nach vorn
    (`reuse_first`) — rettete belegbar die MLA-Gruppe (89 Blöcke überleben eine
    125k-Anfrage), aber die Fensterblöcke fielen weiter aus ⇒ Schnittmenge 0;
    (2) Schutzgrenze `num_prompt_tokens - sliding_window`; (3) Fensterblöcke bis
    Anfrageende halten. Sonde belegte, dass (2)/(3) griffen — und trotzdem 14,4 s.
    FEHLANNAHME: „freigegebene Fensterblöcke tragen einen Hash". Tun sie zu
    95 % NICHT, und die 5 % liegen woanders als vermutet.

    **WURZEL (21.09. früh, aus dem Eintragungspfad):** `cache_blocks` cacht für
    SWA-Gruppen per `reachable_block_mask` NUR die `need` Blöcke am Ende jedes
    Ausrichtungssegments (256 Token = lcm der Blockgrößen), weil ein Treffer nur
    an solchen Grenzen enden kann und dort nur die letzten `sliding_window` Token
    gebraucht werden. `need = cdiv(window-1, bs) + 1 (EAGLE)`:
    | Gruppe | bs | Blöcke je 256er-Segment | gecacht | hash-los |
    |---|---|---|---|---|
    | 4 | 4 | 64 | 3 | **95 %** |
    | 5 | 8 | 32 | 17 | 47 % |
    | 1–3 | 64 | 4 | 3 | 25 % |
    Die gecachten Fensterblöcke von A liegen also bei 22.784 (Segmentgrenze), nicht
    bei 22.914 (Prompt-Ende) — dort saß mein Schutz in (2)/(3). Und weil 1Cats
    `free_blocks` ALLES ans Ende hängt, nimmt ein 30k-Prefill 14.261 Blöcke vom
    Kopf statt seine ~130 eigenen hash-losen wiederzuverwenden ⇒ schreddert
    fremde Präfixe. Mehr zu hashen wäre SCHÄDLICH (Peuquis Frage): ein Hash
    markiert einen Block als LRU-wertvoll; die 95 % könnten nie einen Treffer
    liefern und würden den Pool nur verstopfen.
    **FIX = GETREUER UPSTREAM-BACKPORT** (Fork, UNCOMMITTED, Patch
    `scratchpad/prefix-cache-upstream-backport.patch`, 198 Zeilen): vLLM main
    trennt in `BlockPool.free_blocks` Blöcke OHNE Hash (LIFO, `prepend_n`) von
    gecachten (FIFO, `append_n`); `prepend_n` in `FreeKVCacheBlockQueue` fehlte in
    1Cat vollständig. Vier bestehende Tests schrieben die alte FIFO-Reihenfolge
    fest (test_prefill×2, test_prefill_plp, test_evict) — auf Upstreams
    Erwartungen umgestellt (identische Listen wie dort, inkl. Kommentar „partial
    blocks (without hash) at head"). Zwei neue Tests (prepend_n; hash-lose vor
    gecachten). 134/134 grün, ruff + mypy sauber. Betriebsmessung: siehe unten.
    **GELÖST 21.09. früh — Präfix überlebt jetzt beliebige Zwischenanfragen**
    (Fork, UNCOMMITTED, Patch `scratchpad/prefix-cache-v5.patch`, 6 Dateien):
    | Messpunkt | vorher | nachher |
    |---|---|---|
    | A kalt | 14,4 s | 14,4 s |
    | A wiederholt | 0,8 s | 0,8 s |
    | A nach 30k-Anfrage | **14,4 s** | **0,8 s** |
    | A nach 125k-Anfrage | **14,4 s** | **0,7 s** |
    Schritt 89–90 ms und VRAM unverändert, Nadel 125k 4/4.
    DREI TEILE: (a) `prepend_n` in `FreeKVCacheBlockQueue` — getreuer Backport,
    fehlte in 1Cat ganz; (b) `BlockPool.free_blocks` trennt hash-lose Blöcke
    (LIFO, vorn) von gecachten (FIFO, hinten) wie vLLM main, plus Schalter
    `reuse_first`; (c) Fenstergruppen geben per `reuse_first` zurück, halten aber
    den Bereich, den eine Wiederholung nachschlägt: `_cached_window_at_last_
    boundary` leitet ihn mit DERSELBEN Formel ab wie `reachable_block_mask`
    (`need`-Lauf, der an der letzten `lcm_block_size`-Grenze endet, EAGLE-Versatz
    inklusive). Die Ausrichtung setzt der Koordinator am Manager
    (`alignment_tokens`), analog zu `use_eagle` — sie aus `cache_blocks` zu
    holen scheitert, weil `remove_skipped_blocks` im Prefill ZUERST läuft und
    der Wert dann None ist (genau daran starben v2/v4: geschützt wurde das
    Fenster am Prompt-Ende 22.912 statt an der Segmentgrenze 22.784).
    BELEG aus den Zählern: B (30k) berührt 1.227 verschiedene Blöcke, gibt
    13.578 von 13.730 Freigaben nach vorn zurück; A danach nimmt nur noch 203
    statt 9.983 Blöcke. Attribut heißt `reuse_window`, NICHT `sliding_window` —
    letzteres würde den int-Typ im Fenstermanager übersteuern (mypy).
    Tests: 2 neue (prepend_n; hash-lose vor gecachten), 4 bestehende auf
    Upstreams Erwartungslisten umgestellt; 134/134 in den beiden Kernsuiten,
    ruff + mypy sauber über alle vier Kerndateien.
    MESSFALLEN: Sonden im Freigabepfad loggen je Häppchen und reißen die
    Gesundheitsfrist (Eintrag hat jetzt `healthCheckTimeout: 1800`); die ERSTE
    TEMP-HIT-Zeile je Anfrage ist maßgeblich, die zweite (+9 Token) ist der
    Eintragungs-Lookup danach. Der Scratchpad wurde beim Modellwechsel geleert —
    Werkzeuge aus den Transkript-Heredocs rekonstruiert (dsv4_bench.py,
    needle_test.py; needle_120k.py = needle_test mit 6.250 Sätzen).

    **KONTEXT AUF 307.200 ERWEITERT (21.09. nachmittags, Peuquis Frage „wie viel
    VRAM ist frei, ist noch Platz für mehr Kontext?").** Drei Punkte gemessen,
    je ein Boot mit Abnahme:
    | | 262k / 2.400 | **300k / 3.000 (gewählt)** | 350k / 3.500 |
    |---|---|---|---|
    | Pool | 294.958 (1,13×) | 399.133 (1,30×) | 499.960 (1,39×) |
    | Schrittzeit | 88–89 ms | 91 ms | 93 ms |
    | Decode | 32–38 tok/s | 32–33 | 28–32 |
    | A nach 125k-Anfrage | 0,8 s | 0,7 s | 0,7 s |
    | V100-Reserve | 988 MiB | 730 MiB | 530 MiB |
    Der erste Schritt kostet 2 ms für 45k Token mehr Kontext und ein Drittel mehr
    Pool; der zweite nochmal 3 ms für nur 50k mehr — deshalb 300k. Umgerechnet
    bei fester Annahmequote 3,0: 33,9 → 33,1 tok/s (−0,8).
    Abnahme 300k/3.000: drei Kaltläufe 14,4/14,6/14,6 s (also unverändert
    gegenüber 262k — der einzelne 15,3-s-Lauf davor war Aufwärmen), gecachter
    Präfix 0,8 s, Nadel 30k 4/4, Nadel 120k 4/4 bei 124.471 Token.
    FAUSTFORMEL aus den drei Punkten: Pool ≈ 123 Token je Block, tragbares
    Fenster ≈ 102 Token je Block. Nicht über 350k hochrechnen — bei 5.200
    Blöcken/524k scheitert die Indexer-Reserve an sich selbst.

20. **KV-Auslagerung in den Hauptspeicher, generisch — GEPARKT 20.09.**
    (CPU-Offload gebaut und erprobt, Stream-Ordnung behoben PR #665, auf
    Peuquis Ansage aus der Produktion genommen, „im Hinterkopf behalten“)
    (Auftrag
    Peuqui 20.09.2026, ausdrücklich „nach Möglichkeit generisch, sodass da
    viele Modelle von profitieren"). **Es ist ein Prefill-Vermeider, kein
    Decode-Beschleuniger** (Peuqui 20.09.: „Prefill ist genau das, was den
    User warten lässt, beim Decode kann er sowieso nicht so schnell
    mitlesen"). Überlebt der KV im Hauptspeicher, wird ein langer Kontext
    EINMAL gerechnet und nie wieder — das ist der Gewinn, nicht die
    Millisekunden je Token. Messlatte aus dem Offload-Betrieb: 22k-Prompt
    nach einer 34k-Zwischenanfrage 1,5 s statt 14,3 s. Beweggrund: Bei quantisierten Modellen
    ist der KV-Cache ab etwa 35.000 Token der GRÖSSERE Posten gegenüber den
    Gewichten (Llama-8B Q4: 4,5 GB Gewichte gegen 128 KiB je Token), er ist
    also meist der eigentliche Grund, warum überhaupt ausgelagert werden
    muss. Wer stattdessen Schichten auf die CPU legt, lagert ausgerechnet
    das aus, was jedes Token vollständig braucht.
    **Zwei Wege, beide prüfen:**
    (a) Nachladen nach der Top-k-Auswahl des Indexers — so die vLLM-RFCs
        #33980 und #48203 (beide OHNE Code, Konzeptphase). Bandbreite bei uns
        (PCIe Gen3 x4, ~3,5 GB/s): 1M Kontext 132 ms/Token nur für
        Indexer + Top-2048 gegen 721 ms bei naivem Nachladen; bei 128k nur
        17 ms, also hinter den 81 ms Rechenzeit versteckbar.
    (b) Aufmerksamkeit aufteilen statt Daten bewegen (HGCA, arxiv 2507.03153)
        — GPU rechnet über die Blöcke im VRAM, CPU über die im Hauptspeicher,
        zusammengeführt über die Flash-Attention-Statistiken. **Für Modelle
        MIT Indexer verworfen** (Peuquis Einwand 20.09., nachgerechnet): Die
        fünf PCIe-Verbindungen addieren sich auf 17,5 GB/s, die CPU hat ihre
        ~50 GB/s nur einmal und teilt sie mit Scheduler und fünf Workern. Vor
        allem aber verschwindet der große Posten, wenn man ihn gar nicht erst
        auslagert: Der Indexer-Cache ist bei 1M Kontext nur 453 MiB je Stufe
        und bleibt im VRAM (so auch der vLLM-RFC). Dann bleiben je Schritt
        24 MiB Auswahl = 1,2 ms Transport — gegen eine Synchronisation über
        43 Schichten und eine CPU, die Attention ein bis zwei Größenordnungen
        langsamer rechnet. **HGCA bleibt richtig für DICHTE Modelle**, wo der
        ganze KV je Token gelesen werden muss und 50 GB/s gegen 17,5 GB/s
        gewinnen. Dafür ist das Papier geschrieben.
    **Generisch heißt:** Die Speicherverwaltung ist modellunabhängig; was
    nicht generisch ist, ist die Frage, WELCHE Blöcke gebraucht werden. Bei
    DSv4 und GLM-5.2 beantwortet sie das Modell selbst, bei dichten Modellen
    bräuchte es einen Schätzer (ShadowKV, InfiniGen, FreeKV — Forschung,
    nicht Portierung). Schnittstelle also: „Modell liefert Indizes, Backend
    besorgt die Blöcke."
    **Vorarbeit bei uns:** `common/ops/sparse_decode_bmm.py` macht den
    indizierten Entpack-Gather der ausgewählten Blöcke bereits — dort
    müssten fehlende Blöcke vorher aus dem Host geholt bzw. dorthin
    ausgelagert berechnet werden.
21. **Fork präsentationsfähig machen, dann Testbau als Abnahme** (Auftrag
    Peuqui 21.09. abends, „erstmal warten" — Reihenfolge fest, Start auf
    Ansage). Heute kann ein Fremder aus dem Fork KEIN laufendes System bauen:
    der Code ist öffentlich (`Peuqui/1Cat-vLLM`, Branch
    `qwen4exp-ple-tier-cascade`; `Peuqui/flash-attention`, Branch
    `sm75-enablement-pr`; Modell unverändert von HF), aber der Bauweg nicht.
    (a) **tilelang-Overlay in den Fork** — `fork_patches_150/tilelang_target.py`
        ist in der Produktion aktiv (identisch mit `tilelang/utils/target.py`),
        liegt aber nur hier; Ort wie `tools/torch_patches/`.
    (b) **sm75-FA-Bauschritt** — `_vllm_fa2_C_sm75.abi3.so` ist gitignored und
        eine Kopie des Produktions-Drop-ins; Bau aus dem zweiten Repo und
        Ablage unter genau diesem Namen dokumentieren.
    (c) **BUILD-Anleitung** im Fork: Rezept vom 10.09. (nur
        `TORCH_CUDA_ARCH_LIST=7.0`, CCCL per `CPATH`, editable-Nachhilfen,
        torch-Patch per `apply.sh`), dazu Beispiel-Startzeilen für DSv4 und
        Flash-Next (Kartenreihenfolge, Umgebung); README anpassen.
    (d) **1Cats aktuellen `main` einmergen** (21.09.: 14 neue Commits, #666
        TP-Verallgemeinerung). Unsere 26 offenen PRs dort ohne Reaktion,
        letzte Merges #572/#573 am 12.09.
    (e) **Stand benennen** (sprechender Branch oder Release statt
        `qwen4exp-ple-tier-cascade`) und im README verweisen.
    (f) **DANACH Testbau** in frischer venv neben der Produktion, frischer
        Klon von GitHub, strikt nach (c) — Produktion bleibt unangetastet;
        abgenommen, wenn ein Modell aus dieser venv antwortet.
    (g) **Paket A an 1Cat (Peuqui 22.09.): Skinny-MoE-Backend komplett** —
        `Nvfp4SkinnySm70Experts`/`Mxfp4SkinnySm70Experts`, Oracle-Backends
        NVFP4+MXFP4 `SM70_SKINNY`, Kernel-Quelle `skinny_kernels.cu` im Build
        statt JIT aus v100-skinny. 1Cat hat nur eigene QPN-Ableitungen
        (csrc/sm70_turbomind/ops, TurboMind-Pfad, MXFP4 nur TP4, nur SM70).
        `sm70_skinny` deckt SM75 schon ab (Gerätecheck 7.0/7.5, Test auf RTX
        grün, PP0/PP4 der Produktion sind RTX); Namenswahl für den PR prüfen
        (`skinny` statt `sm70_skinny`?).
        Messung 22.09. (scripts/mxfp4_moe_qpn_roofline.py, echte Schicht 5, 256
        Experten, top-6; ms RTX/V100): 6 Tok 0,80/0,66 (582/706 GB/s = 87 %/78 %
        der Bandbreite), 64 Tok 4,63/3,86, 512 Tok 14,7/11,1 (10,5/14,0 TFLOP/s),
        4096 Tok 110,9/76,9. scripts/mma_shape_throughput.py: m8n8k4 auf RTX
        43,8 TFLOP/s, m16n8k8 85,8, V100 m8n8k4 97,3 — die Volta-Form läuft auf
        Turing mit halber Rate. Decode ist auf der RTX schon am Speicher-
        Anschlag (kein Gewinn); Prefill fällt auf der RTX zurück (1,33–1,44×),
        beide Karten nutzen aber nur 15–25 % der MMA-Obergrenze ⇒ Hauptengpass
        ist nicht die MMA. Nächster Schritt: ncu bei 512 Tok auf beiden Karten,
        dann entscheiden (Turing-Port m16n8k8 vs. allgemeine Kernel-Optimierung).
22. **Zwei Tensorizer-TP-Tests hängen** (21.09.):
    `test_tensorizer_with_tp_path_without_template` und
    `test_deserialized_encrypted_vllm_model_with_tp_has_same_outputs` bleiben
    direkt nach der NCCL-Initialisierung stehen, bis das Zeitlimit greift;
    Worker bleiben verwaist zurück. **Nicht das Kartenpaar**: auch mit dem
    Produktionspaar RTX+RTX (`CUDA_DEVICE_ORDER=PCI_BUS_ID`,
    `CUDA_VISIBLE_DEVICES=0,2`, `NCCL_BUFFSIZE`) derselbe Stand, obwohl
    Flash-Next mit TP2 PP2 produktiv läuft. Unterschied noch ungeklärt
    (Tensorizer von S3 statt lokaler safetensors? weitere Umgebung aus dem
    llama-swap-Eintrag?). Nachstellung ohne pytest: `LLM("EleutherAI/pythia-1.4b",
    load_format="tensorizer", tensor_parallel_size=2,
    disable_custom_all_reduce=True, model_loader_extra_config=TensorizerConfig(
    tensorizer_uri="s3://tensorized/EleutherAI/pythia-1.4b/fp16/model.tensors",
    num_readers=1, s3_endpoint="object.ord1.coreweave.com"))` — erwartet
    wäre sofort der `ValueError` aus `verify_with_parallel_config`. Die übrigen 13 Tensorizer-Tests sind grün (Fork
    `30251e6e`, dort auch der Positions-Fix für `_dummy_run`). Tests, die
    `vllm` als Prozess starten, brauchen `venv/bin` im `PATH`.
23. **DSv4 im DeepSeek-Original (MXFP4) über den Skinny-Kernel — GEBAUT UND
    ABGENOMMEN 22.09. nachts, UNCOMMITTED, Umstellung wartet auf Peuqui.**
    Modell: `deepseek-ai/DeepSeek-V4-Flash-DSpark` (Rev. 62af8fffb2) unter
    `~/models/DeepSeek-V4-Flash-284B-A13B-MXFP4-FP8-DSpark` (156 GiB statt
    165). Byte-Vergleich gegen NVIDIAs Fassung (Skript scratchpad
    compare_mxfp4_nvfp4.py): gerouteten Experten Codes+Skalen identisch;
    FP8-Linears anders aufgeteilt (Skala/Gewicht), dequantisiert aber 0 %
    Abweichung; DSpark-Experten unterscheiden sich nur im Vorzeichen von
    Nullen (FP4 +0/-0), Werte identisch. ⇒ numerisch dasselbe Modell.
    Code (Fork, Arbeitsbaum): `Mxfp4SkinnySm70Experts` + gemeinsames
    `_scale_rasters` in nvfp4_skinny_moe.py; `rebase_e8m0_for_fp16` schiebt
    E8M0-Skalen je Experte IN PLACE ins fp16-Dekodierfenster 113..142 und gibt
    2^-d als Globalfaktor zurück (Prüfungen: NaN, Spanne, fp16-Produkt
    Skala·2^14 in 2^-24..2^15, Globalfaktor·2^14 ≤ 2^15); neues MXFP4-Backend
    `SM70_SKINNY` im Oracle (generisch für MXFP4-MoE ohne Bias, SM70/SM75);
    DSv4-Weiche nutzt es mit `--moe-backend sm70_skinny` statt 1Cats
    TP4-gebundenem TurboMind. Tests: tests/kernels/moe/test_skinny_mxfp4_moe.py
    9/9 (Kernel gegen torch-Referenz auf V100 UND RTX 8000).
    ABNAHME (PP5, gleiche Zeile wie Produktion + `--moe-backend sm70_skinny`,
    llama-swap-Eintrag `DeepSeek-V4-Flash-284B-A13B-MXFP4-FP8-DSpark-vllm`):
    Greedy 3 Prompte × 200 Token BITGLEICH zu NVFP4 (Hashes 50cf4d2e…,
    fa7a315a…, 196bad1e…); Tempo gleich (Prosa 32,0/34,9, Code 53,0/52,6
    tok/s, Schritt 90/93 ms, kalter 18k-Prefill 14,5 s); Nadeln 30k 4/4,
    124k 4/4; Gewichte lesen 224 s statt 264–286 s; V100 belegt 31.616 statt
    31.776 MiB bei gleichem Pool (399.133 Token).
    Nebenbei: Produktion (NVFP4) mit dem umgebauten Skinny-Code nachgebootet,
    Greedy bitgleich zum alten Code. Ungetestet: test_ocp_mx_moe.py /
    test_gfx950_moe.py (brauchen amd-quark bzw. ROCm).
    Befund für Punkt 21: `skinny_kernels.cu` liegt nicht im Fork; der
    Standardpfad in marlin.py zeigt ins Leere, Produktion setzt
    `VLLM_SKINNY_NVFP4_SRC`.
    PRODUKTION UMGESTELLT 22.09. früh (Peuqui „1-3“): Fork e1dca640; llama-swap
    führt nur noch `DeepSeek-V4-Flash-284B-A13B-MXFP4-FP8-DSpark-vllm` und
    `…-Coding-K7-vllm` (je + `--moe-backend sm70_skinny`); AIfred `vllm.aifred`
    zeigt darauf; NVIDIA-Checkpoint gelöscht (165 GB), llama-swap-restart
    räumte die zwei NVFP4-Einträge samt VRAM-Cache auf. Sicherungen:
    ~/.config/llama-swap/backups/config.yaml.vor-mxfp4-umstellung-2026-09-22,
    aifred-settings.json.vor-mxfp4-2026-09-22.
    KEIN PR: `Nvfp4SkinnySm70Experts` existiert bei 1Cat nicht (Fork-Zusatz aus
    v100-skinny, Kernel nur in dnv2003 PR #8) — der MXFP4-Pfad hat dort keine
    Grundlage; gehört in ein späteres Paket „Skinny-MoE-Backend an 1Cat“ nach
    Punkt 21 (Kernel-Quelle in den Fork).
24. **1Cat-Merge 22.09. (Worktree `1Cat-vLLM-merge`, Branch
    `merge-1cat-main-2026-09-22`, 28ff9252, 30 Commits bis 8d5d8233) —
    ABGENOMMEN UND IN PRODUKTION 22.09. früh** (Fork-Branch per Fast-Forward
    auf c94f6c77, Bauartefakte aus dem Worktree übernommen, Sicherung
    ~/.cache/prod-build-backup/1cat-work-artefakte-vor-merge-2026-09-22.tar).
    Abnahme: DSv4-MXFP4 Greedy bitgleich (Worktree und Produktion), Tempo
    gleich, Nadeln 30k/124k 4/4; Qwen3.8-27B Greedy bitgleich, Schritte gleich.
    Fork NOCH NICHT GEPUSHT. Konflikte setup.py (1Cats Fassung = unser #601) und
    cudagraph_utils.py (beide Funktionen). Neubau per `build_ext --inplace`
    im Worktree (Rust-Frontend `vllm-rs` optional, fehlt wie in Prod),
    sm75-FA-Drop-in kopiert; Boot-Tests über llama-swap-Einträge
    `…-merge-test-vllm` mit `PYTHONPATH` auf den Worktree.
    BEFUND: 1Cats FA2-Tests liefen im Fork STILL ÜBERSPRUNGEN — sie
    importieren nur flash_attn_interface, unser Fork lädt die FA2-Bibliothek
    aber erst beim ersten Aufruf je Gerät (f03a7102); drei Testdateien laden
    jetzt explizit (`load_fa2_library`), uncommitted im Merge-Worktree.
    OFFEN: test_sm70_flash_v100_prefix_decode_rows.py (3) und
    test_sm70_flash_v100_multihead.py (18) scheitern VOR und NACH dem Merge
    gleich (Kernel-Verträge: E4M3-XQA-Batchgrenzen, partition_size_hint 64
    nicht zulässig, grouped FP32 braucht Q [2..8,6,256]) — vermutlich erwarten
    die Tests Schalter aus 1Cats Umgebung (z. B.
    VLLM_FLASH_V100_E4M3_BATCH_XQA=1); nicht durch den Merge verursacht,
    Ursache noch klären.
25. **moe_qpn profiliert (22.09.), Umbauplan — Entscheidung Peuqui ausstehend.**
    ncu 2022.4.1, echte DSv4-Schicht 5 (MXFP4, 256 Experten, top-6), 512
    Token, Reports unter ~/.cache/ncu-moe/ (ncu --import). Beide Karten
    LATENZGEBUNDEN, nicht MMA-gebunden: Speicherdurchsatz 57–66 %, SM 33–48 %,
    in 50–66 % der Takte kein Warp bereit; Tensorkern-Pipe V100 17,7 %, RTX
    24,4 %; math_pipe_throttle nur 6–7 %. Stalls w13: V100 long_scoreboard 47 %
    (warten auf Loads), RTX lg_throttle 34 % + long_scoreboard 28 % (LSU-Queue
    voll). Occupancy V100 50 % (64 Reg × 512 Threads → 2 Blöcke/SM), RTX 96 %.
    ⇒ Der Turing-Port auf m16n8k8 (Rohrate 2×, scripts/mma_shape_throughput.py)
    trifft NICHT den Hauptengpass und kommt nach hinten.
    URSACHEN im Code (kernels/skinny_kernels.cu, skinny_nvfp4_moe_qpn):
    (a) MMAX = 8 (M der m8n8k4): ein Experte mit mehr Zeilen läuft in
        mehreren Durchläufen, die JEDES MAL seine Gewichte neu laden und neu
        entpacken — bei 512 Token ~12 Zeilen/Experte = 2 Durchläufe, bei 4096
        Token ~96 = 12 Durchläufe (daher 31/44 GB/s effektiv bei 4096).
    (b) je 16er-Gruppe vier kleine Loads: Codes 8 B (uint2), Aktivierungen
        2 × 16 B direkt aus Global in jedem Warp neu, Skala 1 B.
    (c) V100-Occupancy durch Register begrenzt.
    UMBAUPLAN (jeder Schritt einzeln: Bitgleichheit gegen die heutige Fassung
    auf festen Eingaben, Zeit auf RTX UND V100 bei 6/64/512/4096 Token, nur
    behalten, was auf beiden Karten schneller ist; Harness =
    scripts/mxfp4_moe_qpn_roofline.py + Bitvergleich):
    1. Mehrere 8-Zeilen-Blöcke je Gewichtsladung: Gruppe einmal laden und
       entpacken, MMAs für P Zeilenblöcke in Registern (P = 2..4, getunt),
       danach ggf. weiterer Durchlauf. Reihenfolge der Akkumulation je Zeile
       bleibt → bitgleich erwartet. Größter Hebel im Prefill; Decode (≤ 8
       Zeilen) unverändert.
    2. Breitere Loads: Codes zweier Gruppen als 16 B, Skalen mehrerer Gruppen
       in einem 4-B-Load.
    3. Aktivierungen je Block einmal in Shared Memory statt je Warp aus
       Global.
    4. Loads der nächsten Gruppe vorziehen (Register-Doppelpuffer).
    5. V100-Occupancy: Blockgröße/Register, danach splitk/nacc je Karte neu
       tunen (_MOE_QPN_CFG).
    Erst danach neu bewerten, ob der m16n8k8-Port für Turing noch lohnt.
    Gewinn nicht vorab bezifferbar; Spielraum: 57–66 % Bandbreite, ~20 %
    Tensorkern, 2–12-faches Neuladen der Gewichte im Prefill.
    STAND 22.09. vormittags (Worktree `v100-skinny-moe-rework`, Branch
    `moe-qpn-rowblocks`, UNCOMMITTED; Harness scripts/moe_qpn_bitcheck.py,
    Referenz ~/.cache/moe-rework/baseline_gpu{0,1}.pt, eigener
    TORCH_EXTENSIONS_DIR): Schritt 1 (RB Zeilenblöcke je Gewichtsladung, RB=2
    ab > 8 Zeilen/Experte) + Schritt 3 (Aktivierungen je Warp in Shared, nur
    RB ≥ 2; Decode bleibt direkter Weg) — auf BEIDEN Karten bitgleich, Decode
    unverändert, 512 Tok V100 11,11 → 9,37 ms (−16 %), RTX 14,85 → 12,37
    (−17 %), 4096 Tok V100 −22 %, RTX −27 %. Einschränkung: SPLITK 32 entfällt
    (48-KiB-Shared-Grenze), RB 4 entfällt (82 Register → 1 Block/SM).
    BETRIEB Schritt 1+3 (llama-swap-Test-Eintrag …-moe-rb-test-vllm, PP5):
    kalter 18k-Prefill 14,4/14,6/14,6 → 12,9/13,1/13,1 s (−1,5 s, −10 %),
    Greedy bitgleich, Decode-Schritte unverändert.
    UNION (Stage und Reduktionspuffer überlagert, +1 Block-Barriere je Durchlauf):
    ncu RTX nach Schritt 1+3 zeigte Occupancy 96 → 49 % (36 KB Shared/Block,
    Turing 64 KB/SM → 1 Block); mit Union 20 KB → 2 Blöcke. Kernel 512 Tok RTX
    12,37 → 10,71 ms (gesamt −28 % ggü. Basis), 4096 −36 %; V100 +3 % durch die
    Barriere (V100 ist registerbegrenzt), im Prefill irrelevant, weil PP0 (RTX)
    die langsamste Stufe bleibt. BETRIEB: kalter 18k-Prefill 12,1/12,3/12,3 s
    (−2,3 s, −16 % ggü. Produktion), Greedy bitgleich, Decode unverändert.
    FLASH-NEXT mit neuem Kernel: Greedy bitgleich (323e7f30…), kalter Prefill
    33,4/28,0 s wie Produktion, Decode 53/54 ms — kein Gewinn, kein Verlust
    (Prefill-Häppchen > 512 Token laufen über die Einzel-Experten-Schleife).
    27B ist dicht, nutzt den MoE-Kernel nicht. ÜBERNOMMEN 22.09. mittags.
    Nebenbefund: direkter Wechsel zwischen zwei Flash-Next-Einträgen kann an
    der PLE-Pinning-Prüfung scheitern („may pin at most 0.76 GiB: 9.19 GiB
    available“), weil der vorige Prozess den Hauptspeicher noch freigibt;
    zweiter Start sauber (26 GiB verfügbar).
    DECODE (ncu 6 Token, 22.09. mittags): RTX DRAM 91–92 % = am Anschlag;
    V100 DRAM 75 %, Occupancy 49 % (60 Reg × 512 Thr → 2 Blöcke/SM),
    long_scoreboard 34–42 %. Versuche, beide bitgleich, beide VERWORFEN:
    manuelles Vorladen der nächsten Gruppe (V100 0,663 → 0,807 ms, RTX +8 %) —
    stört das Vorziehen, das `#pragma unroll 4` schon leistet; unroll 2/8
    (V100 0,734/0,693 ms) — 4 bleibt bestes. Mehr Decode nur mit < ~42
    Registern (3 Blöcke/SM), tiefer Umbau, Obergrenze ~15 % MoE-Zeit auf V100.
    Betriebsbefund Schritt 1 allein: kalter 18k-Prefill nur −0,2 s, weil im
    pipelinegen Prefill die LANGSAMSTE Stufe zählt = PP0 auf RTX mit 11
    Schichten; V100-Gewinne verpuffen dort. ⇒ Für den Prefill zählt die RTX.
    NATIVES TURING-POTENTIAL (nur Prefill; Decode ist auf der RTX mit 87 %
    Bandbreite am Anschlag): `mma.m16n8k8` (2× Rohrate, M = 16 passt zu RB = 2)
    und `ldmatrix` (sm_75+, Fragmente direkt aus dem Shared-Stage). Erst
    angehen, wenn ein NEUES ncu-Profil des umgebauten Kernels auf der RTX
    zeigt, dass der Tensorkern zum Engpass wird (math_pipe_throttle /
    Tensor-Pipe deutlich über den 6 % / 24 % von vorher); sonst zuerst
    Schritt 2 und 4 (beide Karten). Ein Turing-Zweig wäre eigener Codepfad mit
    eigener Umsortierung und NICHT mehr zwingend bitgleich zur V100 → nur mit
    Qualitätstests (Nadeln, Greedy-Vergleich über Qualität statt Hash).
    Denkbar später auch: Schichtaufteilung 11/8/8/8/8 zugunsten der RTX-Stufe
    PP0 verschieben (Prefill-Engpass), Zielkonflikt Kontext/Pool beachten.

26. **DSv4-Schichtaufteilung 10,8,8,8,9 (22.09. nachmittags) — ÜBERNOMMEN.**
    MESSMETHODE: `nvidia-smi dmon -s u` (SM %) taugt unter PP NICHT — alle fünf
    Karten zeigen im Prefill 95–98 %, weil der NCCL-Empfangskernel beim Warten
    auf die Vorstufe spinnt und als Last zählt. Aussagekräftig ist die
    Leistungsaufnahme (`dmon -s pc`): beide RTX im kalten 18k-Prefill
    durchgehend am 250-W-Limit (= auch Max Power Limit, nicht anhebbar) bei
    vollem Takt 1605–1620 MHz; V100 bei 1380 MHz (Max), aber mit Einbrüchen auf
    47–76 W, am stärksten PP1 direkt hinter PP0 ⇒ PP0 (RTX, 11 Schichten) ist
    die Engpassstufe. Grund: MoE je Schicht RTX 10,7 ms, V100 9,6 ms (512 Tok),
    PP0 11×10,7 ≈ 118 ms gegen 8×9,6 ≈ 77 ms je V100-Stufe.
    SPIELRAUM: eine Schicht = 3,32 GiB (Checkpoint), V100 nur ~0,75 GiB frei ⇒
    keine Schicht auf V100 möglich; einzig RTX↔RTX. PP4 nach +1 Schicht noch
    1,6 GB frei ⇒ 9,8,8,8,10 passt NICHT.
    ERGEBNIS 10,8,8,8,9 gegen 11,8,8,8,8: kalter 18k-Prefill 12,1–12,3 → 11,3–
    11,5 s (−7 %), Decode 90–91 ms unverändert, Pool 399.133 Tok unverändert,
    Nadeln 30k/124k 4/4. Greedy-Hash 2 weicht ab (8dad9dc9… statt fa7a315a…),
    weil Schicht 10 jetzt auf V100 und Schicht 34 auf RTX rechnet (andere
    Attention-Kernel) — erwartet, Qualität per Nadeln belegt. Neue Referenz-
    Hashes Produktion: 50cf4d2e…, 8dad9dc9fd500481, 196bad1e…. Beide Einträge
    (Produktion + Coding-K7) umgestellt. Coding-K7 A/B (256er-Häppchen, K=7):
    kalter 18k-Prefill 16,0–16,2 → 15,2 s (−6 %), Schritt 86–90 ms gleich,
    Nadel 30k 4/4, PP4 noch 3,1 GB frei, Pool 71.493 Tok. Weiterer Prefill-Gewinn nur noch über
    den RTX-Kernel (Turing-Zweig, Punkt 25).

27. **moe_qpn Schritt 4: Codes/Skalen vorladen (22.09. nachmittags) — ÜBERNOMMEN,
    Schritt 2 VERWORFEN.** Ausgangsprofil RTX nach Schritt 1+3 (512 Tok, ncu
    `~/.cache/ncu-moe/moe_qpn_512_gpu0_union`): lg_throttle weg, Tensor-Pipe
    27 → 40 %, Stalls long_scoreboard 31–34 %, math_pipe_throttle 13–17 %.
    UMSETZUNG (Zweig moe-qpn-loads, 3422dd4, gemergt 0912c85): im Prefill-Pfad
    (RB ≥ 2) Codes und Skalenbytes des nächsten Zweiergruppen-Chunks laden,
    während der aktuelle rechnet (`group_scale_byte`/`decode_scale` getrennt).
    Bitgleich V100 + RTX, 1–4096 Tok. Echte Schicht 512 Tok: V100 9,65 → 8,22 ms
    (−15 %), 4096 −10 %; RTX 10,77 → 10,43 ms (−3 %), 4096 −1,7 %; Decode
    (RB = 1) unverändert. Register MXFP4/RB2 bei 64, keine Auslagerung.
    Betrieb PP5: kalter 18k-Prefill 11,3/11,5/11,5 → 11,1/11,3/11,3 s, Greedy
    bitgleich (50cf4d2e…, 8dad9dc9…, 196bad1e…), Decode unverändert.
    VERWORFEN: (a) zusätzlich Aktivierungen vorladen → 73 Register, 1 Block/SM
    auf RTX, 10,52 ms (schlechter als schlank); (b) dazu `__launch_bounds__(…, 2)`
    → 24 B Stack, 10,63 ms, 4096 langsamer als Produktion.
    RESTPROFIL (ncu `…_prefetch`, SASS-Quellansicht `--page source --print-source
    sass`): 80 % der long_scoreboard-Stalls an den beiden STS.128 der
    Aktivierungs-Stage (warten auf deren globalen Load), Codes-Loads nicht mehr
    sichtbar. ⇒ Schritt 2 (breitere Code-Loads, neuer Prepack) trifft nichts
    mehr und entfällt. Aktivierungs-Latenz ist auf der RTX nur über Register
    (s. a) oder größere Stage (XCH 4 = 37 KB Shared → 1 Block bei 64 KB/SM)
    angreifbar, beides kostet Occupancy. Tensor-Pipe-Stall jetzt 8–10 % ⇒
    Turing-Zweig m16n8k8 lohnt nur noch wenig.

28. **Flash-Next-Prefill seziert (22.09. abends): die V100-Stufe ist 2,4× langsamer,
    Ursache sind die DICHTEN NVFP4-Schichten über TurboMind.** Torch-Profiler
    (`--profiler-config`, Traces `~/.cache/fn-profile`, Auswertung per Stream-Parser
    `scratchpad/trace_steps.py` / `trace_kernels.py`, weil die Traces zu groß zum
    Einlesen sind).
    ABLAUF: Häppchen 1616 Tok (12 × 1616 + 411 ≈ 19,8k). PP0 (RTX-Paar) rechnet
    0,86–0,96 s je Häppchen, neue Häppchen starten aber nur alle 2,17 s ⇒ die
    Pipeline läuft, PP1 (V100-Paar) ist der Engpass mit ~2,2 s je Häppchen bei
    gleicher Schichtzahl (24/24). Leistungsaufnahme dazu: RTX 72–180 W, V100
    55–117 W, also keine Karte am Limit (DSv4 dagegen: RTX durchgehend 250 W).
    KERNELZEITEN im Prefill-Fenster: PP0 11,8 s von 25 s (Attention 2,9 s, TP-AllReduce
    2,5 s, MoE-Marlin 2,3 s, GDN 1,1 s, dichte GEMMs 0,7 s) — PP1 27,1 s von 28 s,
    davon `turbomind::gemm::gemm_kernel` 20,6 s = 73 %.
    ZUORDNUNG: nicht das MoE. Der Skinny-MoE-Test (--moe-backend sm70_skinny,
    GROUPED_MAX_TOKENS 2048, splitk 10 für K=320) lief bitgleich im Ergebnis
    (Hashes 323e7f30…/727bccba…/018b693f…), Nadeln 4/4, Prefill unverändert
    28,1 s, kostete aber Pool (592k → 383k Tok) und Boot (7 → 13 min) ⇒ VERWORFEN.
    Bleibt der dichte NVFP4-Pfad: RTX über Marlin/Turing-Tensorkerne, V100 über
    TurboMind.
    SACKGASSE MIT DEN VORHANDENEN SCHALTERN: `VLLM_SM70_QUANT_BACKEND=marlin`
    schaltet über `envs.use_sm70_turbomind()` TurboMind GLOBAL ab, und
    `modelopt.py` verlangt für ModelOpt-NVFP4-MoE auf SM70 zwingend TurboMind
    (`NotImplementedError: ModelOpt NVFP4 MoE on SM70 requires the TurboMind
    backend`) — dicht=Marlin + MoE=TurboMind ist derzeit NICHT kombinierbar.
    AUFGELÖST in Punkt 29: nicht die dichten Schichten, sondern das MoE.
    NEBENBEFUND (Kosten): der Profiler-Lauf über einen ganzen Prefill + 500 Tok
    Decode in 4 Workern sprengte den 30-GiB-Host-RAM (Swap-Sturm, ein Worker
    wurde nie fertig, Reboot nötig). Nur eng begrenzt profilieren.
    splitk 10 (K/16 = 20, für TP2-w2 von Flash-Next) liegt uncommittet im Worktree
    `v100-skinny-moe-rework`, Branch `moe-qpn-splitk10`: bitgleich zu nichts, aber
    gegen den Einzel-Experten-Pfad auf V100 geprüft (max. rel. Fehler 6e-4,
    1–2048 Tok), DSv4 bleibt bitgleich. NICHT gemergt, weil ungenutzt.

29. **Flash-Next-MoE auf der V100: TurboMind-Gate war der Engpass — GELÖST,
    Prefill −28 % (22.09. abends).**
    MESSUNGEN, die den Verdacht aus 28 widerlegt haben (freie V100, GPU 4):
    dichter NVFP4-GEMM (`nvfp4_gemm_sm70_out`, Flash-Next-TP2-Formen) bei
    M=1616 nur 1,4–1,9× über fp16-cuBLAS (qkv 1,067 vs 0,554 ms) und im Decode
    schneller als cuBLAS ⇒ dicht kostet über den ganzen Prefill nur ~0,6 s.
    Damit blieb das MoE: 512 Experten × 24 Schichten × 12 Häppchen ≈ 147.000
    Einzelaufrufe mit im Mittel 31 Zeilen ⇒ 20,6 s, ~1 TFLOP/s. Unser
    gruppierter Kernel an derselben Form: 9,6 ms je Schicht (8,3 TFLOP/s),
    hochgerechnet 2,8 s.
    URSACHE: `modelopt.py` bindet ModelOpt-NVFP4-MoE auf exakt SM70
    bedingungslos an `ModelOptNvFp4SM70MoEMethod` (TurboMind), die laut eigenem
    Kommentar Routing und Experten-GEMMs selbst besitzt und `--moe-backend`
    NICHT auswertet. Deshalb blieb der frühere Skinny-Test wirkungslos: er
    stellte nur die RTX-Stufe um (Turing fällt nicht unter das Gate), die
    ohnehin nicht der Engpass ist.
    1CATS EIGENE SCHNELLPFADE HELFEN NICHT: indexed prefill, fused SwiGLU,
    Batch-/M1-/MTP5-Decode sind auf TP4 gegated UND in C++ auf die TP4-Formen
    festgenagelt (`num_experts == 512 && k == 2560 && n == 320`, n = 2×160).
    Gate-Lockern allein würde den Abbruch nur verschieben. Ihr Design-Dokument
    (docs/design/sm70_qwen38_flash_next_nvfp4.md) nennt TP4/PP1 als Vertrag,
    PLE dauerhaft im Host (11,92 GiB/Rang), 21,3 GiB Gewichte/Rang.
    FIX (Fork, `modelopt.py`): das SM70-Gate tritt zurück, wenn der Lauf per
    `--moe-backend` ausdrücklich ein Backend wählt (`_sm70_moe_backend_
    requested_explicitly`). Ohne das Flag ändert sich nichts.
    MESSREIHE (gleiche Prompts, Nadeln 30k/124k überall 4/4):
      TurboMind (bisher): Prefill 26,6–27,2 s, Schritt 53–56 ms, Code 70–73,
        Pool 592.612
      Skinny-MoE (uns):   Prefill 19,3–19,4 s, Schritt 52–55 ms, Code 77–78,
        Pool 550.781, ein Greedy-Hash weicht ab (anderer Kernel)
      Marlin-MoE (1Cat Volta, `--moe-backend marlin`): Prefill 17,7–17,8 s,
        Schritt 56–59 ms, Code 58–70, Pool 446.202, alle drei Hashes gleich
    ⇒ ÜBERNOMMEN: Skinny (Decode und Pool zählen für AIfred mehr als 1,6 s
    Prefill). Marlin bleibt als Alternative dokumentiert.
    Nötig dafür: splitk 10 im Kernel (K/16 = 20 der w2-Matrix bei TP2),
    v100-skinny 89547d2, gemergt 1dd8b43.
    OFFEN: TP4-Versuch (2 RTX + 2 V100, PLE-Kaskade auf die fünfte Karte) —
    dort greifen 1Cats getunte Pfade; Referenz 1Cat: 80,7 tok/s reiner Decode
    auf 4× V100, wir liegen bei 43–45.

30. **TP4 auf gemischter Hardware GEMESSEN und VERWORFEN (22./23.09. nachts).**
    Aufbau: Flash-Next TP4/PP1 über 2 RTX + 2 V100 (`CUDA_VISIBLE_DEVICES=0,2,1,3,4`),
    PLE-Kaskade mit der fünften Karte als Store, ohne `--moe-backend` (damit
    1Cats getunte TurboMind-Pfade greifen, die TP4 verlangen).
    ERGEBNIS: kalter 18k-Prefill 36,1 s (erster Lauf 58 s) gegen 19,3–19,4 s bei
    TP2 PP2; Decode 30,1 tok/s ohne MTP gegen 43–45 mit MTP; Pool 369.519 bei
    nur 131k Fenster; Nadeln 4/4. ⇒ TP4 ist bei uns fast doppelt so langsam.
    GRUND: je Schicht ein AllReduce über vier Karten, bei uns über PCIe ohne
    P2P durch den Host; keine Stufen-Überlappung mehr; PLE-Zugriffe zusätzlich
    über PCIe. 1Cats Zahlen gelten für vier gleiche V100 auf eigenen SXM2-Boards.
    FÜNF HÜRDEN AUF DEM WEG (alle dokumentiert, keine davon technisch unlösbar):
    (a) llama-swap bricht nach 15 min ab; `healthCheckTimeout` wirkt NUR global,
        der Schlüssel im Modell-Eintrag wird ignoriert.
    (b) PyTorchs Herzschlag-Wächter beendet nach 480 s ohne Fortschritt, während
        ein Rang kompiliert: `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600` (nicht zu
        verwechseln mit `--distributed-timeout-seconds`, das die Kollektive
        selbst betrifft).
    (c) MTP-Drafter: seine FP8-Experten haben nur einen exakt-SM70-Pfad
        (`qwen4_exp/nvidia/mtp.py`, `is_exact_sm70_cuda_platform()`). Bei TP4
        liegt der Drafter auch auf den RTX → generischer Triton-`fused_moe` →
        `ValueError: type fp8e4nv not supported in this architecture`.
        ⇒ UNSER PP2-AUFBAU FUNKTIONIERT, WEIL DER DRAFTER AUF DER LETZTEN STUFE
        (V100) LIEGT. Test daher ohne MTP gefahren.
    (d) KV-Cache: V100-Ränge hatten 2,89 GiB frei, 262k Fenster braucht 3,28 GiB;
        die RTX-Ränge hatten je 12,0–12,7 GiB frei, die TP aber nicht nutzen kann
        (gleiche Blockzahl für alle Ränge).
    (e) PLE frisst den V100-Rest: Abhilfe `VLLM_QWEN4EXP_PLE_VRAM_RESERVE_GIB=6`
        (Vorgabe ist min(8 % der Karte, 4 GiB) — auf einer V100 nur 2,56 GiB).
    ⇒ Für gemischte Karten bleibt TP nur innerhalb gleicher Paare, ungleiche
    Verteilung über PP.

31. **PLE-Kaskade + Schichtverschiebung für Flash-Next: VERWORFEN (23.09. nachts).**
    Idee: Die PLE-Tabelle (23,84 GiB je TP-Rang) blockiert die RTX-Stufe; per
    Kaskade auf die fünfte Karte ausgelagert, wäre dort Platz für mehr Schichten
    (RTX rechnet je Schicht schneller als V100).
    GRENZEN DER KASKADE (gemessen): PLE gesamt bei TP2 = 47,7 GiB. Tiers: Store
    (fünfte Karte) 29,9 GiB, Host 2–3 GiB je Rang, Rest muss im VRAM bleiben.
    `VLLM_QWEN4EXP_PLE_VRAM_RESERVE_GIB=24` → Startabbruch „The PLE table does
    not fit“ (46,3 Mio. Zeilen übrig); 12 GiB + Host 2 GiB → knapp zu wenig
    (0,8–2,0 Mio. Zeilen); 12 GiB + Host 3 GiB → passt. Die fünfte Karte ist im
    Betrieb NICHT frei (TTS + VLM), also nicht weiter belegen.
    MESSUNG (Kaskade, Vorbehalt 12 GiB, Aufteilung 30/18, Nadeln 30k/124k 4/4):
    kalter 18k-Prefill 23,3–23,4 s gegen 19,3–19,4 s der Produktion, Decode
    54–57 ms gegen 52–55, Code 62–74 gegen 77–78 tok/s. KV-Pool 1.567.458 statt
    383.455 Tokens — NUTZLOS, weil `--max-model-len` 262.144 ist und der alte
    Pool schon darüber lag.
    URSACHE des Verlusts: Leistungskurve zeigt RTX 128–183 W durchgehend, also
    NICHT am 250-W-Limit, V100 springen 43 ↔ 120 W: die RTX-Stufe wartet auf
    PLE-Zeilen über PCIe. PLE im VRAM ist mehr wert als der größere Pool.
    BALANCE DER PRODUKTION (24/24, PLE im VRAM, Skinny-MoE): RTX 117–176 W,
    V100 86–130 W, beide durchgehend, keine Karte am Limit ⇒ die Pipeline ist
    ausgeglichen, Verschieben bringt nichts mehr. Weitere Gewinne nur noch über
    die Kernel (Attention, GDN, TP-AllReduce), nicht über die Verteilung.
    ⇒ Produktion bleibt: TP2 PP2, 24/24, PLE im VRAM, `--moe-backend sm70_skinny`.

32. **RÜCKSCHRITT AUS PUNKT 25 GEFUNDEN UND BEHOBEN (23.09. nachts).**
    `tests/kernels/moe/test_skinny_mxfp4_moe.py::test_moe_qpn_mxfp4_mode_
    matches_the_checkpoint_scales` scheiterte mit „K/16 must split into splitk
    slices of whole 2-group chunks“: der Zeilenblock-Umbau hatte den Vertrag
    still von `(K/16) % splitk` auf `(K/16) % (splitk*2)` verschärft. Die
    Testform K = 256 mit splitk 16 hat genau eine Gruppe je Warp.
    FIX (26c26a9, gemergt 9b7d083): Die zweite Gruppe eines Chunks wird überall
    gegen das Slice-Ende geprüft — in der Aktivierungs-Stage wie bei den
    vorgeladenen Codes und Skalen. Die Abfragen sind warp-uniform und
    verschwinden bei gerader Slice-Länge. Host-Prüfung wieder auf `% splitk`.
    ABNAHME: DSv4 bitgleich auf V100 UND RTX, Test grün (8 bestanden),
    Kernelzeit unverändert (RTX 512 Tok 10,42 ms, 4096 Tok 70,9 ms).
    LEHRE: Nach Kernel-Umbauten die Kernel-Tests des Forks mitlaufen lassen,
    nicht nur Bitgleichheit und Betrieb.
    OFFEN bleibt der Attention-Block: `test_sm70_flash_v100_multihead.py` +
    `..._prefix_decode_rows.py` melden jetzt 42 Fehler / 52 bestanden (STAND 24
    zählte 21) — noch nicht untersucht, ob die Zunahme vom 1Cat-Merge stammt.

33. **Attention-Testfehler aus STAND 24 ERKLÄRT: die FA2-V100-Bibliothek ist
    veraltet gebaut (23.09. nachts).**
    Fehlerbild: `RuntimeError: XQA decode tmp_out must be fp16`
    (`flash_attn_interface.py:1375`, aus der kompilierten Erweiterung).
    Die Python-Seite fordert seit dem Merge für die E4M3-Route fp32-Teilergebnisse
    (`partial_dtype=torch.float32 if e4m3_fp32 else torch.float16`, Zeile 1052);
    die aktuelle C++-Quelle erlaubt das auch
    (`flash_decode_paged.cu:4915`: „tmp_out must be fp16, or fp32 for E4M3
    scalar decode“), die INSTALLIERTE `.so` kennt nur fp16.
    BELEG: `flash_attn_v100_cuda.cpython-312-x86_64-linux-gnu.so` gebaut
    2026-09-14 14:59; `flash_attn_interface.py` zuletzt geändert 2026-09-21
    (1Cat-Merge, Commits 5810c3c8 / 8a10215d / 3fcb1d1b berühren die Bibliothek).
    Das erklärt auch die Zunahme von 21 auf 42 Fehler: der Merge hat weitere
    Aufrufe auf die neue Route gestellt.
    ⇒ KEIN Kernel-Vertragsproblem, sondern ein fehlender Neubau. Nicht
    unbeaufsichtigt nachholen: die Produktion (DSv4 und Flash-Next) benutzt
    genau diese `.so`; Neubau nur mit Sicherung und Abnahme, Bauparallelität
    auf dem Mini cappen, sm75-Drop-in beachten (Namensraumkollision).

34. **MESSFEHLER: `dsv4_bench.py --lang` misst 35.812 statt 18.000 Tokens
    (23.09. vormittags). Jeder Absolutwert „18k" aus dieser Sitzung ist falsch
    beschriftet; die A/B-Verhältnisse bleiben gültig.**
    Herkunft: nach dem Reboot am 22.09. abends war `/tmp` leer, das Skript wurde
    aus den Gesprächsprotokollen rekonstruiert. Die rekonstruierte `filler()`
    stand auf `sentences=1800`; über den Server nachgezählt ergibt das 35.812
    Prompt-Tokens (25.207 Wörter) mit DSv4s Tokenizer. Die Referenzwerte
    „11,1/11,3/11,3 s" aus Punkt 27 stammen vom 22.09. 14:52, also aus dem
    ORIGINAL-Skript — der Vergleich 17 s gegen 11,1 s war doppelter Text gegen
    halbe Zahl.
    NACHGEMESSEN bei echter Länge (905 Sätze, fünf frische Keime, Präfix-Cache
    kalt, Tokenzahl je Lauf mitgeschrieben): 17.785–18.064 Tok → ttft
    8,3 / 8,6 / 8,4 / 8,7 / 8,6 s. Decode-Schritt 91–92 ms, unverändert.
    GÜLTIG BLEIBT: alles, was in dieser Sitzung A gegen B mit demselben Skript
    gemessen wurde — TP4 (36,1 gegen 19,3–19,4 s, Punkt 30), PLE-Kaskade
    (23,3–23,4 s, Punkt 31), Flash-Next-Gate (27 → 19,4 s). Nur die Beschriftung
    „18k" und jeder Bezug auf Werte von vor dem Reboot sind hinfällig.
    BEHOBEN im Skript: Vorgabe auf 905 Sätze, und jede Ausgabezeile druckt jetzt
    `prompt_tokens` mit — die Beschriftung kann nicht mehr unbemerkt abdriften.

35. **FA2-V100-Bibliothek neu gebaut und abgenommen (23.09. vormittags) —
    Punkt 33 erledigt.**
    Bau: `setup.py build_ext --inplace`, `MAX_JOBS=3`,
    `CUDA_HOME=/home/mp/vllm/cuda`, CCCL per `CPATH`, 3:14 min, Objekte vom
    10.09. vorher entfernt (stammten von einer älteren Quellenliste).
    Sicherung: alt (14.09.) md5 `0e765d13…`, neu (23.09.) md5 `8f52518f…`, beide
    unter `~/.cache/fa2-so-backup/`. `cuobjdump`: weiterhin 6 Cubins, alle
    `sm_70`, kein `sm_75`.
    BELEG, dass es die richtige Bibliothek ist: der Vertragstext „tmp_out must
    be fp32 for E4M3 KV and fp16 otherwise" steht im neuen Binärcode und kommt
    im alten kein einziges Mal vor.
    VORHER NÖTIG: `_qsa_xqa_page4_workspace` legte den Puffer unbedingt als fp16
    an (1Cat-Issue #648) — ohne Fix wäre DSv4 nach dem Neubau an dieser Stelle
    gestorben. Übernommen wurde die Formulierung aus 1Cat PR #664 wortgleich
    (bool-Schlüssel, `torch.full` statt `torch.tensor([...], device=cuda)`),
    Commit `4abea4ab`. KEIN eigener PR: #664 enthält denselben Fix, AGENTS.md
    verbietet den zweiten. Hinweis auf #648 geschrieben.
    ABNAHME: Attention-Tests 42 Fehler → 0 (94 bestanden, 31 s). Flash-Next drei
    Greedy-Hashes bitgleich zur Produktionsreferenz. DSv4 drei Hashes bitgleich
    zu Punkt 27 (`50cf4d2e…`, `8dad9dc9…`, `196bad1e…`), Decode-Schritt
    91–92 ms gegen 90–91 ms.
    A/B alte gegen neue `.so`, gleiche Keime, gleiche Länge: 8,5 / 8,6 s gegen
    8,4 / 8,7 / 8,6 s. ⇒ **Der Neubau ändert die Prefill-Leistung nicht.** Die
    Kernel-Commits vom 21.09. bringen hier nichts; der Unterschied zu den 11,1 s
    steckt vollständig im Messfehler aus Punkt 34.

36. **Fork war hinter seinem eigenen PR #618 (23.09. vormittags).**
    `test_sm70_long_attention_graphs.py` fiel in einer Parametrisierung
    (`assert cg_mode == NONE`, geliefert `FULL`). Ursache: der Fork trug den
    Overlay `cc6a79a6`, aber nie die Testhälfte. Der Test setzte monkeypatch auf
    `current_platform.is_device_capability`, der Code fragt längst
    `get_device_capability(device_id=current_device_index())` — der Patch ging
    ins Leere, das echte Gerät antwortete (7, 0).
    Quelldatei war zwischen `cc6a79a6` und `dcd6be03` bitgleich, nur die drei
    Testdateien fehlten. Übernommen aus dem PR-Zweig, Commit `5c98dac5`.
    Attention-/FA2-/QSA-Stapel danach 234 bestanden statt 225.
    LEHRE: Ein Dateivergleich Fork gegen PR-Zweig findet so etwas NICHT —
    Abweichung ist der Normalfall, weil der Fork in denselben Dateien mehr
    trägt. Gefunden hat es nur der rote Test.

37. **PLE-Store-Transfer war 10× zu langsam: `MADV_RANDOM` auf dem Massenpfad
    (23.09. nachmittags) — BEHOBEN, Fork `6ca3e981`, PR-Zweig `93dac284`.**
    `_advise_random_file_access` setzt `MADV_RANDOM` auf jede dateigestützte
    Shard-Abbildung. Für den Laufzeit-Gather richtig (verstreute Zeilen), für
    `_load_store_table` falsch: 26 GiB wurden als ~6,9 Mio. einzelne
    4-KiB-Seitenfehler über USB geholt.
    FIX: `_sequential_shard_reads`-Kontextmanager setzt `MADV_SEQUENTIAL` um den
    Massentransfer und danach `MADV_RANDOM` zurück.
    GEMESSEN auf der PLE-Datei, gleiche 2 GiB, nur das Flag verschieden:
    `MADV_RANDOM` 56 MiB/s · `MADV_NORMAL` 790 · `MADV_SEQUENTIAL` 856.
    **`MADV_WILLNEED` hilft NICHT (56 MiB/s)** — es liest einmal voraus, lässt
    die Abbildung aber zufällig; das war meine erste Annahme und sie war falsch.
    BETRIEB: Store-Transfer 544,7 s → **50,8 s** (50 → 520 MiB/s), damit fällt
    der PP4-Start wieder unter llama-swaps 15-Minuten-Schranke.
    VORHER AUSGESCHLOSSEN (nicht geraten): USB4-Tunnel (3168 gegen 3173 MiB/s
    H2D), Plattenkonkurrenz (vier Leser 968 MiB/s zusammen gegen 760 für einen),
    Speicherdruck.

38. **PP4 SCHLÄGT DIE PRODUKTION (23.09. abends) — TP2×PP2 ist nicht mehr der
    beste Betriebspunkt für Flash-Next.**
    Alles mit `prefill_probe.py`, 1800 Sätze, identische Keime, Tokenzahl je
    Lauf mitgeschrieben, Präfix-Cache kalt, Modell warm.

    | Topologie | Prefill 29k | Decode | Karten | GPU 4 |
    |---|---|---|---|---|
    | TP2×PP2 (Produktion) | 18,6–19,1 s | 32,5–40,4 tok/s | 4 | frei |
    | PP4 + Store-Karte | 13,5–13,6 s | 40,5–41,0 | 5 | belegt |
    | PP4 + SSD-Stufe (16,8 GB) | 13,5–14,0 s | 35,5–43,7 | 4 | frei |

    Aufbau PP4: `--tensor-parallel-size 1 --pipeline-parallel-size 4`,
    `VLLM_PP_LAYER_PARTITION=12,12,12,12`, `CUDA_VISIBLE_DEVICES=0,2,1,3`,
    `VLLM_QWEN4EXP_PLE_HOST_GIB=12`, `VLLM_QWEN4EXP_PLE_DISK=1`.
    QUALITÄT: Nadeln 4/4 bei 24.488 Tok und 4/4 bei 101.605 Tok. Greedy gegen
    die Produktionsreferenz: **2 von 3 bitgleich** (`323e7f30…`, `727bccba…`),
    die dritte (Schritt-für-Schritt-Rechnung) weicht ab — erwartet, weil PP4
    Schichten zwischen Kartentypen verschiebt, vgl. Punkt 26.
    SWAP WÄHREND DER INFERENZ: **0,0 MiB raus** in drei Läufen, 3,7–8,3 MiB
    rein (~10 ms). Der 12-GiB-Host-Deckel hält.
    PREFILL IST VÖLLIG UNBERÜHRT von der SSD-Stufe (13,5 s mit und ohne
    Store-Karte); der Decode kostet rund 12 %, weil dort je Schritt ein
    Nachschlagesatz anfällt statt einer amortisierten Menge.
    ERSTE ANFRAGE NACH DEM START ist wertlos (18 tok/s, ttft 745 s inkl. Laden)
    — Triton-JIT und kalte Graphen. NICHT in Tabellen übernehmen.
    WARUM ES GEWINNT: das TP2-All-Reduce stand im Profil bei 21 % der GPU-Zeit
    (Punkt 33 folgend), PP kennt es nicht. Die zusätzliche Pipeline-Blase wiegt
    das nicht auf. Meine Gegenvorhersage war falsch, zweimal.
    → Produktionswechsel am 23.09. spät auf Peuquis Ansage vollzogen, in der
      Variante aus Punkt 40 (Karten statt Platte, Host 3 GiB).
    OFFEN vor einem Produktionswechsel: Wiederholung an einem anderen Tag,
    Startzeit (PP4 lädt länger), und die Geräteliste aus Punkt 39.

39. **ERLEDIGT → Punkt 40.** **Die Kaskade kennt nur EINE Store-Karte — deshalb geht Flash-Next bei PP4
    auf die SSD, obwohl 45 GB VRAM brachliegen (23.09. abends, OFFEN).**
    `VLLM_QWEN4EXP_PLE_STORE_DEVICE: int | None` — ein Wert. Ist das Budget
    voll, fällt der Rest auf die Platte. Bei PP4 sind das 16,8 GB, während
    GPU 1/2/3 zusammen rund 45 GB frei haben (die KV-Blockzahl richtet sich
    nach der knappsten Stufe, der Rest bleibt liegen: `Available KV cache
    memory` 8,66 GiB auf Stufe 2 gegen 5,15 auf Stufe 3).
    GEPLANTE REIHENFOLGE (mit Peuqui festgelegt): eigenes VRAM → Host
    (gedeckelt) → genannte Karten der Reihe nach → Platte. Das ist die heutige
    Reihenfolge; es fehlt nur die Mehrzahl bei der dritten Stufe.
    SCHNITT: `envs.py` zwei Parser auf Listen · `common/ple.py`
    `ple_store_devices()`, Budget als Summe, `PLEStoreSegment` bekommt ein
    Zielgerät · `nvidia/ple_layer.py` eine Tabelle je Karte, Prüfung je Karte,
    segmentweises Nachschlagen. **`plan_ple_placement` bleibt unberührt** — es
    verteilt nur Zeilen auf Stufen, die Summe der Budgets genügt ihm.
    KNIFFLIG: `_remote_lookup` macht heute EINEN Gather über EINE Tabelle
    (`ple_store_indices`); mit mehreren Karten wird daraus ein Gather je Karte
    plus Zusammenführen — im Pfad, der je Decode-Schritt aus einem CUDA-Graph
    über Prozessgrenzen läuft.
    **P2P/IPC lohnt hier NICHT (gemessen):** Karte→Karte direkt 1766 MiB/s,
    über den Host 1605, Host→Karte allein **3200**. Alle Karten hängen als
    `PHB` am selben Root-Complex, ein Peer-Kopiervorgang belegt zwei x4-Strecken
    in Reihe. P2P gibt es ohnehin nur innerhalb einer Generation
    (GPU0↔GPU2 RTX, GPU1/3/4 V100; über die Grenze `NS`). Der Connector tauscht
    heute über gemeinsamen Host-Speicher (`cuMemHostRegister`, D2H-Events), ein
    IPC-Umbau wäre erheblich und brächte ~10 % auf einem Teilstück. ZURÜCKGE-
    STELLT, nicht verworfen: gemessen wurde ein großer Block, bei vielen kleinen
    Zeilen zählt Latenz mehr.
    **HOST-DECKEL IST ZU WEICH:** der Planer segnet `HOST_GIB` anhand von
    „verfügbar" ab, und diese Zahl rechnet den Seitencache mit. Bei
    `HOST_GIB=12` meldete er „fits (16.47 GiB available)", das Laden drückte
    dann 9 GiB zusätzlich in den Swap. Der Deckel müsste den erwarteten
    Ladedruck einrechnen oder schlicht hart sein.

40. **Store-Stufe als Kartenliste, spät geladen — PP4 mit Host 3 GiB ist die
    neue Produktion (23.09. spät). Punkt 39 erledigt, mit anderem Gewinn als
    erwartet: kein Decode-Gewinn, aber 9–11 GiB Host frei.**
    UMBAU (Fork, Branch `qwen4exp-ple-tier-cascade`):
    `VLLM_QWEN4EXP_PLE_STORE_DEVICES` (Liste, Füllreihenfolge) und
    `VLLM_QWEN4EXP_PLE_STORE_RESERVE_GIB` (Freihalte-Wert je Karte, Vorgabe
    0,5) ersetzen `STORE_DEVICE`/`STORE_GIB`, ohne Alias. Der Rang plant nur
    noch VRAM → Host → Rest an den Worker. Der Worker bindet beim Registrieren,
    lädt aber erst nach `capture_model` und VOR `warmup_kernels` (das ist der
    erste Schritt, der den Worker echt fragt — V2-Runner, `dummy_run=False`).
    Dafür melden alle Ränge über `all_gather_object` den Restbedarf ihrer Stufe
    `max(0, allocated + peak_activation − reserved)` (Capture ruft
    `empty_cache`), der Spawn-Rang schickt ihn über den Steuerkanal (Ready-Pipe
    jetzt duplex), der Worker misst `mem_get_info` je Karte, füllt der Reihe
    nach, teilt Rangspannen an Kartengrenzen und quittiert. Store-Karten mit
    `data_parallel_size > 1` werden abgelehnt.
    MESSUNG PP4, heute, 12 Keime (7102–7107, 8201–8206), ~29.200 Tokens, nach
    Wegwerf-Anfrage 7101:

    | Host | Rest auf | Decode Mittel (Spanne) | Host frei | Swap raus |
    |---|---|---|---|---|
    | 12 GiB | Platte 16,8 | 36,0 (32,5–38,0) | 2,7–3,3 GiB | jede Anfrage |
    | 12 GiB | GPU 2 16,8 | 35,3 (32,8–37,6) | 4,7–5,3 GiB | 0 |
    | 3 GiB | GPU 4 25,8 | 39,5 (32,7–45,8) | 12 GiB | 0 |
    | 3 GiB | GPU 2 21,5 + GPU 1 4,3 | 36,9 (32,0–43,3) | 13,7–14 GiB | 0 |

    Prefill überall 13,5–14,0 s. Decode streut ±3 tok/s (Temperatur 1, MTP).
    ⇒ Store auf einer Pipeline-Karte ist ~7 % langsamer als auf der leeren
    GPU 4 (Hypothese: zwei Prozesse teilen sich die Karte zeitlich, kein MPS;
    ~2 Standardfehler, nicht hart belegt). Der Gewinn ist der Host-Anteil 3
    statt 12 GiB, und GPU 4 bleibt für VLM/TTS frei. Die Platte hält den
    Seitencache voll und lagert bei JEDER Anfrage aus.
    Greedy bitgleich zur PP4-Platte (`323e7f30…`, `727bccba…`, `018b693f…`),
    Nadeln 4/4 bei 24.488 und 101.605 Tokens.
    DREI FEHLER ERST IM ECHTEN BOOT GEFUNDEN:
    - `logger.info_once` mit Liste → „unhashable type: list" beim Start.
    - `copy_ple_embedding_shard_` kopierte über `.to(device)`: der Allokator
      behielt je Karte einen 0,37-GiB-Zwischenblock (ein Checkpoint-Shard,
      128 Shards à 2,5 Mio. Zeilen à 160 B) → OOM auf der bis zum Puffer
      gefüllten Karte. Jetzt `target.copy_(source)`, gemessen 382 → 0 MiB.
      [ZURÜCKGENOMMEN 24.09.: der angebliche KV-Gewinn (Stufe 0 2,97 → 4,81 GiB,
      Pool 433.653 → 564.725) ist nicht der Korrektur zuzuschreiben. Ein
      TP2×PP2-Boot mit Korrektur zeigte 2,70 GiB / 383.455 Tokens gegen
      3,89 GiB / 550.781 am Mittag ohne — die KV-Messung schwankt mit dem
      Zustand des Compile-Caches (Profil-Lauf), die Boots sind kein A/B.]
    - Steuerkanal: EOF beim regulären Stopp warf einen Traceback.
    PUFFER: die Stufen wuchsen mit den ersten echten Anfragen 148/189/251 MiB
    über ihren gemeldeten Bedarf (NCCL, JIT) — Vorgabe darum 0,5 statt 0,25.
    Die Karten 1–3 haben nach dem Aufbau nur ~31 GiB frei (22,0 / 7,0 / 1,9),
    nicht die 45 GB aus Punkt 39.
    AIFRED: `scripts/llama-swap-autoscan.py` `enforce_ple_store_reserves`
    (ersetzt `enforce_ple_store_budgets`) setzt auf Karten AUSSERHALB der
    Pipeline (Ordinal ≥ TP×PP) den Freihalte-Wert = gemessene TTS-/VLM-Spitze
    der Variante + 1 GiB Sicherheit; Pipeline-Karten bleiben auf der Vorgabe.
    Ebenso `ple_cascade.py` und die Menüanzeige (`PLE→Host→GPU 2+1+3→SSD`).
    PRODUKTIONSABNAHME 23.09. 22:31–22:50 (Eintrag `…-MTP-vllm`): Boot
    9,5 min, Greedy 3/3 bitgleich, Prefill 13,5 s, Decode 40,0–43,4 tok/s
    (7102, 7103, 8201), kein Swap, KV 564.725. Fork `7a906544` = work-main,
    Tag `verified-2026-09-23`; Kopier-Korrektur als eigener Commit `2727bb3c`
    (Vorlage für einen Bugfix-PR an 1Cat).
    OFFEN: Wiederholung an einem anderen Tag (Punkt 38), Test-Einträge in
    llama-swap aufräumen (`k0`, `prof2`, `pp4-*`), PR #646 an den neuen
    Vertrag angleichen, Ursache der übrigen 1,47 GiB KV-Zuwachs, Messung ob
    `STORE_DEVICES=4,1,2,3` (leere Karte zuerst) beides verbindet — dann aber
    ohne VLM/TTS.

41. **Erste ECHTE Plattenmessung der PLE-Stufe: kalt kostet nur Prefill,
    +0,3 bis +2,5 s bei 15–17k Tokens, Decode unverändert (23.09. spät).**
    Frühere Aussagen „SSD deutlich langsamer" waren so nie gemessen: die
    Abnahme vom 16.09. wurde aus dem Seitencache bedient (18 Major-Faults,
    Entwurf Abschnitt 12); eine spätere Kaltmessung mit `drop_caches` (im
    Design-Dokument und im PR-Text von #646) las nur 10–56 MiB Plattenzeilen
    je Anfrage bei 3,3 GiB Plattenanteil und maß den Decode (±0,5 %), nicht
    den Prefill. „Millisekunden je Zeile" war eine Schätzung, und die 545 s
    aus Punkt 37 betrafen das Massenladen mit `MADV_RANDOM`, nicht den Zugriff.
    (Korrektur 24.09.: in der Nacht zuerst fälschlich „nie gemessen" berichtet.)
    AUFBAU: Eintrag `…-pp4-alldisk-test` (PP4, `PLE_VRAM_RESERVE_GIB=40`,
    `HOST_GIB=0.01`, `DISK=1`): 47,67 GiB auf der Platte, 67.108 Zeilen im
    Host. Seitencache der PLE-Datei per `posix_fadvise(DONTNEED)` geräumt
    (ohne root; gemappte Seiten bleiben) und je Anfrage per `mincore`
    gemessen (Scratchpad `pagecache.py`), Major-Faults des Workers aus
    `/proc/<pid>/stat` (`cold_probe.py`). Prompts: sechs verschiedene
    45.000-Zeichen-Abschnitte aus den Journalen — die 22-Wörter-Prompts von
    `prefill_probe.py` teilen fast alle N-Gramme und treffen den Cache
    unrealistisch oft.
    ERGEBNIS (erste Anfrage je Text, Cache 0,5–2,9 %):

    | Text | Produktion Prefill / Decode | Platte kalt Prefill / Decode | Plattenzugriffe |
    |---|---|---|---|
    | QWEN4EXP@0 | 12,5 s / 53,2 | 12,8 s / 52,9 | 201.580 (787 MiB) |
    | QWEN4EXP@45000 | 9,5 / 46,4 | 10,8 / 44,3 | 190.787 |
    | TURING@0 | 8,2 / 39,8 | 10,7 / 40,8 | 171.278 |
    | TURING@45000 | 8,4 / 42,8 | 10,7 / 36,7 | 169.846 |
    | DEEPSEEK@0 | 7,7 / 44,8 | 10,0 / 46,0 | 155.919 |
    | STAND@0 | 8,2 / 40,3 | 10,5 / 43,8 | 161.041 |

    ~15.000 zufällige 4-KiB-Zugriffe/s über USB (32 Leser-Threads);
    vermutlich versteckt PP4 einen Teil der Wartezeit hinter den anderen
    Stufen (nicht gemessen). Swap beim Laden 5 MiB (Host-Anteil ~0).
    MESSFEHLER: der zweite Durchlauf mit denselben Texten traf vLLMs
    Präfix-Cache (Prefill 2,3–2,7 s) und sagt nichts über die Platte.
    Warm-gegen-kalt braucht NEUE Texte bei gefülltem Seitencache.
    ⇒ Die Platte taugt als letzte Stufe (Zwei-Karten-Rechner, wenig RAM);
    für den Mini bleiben die Pipeline-Karten besser (kein Prefill-Aufschlag,
    kein Plattenverkehr).

42. **„Host-Deckel zu weich" (Punkt 39) aufgeklärt: die Prüfung rechnet
    richtig, das Auslagern kam vom gemappten Platten-Bestand — BEHOBEN,
    Fork `2a54e90a` (23./24.09. nachts).**
    PRÜFUNG: `check_ple_host_share` sah am 23.09. 23:21 23,05 GiB verfügbar,
    rechnete 23,05 − 12 (Host) − 7,67 (Reserve) = 3,38 GiB Rest; tatsächlich
    blieben nach dem Laden 3,31 GiB. Die Engine (API-Server, EngineCore, vier
    Stufen, PLE-Worker, ~4,5 GiB Shared Memory) braucht 7,75 GiB — genau die
    Reserve. Die „16,47 GiB" aus Punkt 39 stammten aus einer Info-Zeile des
    Workers, nicht aus der Prüfung. Swap WÄHREND DES LADENS (2,2 GiB bei 23 GiB
    verfügbar) ist normales Auslagern kalter Seiten beim Streamen der 53-GB-
    Datei (Swappiness 60), kein Mangel.
    URSACHE des Auslagerns im Betrieb: die Platten-Stufe liest über private
    Datei-Mappings; jede berührte Seite blieb im Worker gemappt, der Kernel
    behält gemappte Seiten und lagert stattdessen andere Prozesse aus.
    FIX: nach dem Lesen `madvise(MADV_DONTNEED)` je Shard (Seiten bleiben im
    Seitencache, nur entmappt), nur für dateigestützte Shards (sonst
    zerstört es anonymen Speicher — ein 1Cat-Test täuschte das Mapping per
    Stub vor und stürzte ab; jetzt echte safetensors-Datei).
    A/B, PP4, Host 12 GiB, 16,8 GiB Platte, 12 echte Texte, 3 GiB verfügbar:

    | | ohne Fix | mit Fix |
    |---|---|---|
    | Worker RssFile nach 12 Anfragen | 112 → 1.939 MiB | 105–109 MiB flach |
    | Swap-Out gesamt | ~2.100 MiB | ~96 MiB (ab Anfrage 4 ≤ 1,3 MiB) |
    | Prefill / Decode | 8,8–9,5 s / 37–53 | 8,6–9,4 s / 37–54 |

    Tests: 144 bestanden (zwei V100), Mutationsprobe schlägt an.
    ZWEITER FUND, PRODUKTION: das Laden der Store-Tabelle (25,8 GiB) las über
    dieselben Mappings; danach hielt der Worker 11,2 GB RssFile. Fix
    `ddc146b2` (Freigabe nach dem Laden, gemeinsame Methode
    `_release_mapped_pages`): 402 MB RssFile, Greedy 3/3 bitgleich, Prefill
    13,7 s, KV 564.725. Tag `verified-2026-09-24`.
    OFFEN, Entscheidung Peuqui: UNTERGRENZE für freien Host-RAM. Die Prüfung
    garantiert nur „Rest ≥ 0" nach Engine-Reserve; für VS Code/Chrome/AIfred
    bleibt dann nichts. Vorschlag: `VLLM_QWEN4EXP_PLE_HOST_MIN_FREE_GIB`
    (Vorgabe z. B. 4 GiB) in der Startprüfung einrechnen UND nach dem Capture
    (späte Stelle aus Punkt 40) messen; unterschritten → Startabbruch mit
    empfohlenem `HOST_GIB`. Verhaltensänderung, daher nicht eigenmächtig.

43. **KV-Budget taugt nicht als A/B zwischen Boots (24.09. nachts).**
    TP2×PP2 mit `HOST_GIB=3`, gleicher Aufbau: 13:08 Stufe 0 3,89 GiB, Pool
    550.781; 00:58 (mit Kopier-Korrektur) 2,70 GiB, Pool 383.455 — der Wert
    der alten Produktion (Punkt 31). Greedy 3/3 identisch. vLLM misst das
    KV-Budget über einen Profil-Lauf, dessen Spitze vom Compile-Cache
    abhängt (Kommentar in `determine_available_memory`). Wirkung von Code auf
    KV nur mit mehreren Boots je Seite und gleichem Cache-Zustand behaupten.
    Folge: die Kopier-Korrektur (`2727bb3c`) ist belegt für den
    Allokator (382 MiB isoliert) und den OOM auf der gefüllten Store-Karte,
    NICHT als KV-Gewinn ohne Kaskade → kein eigener PR, sie geht mit #646.
    Test-Eintrag `…-tp2pp2-copyfix-test` in llama-swap zum Aufräumen.

44. **Store-Stufe archiviert, bevor sie zurückgebaut wird (24.09. morgens).**
    Peuqui: Rückbau auf VRAM → Host → Platte (KISS, Messung und Rückbau in
    Punkt 45), aber die Arbeit bleibt abrufbar:
    - Fork: Branch `archive/ple-store-cardlist` + Tag
      `archive-ple-store-cardlist-2026-09-24` → `ddc146b2` (Kartenliste,
      spätes Laden, Steuerkanal, beide Freigabe-Korrekturen, Stand der
      Produktion bis 24.09. morgens).
    - Fork: Branch `archive/ple-cardlist-pr646` → PR-Stand für #646 mit
      Signed-off-by (Worktree-Branch `ple-cardlist-try`).
    - AIfred: Tag `archive-ple-store-cardlist-2026-09-24` → `11cf1a63`
      (Autoscan-Freihalte-Werte, Kaskaden-Plan, Menüanzeige).
    - llama-swap: Sicherungen `config.yaml.20260924-*` in
      `~/.config/llama-swap/backups/` (Produktion mit Karten).
    Wiederbeleben: Branch auschecken bzw. Tag cherry-picken; Messwerte in
    Punkt 40–42.

45. **Store-Stufe zurückgebaut: VRAM → Host → Platte, Produktion Host 0
    (24.09. morgens).** Peuqui: „Haufen Code-Komplexität für kaum Gewinn".
    MESSUNG vor dem Rückbau, PP4, kalter Seitencache, 12 echte Texte
    (8–17k Tokens), Stufe 0 hält 18,89 GiB PLE im VRAM:

    | | Host 0, Platte 28,8 GiB | Host 3, Platte 25,8 GiB |
    |---|---|---|
    | Prefill, Summe über 12 | 105,1 s | 102,9 s |
    | Decode Mittel (Spanne) | 40,8 (35,6–50,9) | 41,1 (34,9–45,4) |
    | verfügbar | 17,6–17,8 GiB | 13,2–13,6 GiB |
    | Swap-Out | 0 | 0 |
    | Major Faults/Anfrage | 37k–118k (143–459 MiB) | 34k–108k |

    Gegen die Kartenliste (Punkt 41): kalt +0,3–2,5 s Prefill, Decode gleich.
    Die Kartenlauf-Zeile dieser Reihe ist wertlos (AIfred-Anfrage um 06:50,
    Warm-up 793 s). KV-Pool 437.836 (Platte) gegen 564.725 (Karten) — nach
    Punkt 43 kein A/B, und bei Single-User kein Kriterium.
    RÜCKBAU:
    - Fork `b7e07eb4`: Store-Stufe, Kartenliste, Steuerkanal, später
      Auslöser weg; `VLLM_QWEN4EXP_PLE_DISK=1` startet die Kaskade; der
      Worker liest den Checkpoint in place. Behalten: `MADV_DONTNEED` nach
      jedem Platten-Gather (Punkt 42), `copy_` ohne Zwischenkopie
      (Punkt 43). `worker.py`, `gpu_worker.py`, `ple_offload_layer.py` und
      deren Test wieder auf dem Stand vor Punkt 40. 138 Tests grün (zwei V100),
      Mutationsprobe schlägt an.
    - AIfred `eb14e57e` + `4359e9aa`: Autoscan-Freihalte-Werte, Kaskaden-Plan,
      Config-Werte weg; Menü zeigt `PLE→Host`, `PLE→Host→SSD`, `PLE→SSD`.
      1001 Tests grün. Autoscan nach `llama-swap-restart`: keine Änderungen.
    - llama-swap: vier Produktions-Einträge PP4 `12,12,12,12`, `HOST_GIB=0`,
      `DISK=1`; 14 Test-Einträge entfernt (Sicherungen
      `config.yaml.20260924-*`).
    - PR #646: lokaler Branch `ple-disk-only` im PR-Worktree =
      `93dac284` + Kopier-Korrektur `88684bfd` + Rückbau `e2e50dd0`
      (Endbaum = Fork-Rückbau per Cherry-Pick, Signed-off-by). Entwurf
      `upstream-contrib/03-1cat-issues/pr-646-update-2026-09-24.md`
      neu geschrieben. Nicht gepusht.
    ABNAHME Produktion (24.09. 07:36, Fork `b7e07eb4`, Eintrag
    `…-MTP-vllm`): Verteilung 18,89 GiB VRAM / 0 Host / 28,79 GiB Platte,
    ein Plattensegment; Greedy 3/3 bitgleich zu `greedy_fn_prod_pp4.json`
    UND `greedy_fn_pp4_disk.json`; Nadeln 4/4 bei 24.488 und 101.605;
    Worker RssFile 113 MB nach Laden und nach allen Anfragen; 18 GiB
    verfügbar, Swap-Belegung unverändert (16,3 GiB Altbestand, kein Zuwachs).
    Fork `83324b0e` (nur Testkommentar dazu) = `qwen4exp-ple-tier-cascade` =
    `work-main`, gepusht, Tag `verified-2026-09-24-rollback`.
    PR-Branch `ple-disk-only`: test_ple 79, offload_worker 31,
    sm70_decode_graph 24, release_cleanup 4, executor 11 grün;
    weight_loading 27 + 1 bekannter Fehler (wie Eltern); pre-commit
    (`~/.venv/precommit/`) alle Hooks grün inkl. mypy-3.10, nach Umstellung
    auf `torch.accelerator.memory_reserved` im Kopier-Test (auch Fork
    `9de097de`, Mutationsprobe schlägt an). `test_executor` braucht Netz: die neue
    `huggingface_hub` lehnt mit `HF_HUB_OFFLINE=1` unvollständige Snapshots
    ab (Qwen3-0.6B ohne `.gitattributes`/`LICENSE`/`README.md`).
    UNTERGRENZE für freien Host-RAM (Punkt 42): verworfen (Peuqui 24.09.).
    TP2×PP2-NACHMESSUNG für #646 (24.09. 08:25–09:25, Fork `9de097de`,
    Testeinträge danach entfernt): 12 echte Texte kalt, Greedy 3/3 identisch
    zu `greedy_fn_tp2pp2_copyfix.json` in ALLEN drei Varianten.

    | TP2×PP2 | Prefill Σ12 | Decode Mittel | verfügbar | Swap je Anfrage |
    |---|---|---|---|---|
    | vorher `HOST_GIB=6`, ohne Kaskade | 124,8 s | 29,4 (17,7–63,3) | 2,7–3,3 GiB | 0–306 MiB |
    | Kaskade Host 0 + Platte 8,3 GiB | 118,8 s | 49,0 (44–65) | 16 GiB | 0 |
    | Kaskade Host 2 + Platte 4,3 GiB | 117,3 s | 49,6 (43–63) | 11,5 GiB | 0 |

    „Vorher“ lief mit aktivem AIfred-Dienst: 12 GiB gepinnt → 2,7 GiB frei →
    Swap bei fast jeder Anfrage → Decode halbiert. Kein Code-Nachteil des alten
    Pfads (im alten PR-Text gleichauf), sondern RAM-Druck. Erster Boot von
    „vorher“ scheiterte korrekt an der Startprüfung (12,42 GiB verfügbar,
    Vormodell noch im Speicher); die nächste Anfrage bootete sauber.

46. **MTP-Drafter-FP8-Experten laufen nur auf V100 (24.09., nicht bauen).**
    1Cats FP8-Expertenpfad (`csrc/sm70_turbomind/`, Software-Entpackung +
    Volta-`m8n8k4`) ist hart an `is_exact_sm70_cuda_platform()` gebunden; auf
    der RTX 8000 fällt vLLM auf Triton-`fused_moe`, das `fp8e4nv` erst ab
    SM89 kennt (Hürde c in Punkt 30). Wege, falls je nötig: Kernel für sm_75
    mitbauen + Gate lockern, oder MTP-Experten auf der RTX beim Laden nach
    FP16 entpacken (~1,3 GB). Peuqui: festhalten, nicht bauen — der Drafter
    liegt auf der letzten PP-Stufe, in Produktion eine V100.

47. **Seitenfreigabe als Schalter `VLLM_PLE_DISK_RELEASE_PAGES` (24.09.).**
    Anlass: 1Cat-Draft #684 (yangzhuxinyzx) beschleunigt kurze Gathers der
    Platten-Lane und setzt darauf, dass die Seiten eingeblendet bleiben;
    unsere Freigabe (Punkt 42) griff auch dort (gemeinsamer Leser
    `_gather_mapped_rows`). Peuqui: Schalter statt Beschränkung auf die
    Kaskade. Voreinstellung AUS (ohne Schalter ändert sich nichts), gilt für
    Kaskade UND Platten-Lane. Fork `03b8cb99`; Tests 139 grün, zwei
    Mutationsproben (immer an / immer aus) schlagen je beim richtigen Test an;
    pre-commit grün. llama-swap: alle acht Flash-Next-Einträge mit
    `VLLM_PLE_DISK_RELEASE_PAGES=1` (Sicherung `…-vor-release-pages`).
    ABNAHME 10:35: Schalter in der Worker-Umgebung, Greedy 3/3 bitgleich zu
    beiden Referenzen, Nadeln 4/4 (24.488 / 101.605), Worker RssFile 119 MB
    flach. Fork = work-main, Tag `verified-2026-09-24-release`.
    Probe-Merge #684 auf work-main: 10 von 11 Dateien automatisch, Konflikt
    nur in `_disk_embedding_lookup` (sein Schnellweg ≤128 Zeilen gegen unseren
    gemeinsamen Leser). Übernahme erst nach Merge bei 1Cat, dann Schnellweg in
    `_gather_mapped_rows` ziehen und messen.
    PR-Branch `ple-disk-only` = `93dac284` + `88684bfd` (Kopier-Korrektur) +
    `a0f93cf7` (Rückbau + optionale Freigabe); Text
    `upstream-contrib/03-1cat-issues/pr-646-body-new.md` (TP2×PP2 mit
    „vorher“, PP4, Elternspalte, #684-Hinweis). GESENDET 24.09. ~11:00
    (Force-Push a0f93cf7, neuer Titel/Text, Kommentar).
