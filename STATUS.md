# STATUS — Stato Avanzamento Progetto El Capitan LiDAR

File di coordinamento tra **portatile**, **PC fisso** e lavoro in coppia.
**Regola di sessione:** all'inizio di ogni sessione fare `git pull` e leggere questo file; a fine sessione aggiornarlo prima di `git commit && git push`.

---

## 1. Stato Attuale
- **Fase corrente:** **Fase 1** — Fase 0 completata (`elcapitan_native.bin` + PNG + 10 `.bin` sintetici + test unitari). Si entra nel codice **C (`seq/`)**.
- **Proposta ai docenti:** **APPROVATA** dal prof. Fabio Tosi (risposta del 16/12/2026):
  - Arrivare fino alla **mappa di densità sullo stereogramma** (Kernel 1 + Kernel 2 obbligatori).
  - Individuazione automatica delle **famiglie di fratture** dichiarata **non obbligatoria** (solo se avanza tempo).
  - **Nuova richiesta sul Kernel 1:** confrontare lo **stencil diretto $O(W^2)$** con una **versione separabile $O(W)$** o con **immagini integrali (SAT) $O(1)$**.
- **Prossimo passo immediato:**
  1. Scrivere il loader C condiviso in `common/` per leggere il formato `.bin` (`EC3D`, header 64 B + `x, y, z, valid, rgb`, in layout AoS e SoA).
  2. Implementare la baseline C `-O3` in `seq/` per **Kernel 1** (finestra $W \times W$, filtro `valid` + soglia discontinuità 3D $\tau$, covarianza centrata 3×3, autovalori analitici + Rayleigh, normale verso scanner, inclinazione/curvatura/planarità/linearità) e **Kernel 2** (proiezione equiareale di Schmidt + istogramma per zone).
  3. Validare `seq/` sui 10 `.bin` sintetici (`data_bin/synthetics/ground_truth.json`) e raccogliere i primi tempi di riferimento su `data_bin/elcapitan_native.bin` per $W \in \{5, 9, 15, 21\}$.

---

## 2. Ambienti Hardware Registrati
> **Regola sperimentale:** non mescolare MAI nello stesso grafico o tabella misure prese su CPU diverse (es. portatile vs fisso) o GPU diverse (es. Colab T4 vs GPU locale vs cluster DISI). Dichiarare sempre la macchina usata.

| Dispositivo | CPU / Estensioni | GPU | Ruolo previsto |
|---|---|---|---|
| **Portatile (Linux)** | AMD Ryzen 7 5825U (8C/16T, AVX2 + FMA) | Integrata Radeon (no CUDA) | Sviluppo, preprocessing, eventuale CPU Seq/SIMD *(collegato a corrente, profilo fisso)* |
| **PC Fisso (casa)** | AMD Ryzen 5 9600X (6C/12T, AVX2 + FMA + AVX-512) | AMD Radeon RX 9070 XT ASUS Prime *(no CUDA)* | Sviluppo, preprocessing, benchmark dedicati CPU Seq/SIMD *(non mescolare con il portatile)* |
| **Google Colab** | vCPU condivise *(evitare per benchmark CPU)* | NVIDIA Tesla T4 (`sm_75`) | Ambiente principale CUDA: profiling (`ncu`, `nsys`) e serie `v0 → v5`, Kernel 2, Roofline |
| **Cluster HPC DISI** *(se disponibile)* | — | A100 (`sm_80`) / L40 / H100 | Alternativa omogenea o confronto architetturale esplicito (es. FP32 vs FP64 su T4 vs A100, rilevante per SAT/separabile) |

---

## 3. Decisioni Tecniche Congelate (vedi `docs/roadmap_tecnica.md` v3)
- **Ritaglio parete prima della proiezione:** `z > 30 m` AND `sqrt(x² + y²) > 400 m` → **24,818,858 punti** di parete (elimina ~34M punti di prato/alberi/cime pini e 2,819 residui di fondovalle che aggiungevano ~407 righe vuote in basso nella Range Image).
- **Range Image 2D:** **una sola risoluzione nativa (`0.010°`)**, centrata su `-X` (`θ = atan2(y, -x)`, `φ = atan2(z, sqrt(x²+y²))`), collisioni risolte con z-buffer (`min r`). Scaling in Fase 7 **solo per crop** alla risoluzione nativa.
- **Due kernel CUDA obbligatori:**
  - **Kernel 1:** stencil 2D $W \times W$ ($W \in \{5, 9, 15, 21\}$), covarianza 3×3 **centrata** (1 passata su $\vec{p}_i - \vec{p}_c$ + correzione baricentro), autovalori analitici + **quoziente di Rayleigh** ($\lambda_3 = \vec{n}^T C \vec{n}$), normale orientata verso scanner `(0,0,0)`.
    - **Confronto algoritmico aggiunto su richiesta del prof. Tosi:** confrontare lo stencil diretto $O(W^2)$ con **versione separabile $O(W)$** (`1×W` + `W×1`) e/o **immagini integrali (SAT) $O(1)$** su $W \in \{5, 9, 15, 21\}$. Vincoli da verificare e discutere: (a) separabile/SAT non supportano la soglia di discontinuità 3D dipendente da $p_c$ (solo maschera `valid`) → confronto prestazionale + impatto sui bordi; (b) 10 canali (`n, Σp, Σpp^T`) richiedono **coordinate traslate rispetto a origine locale + FP64** (obbligatorio su SAT; da verificare FP32 traslato vs FP64 sul separabile).
  - **Kernel 2:** densità sullo stereogramma di Schmidt (emisfero inferiore $n_z \le 0$, disco già di raggio 1, **istogrammi per zona `hist[zone][G*G]`** con privatizzazione in Shared Memory, assi `-X, +Y, +Z`). Individuazione automatica delle famiglie di fratture **opzionale** (solo se avanza tempo).
- **Divisione coppia (sicura per l'orale):** Fase 0 + 1 insieme; poi **Persona A = CPU SIMD + Kernel 2 CUDA**, **Persona B = Kernel 1 CUDA**, con code review incrociata obbligatoria.

---

## 4. Checklist Avanzamento Fasi
- [x] Setup repository Git + GitHub (`3dAnalisys_capitan`)
- [x] Estrazione `.las` e ispezione statistica (`preprocessing/inspect_las.py`)
- [x] Roadmap tecnica completa e revisione incrociata (`docs/roadmap_tecnica.md` v3)
- [x] Proposta inviata e **approvata** dal prof. Fabio Tosi (`mail.txt`, risposta 16/12/2026)
- [x] **Fase 0:** `build_range_image.py` (`.bin` + controllo RGB/aliasing + test unitari `tests/test_build_range_image.py`) + `generate_synthetics.py` (10 `.bin` sintetici + `ground_truth.json`)
- [ ] **Fase 1:** Baseline C `-O3` (`seq/`) per Kernel 1 e Kernel 2 + validatore numerico
- [ ] **Fase 2:** CPU SIMD (`simd/`, SoA + AVX2/FMA sul loop covarianza)
- [ ] **Fase 3:** CUDA Naïve Kernel 1 (`cuda_v0_naive/`, AoS + profiling `ncu`)
- [ ] **Fase 4:** Ottimizzazioni Kernel 1 (`v1` SoA → `v2` Shared Memory `16×16`/`32×8` + studio FP32/FP64/Rayleigh → eventuali `v3`/`v4` → **`v5` Separabile $O(W)$ e/o Immagini Integrali SAT $O(1)$ vs Stencil diretto $O(W^2)$**)
- [ ] **Fase 4b:** Kernel 2 CUDA (`v0` atomiche globali → `v1` privatizzazione Shared Memory per zone)
- [ ] **Fase 5:** Roofline Model Kernel 1 (`v0 → v5` e al variare di `W`)
- [ ] **Fase 6:** Ripartizione tempi (`Preprocessing`, `H2D`, `Kernel 1`, `Kernel 2`, `D2H`) per ogni `W` + Pinned Memory (+ eventuali CUDA Stream su `nsys`)
- [ ] **Fase 7:** Scaling per crop (250K → 25M) e `W ∈ {5,9,15,21}` + Crossover point CPU SIMD vs GPU
- [ ] **Fase 8:** Mappe geologiche, confronto multiscala, stereogrammi di Schmidt per zona (famiglie di fratture opzionali) e slide (12–13 min)

---

## 5. Log delle Sessioni

### Sessione 1 — 2026-12-15 (Portatile, Linux)
- **Setup & Git:** inizializzato repo su `main`, collegato remote SSH `git@github.com:sush-web/3dAnalisys_capitan.git`, primo commit (`3bb96b6`). Create cartelle base e `README.md` con registro trasparente AI.
- **Ambiente Python:** estratto `dati_iniziali/ElCapitan_20220504_1800.las` (1.53 GB) e creato `.venv` con `laspy`, `numpy`, `matplotlib`, `pillow` (`preprocessing/requirements.txt`).
- **Ispezione dati reali (`preprocessing/inspect_las.py` + verifiche mirate):**
  - `59,003,461` punti totali (LAS 1.3, format 2); `X ∈ [-840.3, -1.06] m` (0 punti con `X ≥ 0`), `Y ∈ [-710.7, +569.7] m`, `Z ∈ [-5.7, +967.9] m`.
  - `RGB` in formato `uint16` nel byte alto (`0..65280` → `>> 8`); `Intensity` sempre `0`.
  - Distribuzione distanze nettamente bimodale: ~34M punti entro 300 m (prato/alberi, di cui 2,13M con `z > 30 m` = cime pini), quasi vuoto tra 300–500 m, ~24,8M punti di parete (`d > 400 m` & `z > 30 m`).
  - Verificato impatto di `z > 30 m` oltre i 400 m: rimuove 2,819 punti di fondovalle (`Z` fino a `-4.8 m`), portando `φ_min` da `-0.68°` a `+3.39°` (~407 righe vuote risparmiate nella Range Image).
  - Verificato confronto radiale `√(x²+y²) > 400` vs `-x > 400`: differenza di soli 9,716 punti (0.04%), ma il taglio radiale è invariante all'orientazione dello scanner e riusa `hypot(x, y)` già necessario per `φ`.
- **Progettazione & Documentazione:** redatta bozza mail ai docenti; creata `docs/roadmap_tecnica.md` (v1), fatta revisionare criticamente (Claude Code) e aggiornata alla **v2** correggendo raggio stereogramma (= 1), comportamento diedri (curvatura non linearità), limite 48/64 KB shared memory su T4, bank conflict `16×16` vs `32×8`, definizione inclinazione, quoziente di Rayleigh, controllo aliasing, sintetici 3D a 700 m e divisione coppia bilanciata.
- **Comprensione concetti:** chiarite coordinate `(X, Y, Z)` centrate sullo scanner, ruolo di `√(x²+y²)` per `φ` e ritaglio, e gestione punti scartati (modello 3D interattivo).

### Sessione 2 — 2026-12-16 (Portatile, Linux)
- Configurato flusso multi-dispositivo (portatile ↔ PC fisso): creato `STATUS.md`, riabilitato il tracciamento Git di `GEMINI.md` (tolto da `.gitignore`) e aggiunta regola di lettura/aggiornamento automatico di `STATUS.md` in `GEMINI.md`.

### Sessione 3 — 2026-12-16 (PC Fisso, Linux)
- **Hardware PC fisso registrato:** `AMD Ryzen 5 9600X` (6C/12T, AVX2 + FMA + AVX-512) + `AMD Radeon RX 9070 XT` ASUS Prime (no CUDA) → CUDA esclusivamente su Google Colab (Tesla T4) o Cluster HPC DISI se disponibile. Ambiente `.venv` e `dati_iniziali/` già pronti anche sul fisso.
- **Risposta docenti ricevuta (prof. Fabio Tosi):** proposta approvata; scope obbligatorio fino alla mappa di densità sullo stereogramma (famiglie di fratture opzionali); aggiunto confronto sul Kernel 1 tra **stencil diretto $O(W^2)$** e **versione separabile $O(W)$ / immagini integrali (SAT) $O(1)$**. Aggiornati `GEMINI.md`, `STATUS.md` e `docs/roadmap_tecnica.md` (v3).
- **Fase 0 completata e verificata:**
  - Implementato e revisionato (con 4 fix da review Claude Code: `np.rint`, coerenza `H`/`W` senza `clip`, `np.unique` per `hit_count`, z-buffer deterministico con `np.lexsort` + dedup `first`) `preprocessing/build_range_image.py` + suite di test `tests/test_build_range_image.py` (`3/3 OK`).
  - Generato `data_bin/elcapitan_native.bin` (`610.9 MB`, tempo totale `9.01 s` su Ryzen 5 9600X): griglia **`4,921 × 8,136`** (`40,037,256` pixel), **`21,288,335` pixel validi** (`53.17%`), `3,530,523` collisioni risolte (`14.23%`), baricentro `(-713.64, -44.46, 423.00) m`.
  - Verifica visiva/aliasing (`results/fase0_previews/range_image_rgb.png`, `range_image_hits.png`, `range_image_hits_zoom500.png`): parete pulita senza terreno (in basso solo sagome vuote degli alberi rimossi); nello zoom `500×500` rilevate bande diagonali periodiche ogni ~33 px (`10.05%` vuoti, `4.72%` doppi) dovute al tilt (~`0.45°`) e passo reale (~`0.0103°`) dello scanner Riegl (confermate identiche prima/dopo `rint`).
  - Implementato `preprocessing/generate_synthetics.py`: generati 10 `.bin` (`200×200`, `valid=100%`, a ~700 m, `clean` + `noisy5mm`) per `vertical_90`, `slab_45`, `overhang_120`, `dihedral_90`, `oblique_75` (`ds_horiz = 50.0 cm` vs `12.2 cm` frontale) + `data_bin/synthetics/ground_truth.json`.
  - Rimossi commenti e codice morto dagli script Python di Fase 0 (preferenza utente: codice pulito senza commenti).

---

## 6. Note per Sincronizzazione tra Portatile e PC Fisso
1. **File NON tracciati su Git (da preparare una sola volta sul PC fisso):**
   - Copiare la cartella `dati_iniziali/` (contiene lo `.zip` da 785 MB / `.las` da 1.53 GB) nella root del progetto.
   - Creare l'ambiente Python:
     ```bash
     python3 -m venv .venv
     .venv/bin/pip install -r preprocessing/requirements.txt
     ```
   - I file `.bin` generati finiranno in `data_bin/` (anch'essa ignorata da Git: si rigenerano in pochi secondi con lo script di Fase 0 o si copiano su Drive/chiavetta).
2. **Routine a inizio/fine sessione su entrambi i PC:**
   - Inizio: `git pull` → leggere `STATUS.md` (alla prima sessione sul PC fisso compilare la riga hardware nella Sezione 2!).
   - Fine: aggiornare `STATUS.md` → `git add ... && git commit -m "..." && git push`.
3. **Prima della consegna ai docenti (4–5 giorni prima dell'esame):** ricordarsi di rimuovere o escludere dallo zip/tag di consegna eventuali file interni di coordinamento (`GEMINI.md`, `STATUS.md`, `mail.txt`, `revisione_roadmap_per_gemini.md`), mantenendo la dichiarazione trasparente sull'uso dell'AI in `README.md` e nelle slide.
