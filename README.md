# Analisi Geometrica 3D Multiscala della Parete di El Capitan (Yosemite)

Progetto per il corso **Sistemi di Elaborazione Accelerata M** (UNIBO, A.A. 2026/2027) — confronto incrementale tra **CPU Sequenziale (`-O3`)**, **CPU SIMD (AVX2/FMA)** e **GPU CUDA** su dati LiDAR terrestri ad alta risoluzione.

## Dataset
- **Fonte:** USGS DOI `10.5066/P1YT5RK3` (scansioni TLS *Riegl VZ2000i*, parete Sud-Est di El Capitan, risoluzione angolare nativa `0.010°`).
- **Coordinate:** sistema locale non georeferenziato centrato sullo scanner `(0, 0, 0)`, in metri.
- I file grezzi (`.las` / `.zip`) e le Range Image `.bin` generate non sono tracciati in Git (vedi `.gitignore`).

## Struttura del Repository
- `preprocessing/` — ispezione `.las`, ritaglio parete, proiezione sferica nativa (`0.010°`) in Range Image 2D (`.bin`), superfici sintetiche e controlli visivi RGB.
- `common/` — formato binario `.bin`, timer, macro di error checking e validatore numerico rispetto alla baseline CPU.
- `seq/` — Fase 1: baseline CPU sequenziale (`-O3`) per Kernel 1 (analisi locale PCA 3×3) e Kernel 2 (densità stereogramma).
- `simd/` — Fase 2: implementazione CPU SIMD (SoA + AVX2/FMA).
- `cuda_v0_naive/` — Fase 3: prima versione CUDA (AoS). *(Le versioni successive `cuda_v1_soa/`, `cuda_v2_shared/`, ecc. e il Kernel 2 GPU verranno aggiunti incrementalmente.)*
- `notebooks/` — notebook per compilazione, esecuzione e profiling su Google Colab (Tesla T4, `sm_75`).
- `scripts/` — script di benchmark e generazione grafici (speedup, Roofline, scaling).
- `results/` — metriche esportate (CSV) e grafici finali.
- `data_bin/` — cartella locale (ignorata da Git) per i dataset `.bin` generati.

## Dichiarazione Trasparente sull'Uso dell'AI
Registro sintetico delle attività svolte con supporto AI (aggiornato progressivamente):
- **Esplorazione preliminare dati e stereogramma esplorativo:** svolti con supporto AI prima dello sviluppo del codice del progetto.
- **Setup repository e ispezione `.las`:** inizializzazione Git, struttura cartelle, `.gitignore`, `README.md`, script di ispezione `preprocessing/inspect_las.py`.
- **Roadmap tecnica (`docs/roadmap_tecnica.md`):** redatta con supporto AI e sottoposta a revisione critica incrociata con un secondo assistente AI (Claude Code).
