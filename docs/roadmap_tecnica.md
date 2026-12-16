# Roadmap Tecnica Completa (v3) — Analisi Geometrica 3D di El Capitan

Questa guida descrive **che cosa dobbiamo fare in ogni fase**, **perché lo facciamo** (quale problema risolve e cosa andrebbe storto altrimenti) e **come lo implementiamo e verifichiamo in pratica**, in linea con la proposta **approvata dal prof. Fabio Tosi il 16/12/2026** e con [GEMINI.md](../GEMINI.md). Dove un comportamento prestazionale è atteso, è formulato come **ipotesi**: **le misure decidono**.

> [!NOTE]
> **Chiarimento lessicale rapido:** distinguiamo due concetti con nomi simili:
> - **Matrice di covarianza (3×3):** oggetto *matematico/geometrico* usato nel Kernel 1 per stimare la forma locale della roccia (normale, curvatura, planarità) dentro una finestra di punti 3D.
> - **Coalescenza (memory coalescing):** meccanismo *hardware GPU* con cui i 32 thread di un warp accorpano gli accessi in memoria globale in poche transazioni contigue (ottimizzazione `v1`).

---

## Quadro d'Insieme della Pipeline

```mermaid
flowchart LR
    LAS[".las grezzo<br/>(~59M punti)"] --> P0["Fase 0: Preprocessing Python<br/>Ritaglio parete + Proiezione 0.01°<br/>→ .bin (~25M punti)"]
    P0 --> K1["Kernel 1 (Stencil 2D W×W)<br/>Covarianza centrata + PCA 3×3<br/>→ Normali, Inclinazione, Curvatura, Planarità"]
    K1 --> K2["Kernel 2 (Istogrammi 2D per zona G×G)<br/>Proiezione equiareale di Schmidt<br/>→ Mappa di densità poli (famiglie opzionali)"]
    K1 --> VIS["Fase 8: Mappe geologiche<br/>& Analisi multiscala"]
    K2 --> VIS
```

Ogni implementazione (CPU Seq, CPU SIMD, CUDA Kernel 1 `v0→v5`, CUDA Kernel 2 `v0→v1`) segue sempre lo stesso ciclo:
**Ipotesi basata su misure → Implementazione pulita → Verifica correttezza numerica vs baseline CPU → Profiling (`ncu`/`nsys`) → Interpretazione.**

---

## Fase 0 — Preprocessing, Formato `.bin` e Superfici Sintetiche

### 1. Ritaglio della parete PRIMA della proiezione
- **Cosa facciamo:** leggiamo `ElCapitan_20220504_1800.las` a blocchi (chunk da 2M punti per contenere la RAM) e manteniamo solo i punti con `z > 30 m` e $\sqrt{x^2 + y^2} > 400\text{ m}$.
- **Perché:** dall'ispezione del `.las` risulta che ~58% dei 59M punti sta entro 300 m dallo scanner (prato, alberi, strada). Senza ritaglio, oltre metà della Range Image sarebbe vegetazione inutile che spreca calcolo e sporca lo stereogramma. Con il ritaglio restano **~24,8M punti di parete**.
- **Nota operativa:** il preprocessing si esegue **una sola volta** in Python ed è escluso dal confronto puro tra kernel, ma va **cronometrato e riportato** nella ripartizione dei tempi end-to-end.

### 2. Proiezione sferica nativa in Range Image 2D (una sola risoluzione)
- **Cosa facciamo:** trasformiamo ogni punto 3D $(x, y, z)$ nelle coordinate angolari centrate sullo scanner `(0, 0, 0)`:
  $$\theta = \operatorname{atan2}(y, -x), \qquad \phi = \operatorname{atan2}\!\left(z, \sqrt{x^2 + y^2}\right)$$
  e proiettiamo $(\theta, \phi)$ su una griglia 2D `(H × W)` al passo angolare nativo **`0.010°`** (*Riegl VZ2000i*).
- **Perché centrata su `-X`?** Tutti i punti hanno `X < 0` mentre `Y` attraversa `0`. Con `atan2(y, x)` l'angolo salterebbe da $+180^\circ$ a $-180^\circ$ tagliando la parete a metà; con `atan2(y, -x)` la parete resta continua attorno a $\theta \approx 0^\circ$.
- **Perché UNA sola risoluzione nativa?**
  - Ingrandire oltre `0.010°` non aggiunge informazione: crea solo buchi vuoti o pixel duplicati.
  - Rimpicciolire cambierebbe la scala fisica (in metri) coperta da una finestra $W \times W$, falsando il confronto geometrico.
  - Lo scaling (Fase 7) si fa quindi **solo per ritaglio (crop)** di porzioni crescenti della parete alla risoluzione nativa.
- **Gestione collisioni e pixel vuoti:**
  - Se più punti cadono nella stessa cella `(row, col)`, teniamo il **più vicino allo scanner** ($\min r$, z-buffer).
  - Celle senza punti → `valid[row, col] = 0` e coordinate a `0`.
- **Controllo aliasing della griglia (verifica obbligatoria):**
  - Se l'origine o il passo nominale `0.010°` non sono esattamente allineati alla fase di campionamento reale dello scanner, compaiono **striature regolari (pattern Moiré)** di righe/colonne vuote e doppie collisioni.
  - Nella verifica visiva controlliamo esplicitamente la mappa di validità `valid` e delle collisioni: se emergono pattern regolari, stimiamo passo reale e offset dall'istogramma delle differenze angolari nei dati e riallineiamo la griglia.

### 3. Contratto binario `.bin`
- **File unico su disco:**
  - Header fisso (64 byte, little-endian): magic `"EC3D"`, versione, `H`, `W`, `theta_min`, `phi_min`, `step_rad`, `valid_count`.
  - Array contigui: `float x[H*W]`, `float y[H*W]`, `float z[H*W]`, `uint8 valid[H*W]`, `uint8 rgb[H*W*3]` (`val >> 8` da 16 bit a 8 bit, solo per visualizzazione).
- **Perché unico:** il loader C/CUDA lo dispone in **AoS** per `cuda_v0_naive` o in **SoA** per SIMD e `v1+` senza duplicare file su disco.

### 4. Verifica visiva + Superfici Sintetiche 3D (a ~700 m)
- **Verifica visiva:** rendering PNG RGB della parete ritagliata + mappa di validità/collisioni (controllo assenza terreno, assenza tagli su $\theta$, assenza di aliasing a righe/colonne).
- **Superfici sintetiche generate in 3D e passate dalla stessa proiezione:**
  - **Perché servono:** sulla roccia reale la normale "vera" è ignota; se `seq` ha un bug, `simd` e `cuda` concorderanno sul risultato sbagliato.
  - **Come le generiamo:** come nuvole di punti 3D collocate a distanza realistica (**~700 m** dall'origine, $X \approx -700\text{ m}$), sia in versione **ideale (senza rumore)** per verificare lo zero matematico, sia con **rumore gaussiano ~5 mm** (accuratezza del Riegl VZ2000i), e fatte passare **dalla stessa proiezione sferica** dei dati reali. In questo modo testiamo contemporaneamente il preprocessing e la stabilità FP32 su coordinate grandi!
  - **Geometrie di test:**
    1. **Piano verticale frontale** ($\vec{n} = (1, 0, 0)$, inclinazione $90^\circ$)
    2. **Placca inclinata** (es. $45^\circ$ rispetto all'orizzontale, $n_z > 0$)
    3. **Strapiombo** (es. $120^\circ$ rispetto all'orizzontale, $n_z < 0$)
    4. **Diedro a $90^\circ$** (due piani che si incontrano: lungo lo spigolo ci attendiamo un picco netto della **curvatura** $\sigma$, *non* della linearità)
    5. **Piano fortemente obliquo rispetto al raggio laser** (es. visto di taglio a $70^\circ$–$80^\circ$: verifica che la soglia di discontinuità 3D $\tau$ non scarti erroneamente punti validi sulla stessa superficie!).

---

## Fase 1 — Matematica dei Due Kernel e Baseline CPU Sequenziale (`seq/`, `-O3`)

Scriviamo una baseline C onesta e leggibile per entrambi i kernel, compilata con **`-O3`** (mai `-O0`), validata prima sulle superfici sintetiche (confronto con soluzione esatta) e poi usata come *golden reference* per SIMD e CUDA.

### Kernel 1 — Analisi Geometrica Locale su Finestra $W \times W$

Obiettivo: per ogni pixel valido `c`, stimare la geometria della parete su una finestra $W \times W$ ($W \in \{5, 9, 15, 21\}$, raggio $R = (W-1)/2$).

#### Passo 1.1 — Filtro di validità e discontinuità 3D
- Per ogni vicino `j` nella finestra $W \times W$, lo includiamo solo se `valid[j] == 1` e $\|\vec{p}_j - \vec{p}_c\|^2 \le \tau^2$. Se i vicini validi sono meno di una soglia minima (es. `count < 6`), il pixel di output viene marcato invalido.
- **Perché serve $\tau$:** nella Range Image due pixel possono essere adiacenti in 2D (es. bordo di un tetto sporgente e parete 30 m dietro) pur appartenendo a superfici diverse in 3D.
- **Attenzione alle superfici oblique (rischio da verificare):** una cengia o una parete laterale vista di taglio ha pixel vicini in 2D ma distanti in 3D anche sulla stessa superficie ($\Delta s_{\text{obliquo}} \approx \Delta s / \cos\alpha$). Una soglia $\tau$ basata solo sulla distanza dallo scanner $r_c$ rischia di scartarli. Per questo verificheremo $\tau$ sia sul **piano sintetico obliquo** sia ispezionando le mappe di validità su cenge e settori laterali reali di El Capitan.

#### Passo 1.2 — Matrice di Covarianza 3×3 Centrata (PCA Locale)
- **A cosa serve:** la matrice di covarianza simmetrica 3×3:
  $$C = \frac{1}{n} \sum_{i=1}^{n} (\vec{p}_i - \bar{\vec{p}})(\vec{p}_i - \bar{\vec{p}})^T$$
  descrive la dispersione 3D dei punti nella finestra. Su una faccia piana, i punti si estendono lungo 2 direzioni (il piano della roccia) e quasi zero lungo la terza → **l'autovettore associato all'autovalore minimo $\lambda_3$ è la normale alla parete**. Essendo simmetrica, bastano **6 valori** (`cxx, cxy, cxz, cyy, cyz, czz`).

> [!IMPORTANT]
> **Regola numerica obbligatoria — Perché NON usare la formula non centrata a una passata:**
> Sulla parete $x \approx -700\text{ m}$ mentre gli scarti nella finestra sono $\sim 0.15\text{ m}$. Con $\frac{1}{n}\sum x_i^2 - \bar{x}^2$, si sottraggono due numeri di ordine $\sim 5 \times 10^5$ per ottenere una varianza di $\sim 0.02$: in FP32 (~7 cifre significative) l'errore di arrotondamento ($\sim 0.06$) è **più grande del segnale** (cancellazione catastrofica).

- **Come la calcoliamo (1 passata centrata sul pixel centrale $\vec{p}_c$):**
  Sottraiamo subito il pixel centrale $\vec{d}_i = \vec{p}_i - \vec{p}_c$ (ordine $0.1$–$2\text{ m}$), accumuliamo $\vec{s} = \sum \vec{d}_i$ e $S = \sum \vec{d}_i \vec{d}_i^T$, poi applichiamo la correzione esatta al baricentro:
  $$\bar{\vec{d}} = \frac{\vec{s}}{n}, \qquad C = \frac{1}{n} S - \bar{\vec{d}}\,\bar{\vec{d}}^T$$
  Sia $\vec{d}_i$ sia $\bar{\vec{d}}$ sono piccoli → nessuna cancellazione catastrofica e **un solo passaggio** sulla finestra.

#### Passo 1.3 — Autovalori ($\lambda_1 \ge \lambda_2 \ge \lambda_3$), Quoziente di Rayleigh e Normale $\vec{n}$
- **Forma chiusa analitica (Smith/Cardano trigonometrico):** a differenza di algoritmi iterativi (es. Jacobi), esegue un numero fisso e deterministico di operazioni senza loop a convergenza variabile (niente warp divergence):
  1. $q = (c_{xx} + c_{yy} + c_{zz}) / 3$.
  2. $p = \sqrt{\frac{1}{6}\big((c_{xx}-q)^2 + (c_{yy}-q)^2 + (c_{zz}-q)^2 + 2(c_{xy}^2 + c_{xz}^2 + c_{yz}^2)\big)}$, e $B = (C - qI)/p$.
  3. $r = \operatorname{clamp}(\det(B)/2,\; -1,\; 1)$, $\phi = \frac{1}{3}\arccos(r) \in [0, \pi/3]$.
  4. Autovalori ordinati:
     $$\lambda_1 = q + 2p\cos(\phi), \qquad \lambda_3 = q + 2p\cos\!\left(\phi + \frac{2\pi}{3}\right), \qquad \lambda_2 = 3q - \lambda_1 - \lambda_3$$
  5. **Normale $\vec{n}$ (autovettore di $\lambda_3$):** calcoliamo i 3 prodotti vettoriali tra le coppie di righe di $(C - \lambda_3 I)$, scegliamo quello di **norma massima** (evita instabilità quando due righe sono quasi parallele) e normalizziamo.
  6. **Ricalcolo di $\lambda_3$ tramite Quoziente di Rayleigh:**
     $$\lambda_3^{\text{Rayleigh}} = \vec{n}^T C \vec{n}$$
     **Perché serve in FP32:** su una faccia piana con finestra quadrata ($\lambda_1 \approx \lambda_2 \gg \lambda_3 \approx 10^{-5}\text{--}10^{-4}\text{ m}^2$), $B$ ha autovalori vicini a $(+1, +1, -2)$ quindi $r = \det(B)/2 \approx -1$. Vicino a $r=-1$, $\arccos$ perde precisione su $\lambda_1, \lambda_2$, mentre $\lambda_3 = q + 2p\cos(\phi + 2\pi/3) \approx q - 2p$ soffre di **cancellazione numerica** tra due termini quasi uguali (potendo diventare rumoroso o perfino leggermente negativo in FP32). Poiché la normale $\vec{n}$ resta comunque molto precisa (dipende dal gap $\lambda_2 - \lambda_3$), ricalcolare $\lambda_3 = \vec{n}^T C \vec{n}$ costa solo ~12 FLOP, garantisce $\lambda_3 \ge 0$ e stabilizza curvatura e planarità. *(Ipotesi da verificare quantitativamente contro FP64!)*
  7. **Orientamento verso lo scanner `(0,0,0)`:** imponiamo $\vec{n} \cdot (-\vec{p}_c) > 0$; se negativo, invertiamo $\vec{n} \leftarrow -\vec{n}$.

#### Passo 1.4 — Feature Geometriche Estratte
Con $\lambda_1 \ge \lambda_2 \ge \lambda_3 \ge 0$ e $\vec{n} = (n_x, n_y, n_z)$ orientata verso lo scanner:
- **Inclinazione della superficie rispetto all'orizzontale:** $\alpha = \arccos(n_z) \in [0^\circ, 180^\circ]$ (angolo tra la normale $\vec{n}$ e l'asse verticale `+Z`):
  - $n_z > 0$ ($\alpha < 90^\circ$): **placca / cengia appoggiata** ($0^\circ$ = piano orizzontale)
  - $n_z \approx 0$ ($\alpha \approx 90^\circ$): **parete verticale**
  - $n_z < 0$ ($\alpha > 90^\circ$): **strapiombo / tetto**
- **Curvatura (variazione di superficie):** $\sigma = \dfrac{\lambda_3}{\lambda_1 + \lambda_2 + \lambda_3} \in [0, 1/3]$. Vicino a $0$ su piani lisci; **sale nettamente sugli spigoli dei diedri**, cambi di pendenza e rugosità (es. su un diedro simmetrico a $90^\circ$ visto frontalmente vale $\sigma = 1/9 \approx 0.11$).
- **Planarità:** $P = \dfrac{\lambda_2 - \lambda_3}{\lambda_1} \in [0, 1]$. Alta su facce piane di roccia; usata come filtro per il Kernel 2.
- **Linearità:** $L = \dfrac{\lambda_1 - \lambda_2}{\lambda_1} \in [0, 1]$. Alta **solo per distribuzioni quasi 1D** (creste sottili, bordi di zona valida dove sopravvive una striscia stretta di punti) — *non* sugli spigoli di diedri simmetrici, dove $\lambda_1 \approx \lambda_2 \implies L \approx 0$.
- **Analisi multiscala:** confronto tra finestra piccola (`W=5`, ~0,6–0,8 m) e grande (`W=21`, ~2,5–3,5 m) per separare macro-inclinazione di un tratto di parete dai micro-rilievi. *(Dichiarare in presentazione che la scala fisica varia con distanza e obliquità.)*

---

### Kernel 2 — Mappa di Densità sullo Stereogramma di Schmidt (per Zone)

- **A cosa serve:** aggregare i milioni di normali **planari** (filtrate dal Kernel 1) in una mappa di densità 2D per individuare le famiglie di fratture della parete.
- **Proiezione equiareale (emisfero inferiore, raggio 1):**
  1. Per le famiglie di piani/giunti non orientati, portiamo ogni normale nell'**emisfero inferiore** ($n_z \le 0$): se $n_z > 0$, invertiamo $\vec{n} \leftarrow -\vec{n}$. *(Distinzione esplicita rispetto all'analisi placche/strapiombi del Kernel 1, che invece usa la normale orientata verso lo scanner.)*
  2. Proiettiamo sul disco unitario:
     $$X_s = \frac{n_x}{\sqrt{1 - n_z}}, \qquad Y_s = \frac{n_y}{\sqrt{1 - n_z}}$$
     Verifica del raggio: $X_s^2 + Y_s^2 = \dfrac{1 - n_z^2}{1 - n_z} = 1 + n_z \in [0, 1]$ ($0$ per polo verticale $n_z=-1$, **$1$** per polo orizzontale $n_z=0$). Il disco ha **già raggio 1**: mappiamo direttamente $[-1, 1]^2$ sugli indici interi `[0, G-1] × [0, G-1]` della griglia $G \times G$.
  3. **Stereogrammi per zona (`hist[zone][G * G]`):** poiché una famiglia subverticale parallela alla parete raccoglie fino al 92% dei punti in certe fasce e oscura il resto, suddividiamo la parete in **zone** (es. fasce o tile spaziali) accumulando istogrammi separati `hist[zone][G*G]` (più l'eventuale filtro della famiglia dominante).
  4. Al termine dell'istogramma, applichiamo una lisciatura 2D (es. filtro gaussiano su $G \times G$) per isolare i picchi.
- **Vincolo di etichettatura:** assi sempre etichettati nel sistema locale dello scanner **`-X, +Y, +Z`**, mai `N/E/S/W`.

---

## Fase 2 — CPU SIMD (Modulo 1 — `simd/`)

- **Cos'è e a cosa serve:** sulle nostre CPU locali (**PC fisso AMD Ryzen 5 9600X** con AVX2 + FMA + AVX-512, oppure **portatile AMD Ryzen 7 5825U** con AVX2 + FMA) un registro `YMM` (AVX2) contiene **8 `float` contemporanei** (256 bit). Con `_mm256_fmadd_ps` eseguiamo 8 moltiplicazioni + 8 somme in una sola istruzione. *(Eventuale estensione AVX-512 sul 9600X solo se coerente con la CPU scelta per tutti i benchmark CPU.)*
- **Layout SoA:** passiamo da AoS a **SoA** (`X[]`, `Y[]`, `Z[]`, `valid[]`) per caricare 8 pixel adiacenti sulla stessa riga con una sola `_mm256_loadu_ps`.
- **Strategia di vettorizzazione del Kernel 1:**
  - Vettorizziamo il **doppio ciclo $O(W^2)$ sulla finestra** (8 pixel contigui per iterazione, uno per lane), usando confronti e maschere AVX2 (`_mm256_cmp_ps`, `_mm256_and_ps`) senza `if` per validità e distanza 3D, e `_mm256_fmadd_ps` per accumulare le 6 componenti della covarianza.
  - Poiché **AVX2 non dispone di istruzioni hardware per `acos`/`cos`**, l'eigensolver analitico a fine finestra resta **scalare per lane** (su ciascuno degli 8 pixel). Misureremo con profiling CPU quanto pesa l'eigensolver al variare di $W$ (ci aspettiamo che incida a `W=5` e diventi marginale a `W=21`).
- **Rigore sperimentale:** scegliere **una sola macchina** per tutta la batteria CPU (`seq -O3` e `simd -O3 -mavx2 -mfma`, mai mescolare fisso e portatile; sul portatile usare alimentatore collegato e profilo energetico fisso; sul fisso il 9600X garantisce frequenze più stabili), eseguire warm-up iniziale, più ripetizioni (riportando mediana e variabilità) e verificare cosa auto-vettorizza già GCC (`-fopt-info-vec`).

---

## Fase 3 — CUDA Naïve (`cuda_v0_naive/`, AoS)

- **Obiettivo:** primo kernel GPU funzionante, validato contro `seq -O3` (su sintetici e dati reali), e profilato in modo completo su **Nsight Compute (`ncu --set full`)** su **Tesla T4 (`-arch=sm_75`)** per individuare i colli di bottiglia *reali*.
- **Struttura:** 1 thread = 1 pixel, blocchi 2D (es. `16×16`), dati in memoria globale in **AoS** (`Point { float x, y, z; uint8_t valid; }`), accessi diretti in memoria globale con `if` su bordi, validità e distanza 3D.
- **Metriche chiave da leggere su `ncu`:** durata kernel, Compute vs Memory Throughput %, *Global Load Sectors / Request*, *Warp Stall Reasons* (es. `Long Scoreboard`), registri per thread e occupancy raggiunta.

---

## Fase 4 — Ottimizzazioni Incrementali CUDA del Kernel 1 (`v1 → v5`)

Una sola modifica misurabile per volta; nessuna ottimizzazione viene data per scontata finché `ncu` non la conferma.

### `v1` — Passaggio AoS → SoA (Ipotesi su Coalescenza)
- **Ipotesi da verificare:** in AoS (16 B/pixel), 32 thread di un warp che accedono a `pts[col].x` coprono 512 byte invece di 128 byte, potenzialmente sprecando banda. In **SoA** (`X[], Y[], Z[], valid[]`), `X[col..col+31]` occupa esattamente 128 byte contigui (4 settori da 32 B).
- **Cautela (le misure decidono):** quando il thread legge tutti e 4 i campi `x, y, z, valid` dello stesso punto, la cache L1 può comunque riutilizzare i dati già caricati nella stessa cache line, riducendo lo svantaggio reale dell'AoS. Verificheremo su `ncu` l'effettiva variazione di *Global Load Sectors / Request*, L1 hit rate e durata.

### `v2` — Shared Memory Tiling 2D con Halo + Bank Conflict (`16×16` vs `32×8`)
- **Ipotesi:** in uno stencil $W \times W$ (es. `W=15`, 225 vicini), pixel adiacenti condividono oltre il 90% della finestra. Caricando cooperativamente un tile `(By + 2R) × (Bx + 2R)` in Shared Memory (in formato **SoA**: `sh_x`, `sh_y`, `sh_z`, `sh_valid`), riduciamo il traffico verso L1/L2/DRAM.
- **Analisi corretta dei Bank Conflict:**
  - Con blocchi **`16×16`**, ogni warp copre **2 righe** consecutive del tile (lane `0..15` su riga `r`, lane `16..31` su riga `r+1`). Le due righe cadono su banchi disgiunti (0 conflitti) **solo se la larghezza `TW` del tile soddisfa `TW % 32 == 16`**! Ad esempio con `W=21` ($R=10$), `TW = 36` causa conflitti a 2 vie su 12 banchi (`36 % 32 = 4`), richiedendo padding a **`TW = 48`** (`36×48 = 1728` float/array).
  - Con blocchi **`32×8`**, ogni warp copre **1 singola riga** di 32 pixel contigui → **zero bank conflict per qualsiasi `TW`** senza padding! Inoltre per `W=21` il tile è `52×28 = 1456` float/array, consumando perfino *meno* shared memory di `16×16` paddato.
- **Verifica su `ncu`:** confrontiamo `v1` (cache L1), `v2` `16×16` (senza e con padding `TW % 32 == 16`) e `v2` `32×8` misurando *Shared Load Bank Conflicts*, occupancy (attenzione allo spazio shared memory a `W=21`) e durata.

### `v3` — Precisione Numerica (FP32 vs FP64, Covarianza, Rayleigh) e Flusso/Aritmetica
- **Studio numerico FP32 vs FP64 (prioritario, facile da implementare con `template<typename Real>`):**
  1. **Covarianza non centrata vs centrata in FP32 vs FP64:** dimostrazione quantitativa della cancellazione catastrofica (errore angolare sulle normali) e conferma che la covarianza centrata in FP32 è accurata quanto l'FP64.
  2. **Autovalore $\lambda_3$ analitico vs Quoziente di Rayleigh ($\vec{n}^T C \vec{n}$) in FP32 vs FP64:** verifica dell'errore su curvatura $\sigma$ e planarità $P$ sulle superfici piane.
  3. **Impatto prestazioni FP64 sulla T4 (`sm_75`):** il throughput FP64 è **1/32** dell'FP32 (ottimo contrasto eventuale con A100 dove è **1/2**).
- **Ottimizzazioni flusso e aritmetica (estensione):** maschere branchless vs `if` interno su bordi/discontinuità (verifica *Branch Efficiency*), `rsqrtf()`, `#pragma unroll`, parametri in constant memory.

### `v4` — Occupancy, Resource Tuning e Thread Coarsening *(estensione se c'è tempo)*
- Tuning di `blockDim` e registri (`--ptxas-options=-v` / `__launch_bounds__`), e test di **thread coarsening** (2 o 4 pixel/thread per ridurre il rapporto halo/pixel utili), mantenendo sempre la covarianza centrata.

### `v5` — Confronto Algoritmico (richiesta del prof. Tosi): Stencil Diretto $O(W^2)$ vs Separabile $O(W)$ e/o Immagini Integrali (SAT) $O(1)$
- **Motivazione:** nello stencil diretto ogni pixel esegue $O(W^2)$ iterazioni ($25, 81, 225, 441$ per $W \in \{5, 9, 15, 21\}$). Esprimendo la covarianza tramite 10 somme di finestra (`n`, `Σx, Σy, Σz`, `Σxx, Σxy, Σxz, Σyy, Σyz, Σzz`), il calcolo diventa:
  - **Separabile (`1×W` + `W×1`):** $O(W)$ operazioni per pixel ($10, 18, 30, 42$), con scrittura/lettura in memoria globale di un buffer intermedio a 10 canali tra le due passate (shared memory 1D con halo lungo righe e poi colonne).
  - **Immagini Integrali / Summed Area Tables (SAT):** prefix sum 2D (scan per righe + scan per colonne sui 10 canali) seguita da **4 lookup per finestra → $O(1)$ per pixel** indipendentemente da $W$ (a fronte del costo fisso della prefix sum e di un'impronta in memoria di 10 canali).
- **Due vincoli tecnici fondamentali da misurare e discutere all'orale:**
  1. **Differenza semantica (soglia di discontinuità 3D):** il filtro $\|\vec{p}_j - \vec{p}_c\| \le \tau$ dipende dal pixel centrale $\vec{p}_c$, quindi **non è separabile né esprimibile via SAT**. Separabile e SAT sommano tutti i pixel **validi** nella finestra (solo maschera `valid ∈ {0, 1}`). Oltre al confronto di speedup su $W \in \{5, 9, 15, 21\}$, confronteremo anche la **differenza geometrica** (errore angolare/curvatura rispetto allo stencil diretto con soglia $\tau$): ci attendiamo coincidenza sulle zone continue e discrepanze concentrate sui salti di profondità / bordi di occlusione.
  2. **Stabilità numerica e trade-off FP64 su T4:** la formula $\text{Cov} = \frac{1}{n}\sum p_i p_i^T - \bar{p}\bar{p}^T$ su coordinate grezze (~700 m) in FP32 subisce cancellazione catastrofica (e nelle SAT le somme cumulative arrivano a ~$10^{12}$). È quindi obbligatorio **traslare prima le coordinate rispetto a un'origine locale della parete** (es. baricentro globale) e usare **accumulatori FP64** (obbligatorio su SAT; sul separabile misureremo sia FP32 traslato sia FP64 contro il baseline centrato). Sulla T4 (`sm_75`, dove FP64 = 1/32 FP32) emerge un trade-off reale tra complessità asintotica ($O(1)$ / $O(W)$ vs $O(W^2)$), traffico di memoria dei 10 canali e costo FP64 (confrontabile eventualmente su A100 dove FP64 = 1/2 FP32).

---

## Fase 4b — Kernel 2: Densità sullo Stereogramma per Zone (`v0` → `v1`)

Kernel su interi con operazioni atomiche (non si applica il Roofline FLOP/s; validazione **esatta, errore = 0** contro la CPU).

- **`v0` — `atomicAdd` in Memoria Globale:** ogni thread valido e planare determina la propria zona della parete, proietta $(X_s, Y_s)$ sul bin `(gx, gy)` e aggiorna `atomicAdd(&hist[zone][gy * G + gx], 1)` in globale. Data la famiglia dominante (fino al 92% dei punti in pochi bin), ci attendiamo forte **contesa sulle atomiche**.
- **`v1` — Privatizzazione in Shared Memory per Zona:**
  - Mappiamo i blocchi CUDA direttamente sulle **zone** della Range Image, così ogni blocco privatizza un solo istogramma `sh_hist[G * G]` in Shared Memory e al termine fonde i bin non nulli in `hist[zone]` globale.
  - **Vincolo hardware T4 (`sm_75`):** il limite di Shared Memory statica per blocco è **48 KB**. Con contatori `int32`:
    - `G = 32` → 4 KB; `G = 64` → 16 KB; `G = 96` → 36 KB (tutti entro 48 KB statici).
    - `G = 128` → **64 KB**: richiede Shared Memory **dinamica** (`extern __shared__`) + opt-in esplicito con `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536)`, e permette al massimo **1 blocco per SM** (penalizzando flessibilità di scheduling/barriere). Studieremo questo trade-off al variare di `G`.
- **`v2` (opzionale, se c'è tempo) — Aggregazione a livello di warp (`__match_any_sync`):** se il 92% dei poli concentra la contesa anche dentro la Shared Memory, aggregare i voti identici nel warp prima dell'`atomicAdd` in shared memory può ridurre ulteriormente i conflitti. Da verificare con misure.

---

## Fase 5 — Roofline Model (Kernel 1)

- Analisi su **Nsight Compute** (riferita ai limiti reali della **Tesla T4**: banda DRAM ~320 GB/s, picco FP32 ~8.1 TFLOP/s, Ridge Point ~25.3 FLOP/Byte):
  1. Traiettoria **`v0 → v5`** a $W$ fissato (verifica aumento prestazioni, riduzione byte DRAM e cambio di regime con separabile/SAT).
  2. Traiettoria al variare di **$W \in \{5, 9, 15, 21\}$** (verifica dell'ipotesi di transizione **memory-bound → compute-bound** al crescere dell'intensità aritmetica).

---

## Fase 6 — Livello Applicazione: Trasferimenti, Pinned Memory e CUDA Stream

- **Ripartizione esplicita per ogni `W`:** misuriamo sempre separatamente `Preprocessing` (offline), `H2D` (~325 MB per ~25M pixel × 13 B), `Kernel 1`, `Kernel 2`, `D2H`, riportando sia speedup **solo kernel** sia **end-to-end**.
- **Memoria Pinned (`cudaMallocHost`):** misura del guadagno reale su banda PCIe evitando la doppia copia del driver.
- **CUDA Stream (fasce orizzontali con overlap di $R$ righe sull'halo) *(estensione)*:**
  - L'overlap calcolo/trasferimento nasconde al massimo $\min(T_{\text{transfer}}, T_{\text{kernel}})$. Ci aspettiamo quindi che il massimo guadagno percentuale si abbia quando $T_{\text{transfer}} \approx T_{\text{kernel}}$ (probabilmente a $W$ intermedio), mentre a $W$ molto piccolo domina il PCIe (salvo overlap `H2D`/`D2H` tra i copy engine) e a $W$ molto grande domina il kernel.
  - Verifichiamo su **Nsight Systems (`nsys`)** i tempi per ogni $W$ e motiviamo l'utilità (o l'inutilità) degli stream direttamente sui numeri misurati.

---

## Fase 7 — Scaling Dataset e Parametri + Crossover Point

- **Scaling solo per ritaglio (crop)** alla risoluzione nativa `0.010°`: es. ~250K, 1M, 5M, 12M, ~25M pixel validi, testati su $W \in \{5, 9, 15, 21\}$.
- Confronto omogeneo tra **CPU Seq `-O3`**, **CPU SIMD** (entrambi sulla stessa CPU locale dichiarata, es. Ryzen 5 9600X del PC fisso oppure Ryzen 7 5825U del portatile — *mai mescolare CPU diverse*) e **GPU CUDA** (Colab T4 o cluster HPC DISI — *mai mescolare GPU diverse nello stesso grafico!*) per individuare **soglia di saturazione GPU** e **crossover point** (solo kernel ed end-to-end).

---

## Fase 8 — Output Geologici, Multiscala e Stereogramma di Schmidt

Figure chiare e verificabili per la presentazione (12–13 minuti, ~15 slide):
1. **Range Image RGB** della parete ritagliata + verifica qualità (no terreno, no aliasing).
2. **Mappa di inclinazione** rispetto all'orizzontale (placche $n_z > 0$, verticale $n_z \approx 0$, strapiombi $n_z < 0$ su normale orientata verso lo scanner).
3. **Mappe di curvatura ($\sigma$) e planarità ($P$)** (diedri/spigoli vs facce piane).
4. **Confronto multiscala (`W=5` vs `W=21`)**: differenza angolare locale vs macro-tratto di parete.
5. **Stereogrammi equiarea di Schmidt per zona** (calcolati dal Kernel 2 sui punti planari, assi **`-X, +Y, +Z`**), mostrando famiglia dominante e famiglie secondarie.

---

## Priorità, Divisione in Coppia e Tempi Realistici

### 1. Perimetro e Priorità (vincolo presentazione 12–13 min / ~15 slide)
- **Nucleo indispensabile (da chiudere per primo, solido al 100%):**
  - Fase 0 (preprocessing + check aliasing + superfici sintetiche 3D a 700 m) e Fase 1 (baseline C `-O3` per entrambi i kernel + validatore).
  - Fase 2: CPU SIMD (`AVX2/FMA` sul loop covarianza + rigore misure CPU).
  - Fase 3–4: Kernel 1 CUDA **`v0 → v2`** (`AoS → SoA → Shared Memory 16×16/32×8`) + **studio numerico FP32 vs FP64** (covarianza centrata vs non centrata + quoziente di Rayleigh) + **`v5` confronto algoritmico richiesto dal docente** (stencil diretto $O(W^2)$ vs separabile $O(W)$ e/o immagini integrali SAT $O(1)$ su $W \in \{5, 9, 15, 21\}$, con analisi numerica e geometrica sui bordi).
  - Fase 4b: Kernel 2 CUDA **`v0 → v1`** (atomiche globali → privatizzazione shared memory per zone, analisi al variare di `G`) fino alla **mappa di densità sullo stereogramma**.
  - Fase 5–7–8: Roofline del Kernel 1, ripartizione tempi con trasferimenti (`H2D/Kernel/D2H` + pinned) per ogni `W`, scaling per crop & crossover point, mappe geologiche + stereogrammi per zona.
- **Estensioni (solo se il nucleo sopra è già validato e profilato):**
  - Individuazione automatica delle **famiglie di fratture** (clustering / estrazione picchi sullo stereogramma — esplicitamente non obbligatoria per il prof. Tosi).
  - Kernel 1 `v3` completo (branchless, `rsqrtf`) e `v4` (thread coarsening / tuning).
  - CUDA Stream multi-fascia con halo su `nsys`.
  - Kernel 2 `v2` con aggregazione warp (`__match_any_sync`).
  - Confronto architetturale sul cluster DISI (es. T4 vs A100 su FP32/FP64, particolarmente interessante per `v5` separabile/SAT).

### 2. Divisione del Lavoro in Coppia (sicura per l'orale di entrambi i moduli)
Evitiamo la divisione "uno solo SIMD, uno solo CUDA" (entrambi devono difendere codice CUDA e metriche di profiling all'orale):
- **Insieme (Settimana 1):** Fase 0 (preprocessing, controllo aliasing, superfici sintetiche 3D) + Fase 1 (baseline C `-O3` per entrambi i kernel + validatore).
- **In parallelo (Settimane 2–3):**
  - **Persona A:** Modulo 1 **CPU SIMD** (`simd/`) + **Kernel 2 CUDA** (`v0 → v1` per zone + profiling).
  - **Persona B:** **Kernel 1 CUDA** (`v0 → v2` + esperimento FP32/FP64/Rayleigh + **`v5` separabile/SAT** + Roofline).
  - **Revisione incrociata obbligatoria:** prima di congelare i risultati, ognuno legge e si fa spiegare riga per riga il codice e i report `ncu` dell'altro.
- **Insieme (Settimana 4):** Scaling per crop, ripartizione trasferimenti/pinned (ed eventuali estensioni), visualizzazioni Fase 8, sintesi slide (~15 slide) e prova tempi (12–13 min).
