# Revisione di `roadmap_tecnica.md` — correzioni da applicare

Revisione esterna (fatta con un altro assistente AI, da dichiarare nella slide sull'uso dell'AI). La roadmap è allineata con la mail ai docenti e con `GEMINI.md`. Applicare le correzioni della sezione A, integrare i rischi della sezione B nelle fasi indicate e rivedere l'organizzazione secondo la sezione C. Dove un punto è un'ipotesi, va trattato come tale: **le misure decidono**.

---

## A. Errori da correggere

### A1. Normalizzazione dello stereogramma (Kernel 2) — ERRORE
La roadmap dice "disco di raggio √2, poi normalizzato dividendo per √2". Con la formula usata
$X_s = n_x/\sqrt{1-n_z}$, $Y_s = n_y/\sqrt{1-n_z}$ (emisfero inferiore, $n_z \le 0$)
il raggio vale $\sqrt{X_s^2+Y_s^2} = \sqrt{1+n_z}$: 0 per polo verticale ($n_z=-1$), **1** per polo orizzontale ($n_z=0$). Il disco è **già di raggio 1**. Verifica: $\vec n=(1,0,0) \Rightarrow X_s=1$.
**Correzione:** eliminare la divisione per √2. Mappare direttamente $[-1,1]^2$ sulla griglia $G\times G$.

### A2. Linearità sugli spigoli dei diedri — aspettativa sbagliata
Una finestra a cavallo di uno spigolo contiene punti su **due piani** → $\lambda_1,\lambda_2$ grandi, $\lambda_3$ medio → sale la **curvatura** (variazione di superficie), **non** la linearità. La linearità $L=(\lambda_1-\lambda_2)/\lambda_1$ è alta solo per distribuzioni quasi 1D (creste sottili, bordo della zona valida dove sopravvive una striscia di punti).
**Correzione:** in Passo 1.4 non associare la linearità a diedri/fessure/spigoli; nel test sintetico del diedro (Fase 0) attendersi l'aumento della **curvatura**, non della linearità.

### A3. Limite di Shared Memory sulla T4 (Kernel 2, `v1`)
Di default un blocco può usare **48 KB** di shared memory. Oltre serve l'abilitazione esplicita (`cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)`) con shared memory dinamica, e a 64 KB entra un solo blocco per SM.
**Correzione:** con `G=128` e contatori `int32` (= 64 KB) prevedere l'opt-in esplicito e analizzarne l'effetto sull'occupancy, oppure limitare `G` (es. 32, 64, 96). Riportarlo come trade-off misurato.

### A4. Criterio di padding contro i bank conflict (Kernel 1, `v2`)
Con blocchi **16×16** un warp copre **due righe** del tile. Con tile largo `TW = 36` float, la seconda riga è spostata di 36 parole → 4 banchi → 12 banchi sovrapposti → **conflitti a 2 vie**, anche se 36 non è multiplo di 32.
**Correzione:** con blocchi 16×16 serve `TW mod 32 == 16` (es. `TW = 48` con padding), oppure usare blocchi **32×8** (un warp = una riga → nessun conflitto per qualsiasi `TW`). Verificare con `ncu` (*Shared Load Bank Conflicts*) e confrontare le due soluzioni.

### A5. Formulazione dell'inclinazione (Passo 1.4)
$\arccos(n_z)$ non è "l'inclinazione rispetto alla verticale": è l'angolo tra la normale e la verticale, cioè **l'inclinazione della superficie rispetto all'orizzontale** (0° = cengia orizzontale, 90° = parete verticale, >90° = strapiombo). Le etichette placca/verticale/strapiombo restano corrette; correggere solo il nome.

---

## B. Rischi tecnici da integrare nelle fasi

### B1. Autovalori in forma chiusa in FP32 imprecisi sul caso più comune (Passo 1.3, `v3`)
Su una faccia piana vista con finestra quadrata $\lambda_1 \approx \lambda_2$ → $r=\det(B)/2 \approx 1$ → $\arccos$ vicino a 1, dove la sensibilità è enorme. Stima grossolana: errore su $\lambda_3$ confrontabile con $\lambda_3$ stesso (che su roccia poco rugosa è ~$10^{-5}$–$10^{-4}$ m²). La **normale** resta buona (errore ~centesimi di grado, perché dipende dal gap $\lambda_2-\lambda_3$), ma **curvatura e planarità possono diventare rumore**.
**Azione:** dopo aver calcolato $\vec n$, ricavare $\lambda_3 = \vec n^T C \vec n$ (**quoziente di Rayleigh**), molto più preciso. Ipotesi da verificare contro FP64 in `v3`: secondo caso di studio FP32 oltre alla covarianza non centrata.

### B2. Aliasing nella proiezione (Fase 0)
Se l'origine/fase della griglia non è allineata agli angoli reali di campionamento dello scanner, compaiono motivi regolari di collisioni e buchi (righe/colonne).
**Azione:** nella verifica visiva controllare se i pixel vuoti formano pattern regolari. In tal caso stimare il passo reale e l'offset dagli angoli dei dati (istogramma delle differenze angolari) e allineare la griglia.

### B3. Soglia di discontinuità vs superfici oblique (Passo 1.1)
Una cengia vista di taglio ha pixel vicini in 2D ma distanti in 3D anche sulla stessa superficie. $\tau$ proporzionale solo alla distanza dallo scanner rischia di scartarli.
**Azione:** controllare le mappe di validità su zone oblique e aggiungere un piano sintetico molto obliquo rispetto al raggio laser.

### B4. Superfici sintetiche generate in 3D a distanza realistica (Fase 0)
**Azione:** generare piani, placca, strapiombo, diedro e piano obliquo come punti 3D a **~700 m** dall'origine, con rumore di ~5 mm, e farli passare **dalla stessa proiezione** dei dati reali. Così si testano anche il preprocessing e la precisione FP32 su coordinate grandi; generandoli direttamente come range image vicino all'origine questi aspetti restano scoperti.

### B5. Beneficio degli stream dipendente da W (Fase 6)
~25 M pixel × 13 B ≈ 325 MB di H2D → decine di ms su PCIe. Con `W=5` il kernel può durare meno del trasferimento (stream utili); con `W=21` il kernel domina (stream poco utili).
**Azione:** presentare la ripartizione H2D/kernel/D2H **per ogni W** e motivare l'uso (o il non uso) degli stream con questi numeri.

### B6. Kernel 2 per zone (Fase 4b)
La roadmap descrive un istogramma globale unico, ma la decisione è di fare **stereogrammi per zona**.
**Azione:** istogrammi separati `hist[zone][G*G]`; mappare blocchi → zone (tile della range image) così la privatizzazione per blocco coincide con la zona. Con il 92% dei poli in pochi bin la contesa resta anche in shared memory: possibile `v2` con **aggregazione delle atomiche a livello di warp** (`__match_any_sync`), da misurare.

### B7. CPU del portatile e SIMD (Fase 2)
- Ryzen 7 5825U: i tempi dipendono da temperatura e profilo energetico → alimentatore collegato, profilo fisso, misure ripetute, dichiarare le condizioni.
- AVX2 non ha istruzioni per `acos`/`cos`: l'eigensolver resterà probabilmente scalare per lane. Misurarne il peso (come già previsto).

### B8. Ipotesi da formulare come tali (Fase 4, `v1`)
"100% di efficienza di coalescenza" e i guadagni attesi di SoA sono teoria: con AoS la L1 può nascondere parte dell'inefficienza (x, y, z della stessa struct stanno nella stessa linea di cache). Scriverli come ipotesi e lasciare decidere `ncu`.

---

## C. Organizzazione e perimetro

### C1. Divisione del lavoro
La divisione "Traccia A = solo SIMD, Traccia B = solo CUDA" è rischiosa: l'orale del Modulo 2 è su CUDA per entrambi e ogni riga di codice va difesa da entrambi.
**Proposta:** A = SIMD + Kernel 2 CUDA; B = Kernel 1 CUDA; revisione incrociata del codice (ognuno spiega all'altro il proprio).

### C2. Priorità (presentazione da 12–13 minuti)
- **Indispensabile:** Kernel 1 `v0–v2`, Kernel 2 `v0–v1`, SIMD base, Roofline del Kernel 1, ripartizione dei tempi con trasferimenti.
- **Se c'è tempo:** `v3` (branchless, `rsqrtf`, FP32/FP64, Rayleigh), `v4` (coarsening, tuning), stream, confronto sul cluster DISI, aggregazione delle atomiche nel Kernel 2.

### C3. Tempi
"Giorni 1–3" per Fase 0 + Fase 1 è ottimistico: proiezione, sintetici, due kernel sequenziali, eigensolver e validatore sono realisticamente circa una settimana. Ripianificare di conseguenza.
