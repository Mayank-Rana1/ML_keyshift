# KeyShift

Client-side spatial keyboard-drift and typing corrector for English and Romanized Hinglish.

KeyShift recovers fast, eyes-closed typing, whole-hand and single-hand shifts up to two keys in either direction, 360-degree circular key slips, finger-order reversals, accidental spacebar splits and merges, and pitch drift when switching physical keyboards. The full bilingual model bundle is ~12.7 MB and runs offline inside a browser Web Worker (`onnxruntime-web`) or locally on CPU with zero PyTorch dependency.

Live demo (after enabling GitHub Pages): `https://Mayank-Rana1.github.io/keyshift/`

---

## Why KeyShift Uses a Two-Stage Hybrid Architecture

Training a small end-to-end character Seq2Seq model (<5M parameters) from scratch forces one compact network to memorize physical QWERTY geometry, word spellings, and conversational grammar simultaneously. Under heavy multi-word corruption (60–85% of words mistyped in one line), small character models lose alignment, while large byte-level pretrained models (`ByT5-Small`, ~300 MB INT8) are too heavy for static browser deployment.

KeyShift separates physical motor geometry from conversational language modeling:

```text
Raw Input
   |
   v
[Shift-Safe Tokenizer]  (preserves outer punctuation & casing; retains shift spillovers like p;ease, ,e)
   |
   v
[Stage 1: 2D Circular Spatial Channel + Streaming Beam-Viterbi]
   |-- 360-deg Ring-1 (r <= 1.35) & Ring-2 (r <= 2.32) on staggered QWERTY coordinates
   |-- 11-state 2D hand-shift disk (both / left / right, up to +-2 keys) with HMM transition costs
   |-- Frequency-guided Radial Spatial Trie + split/merge lattice edges ('under stand', 'thebfile')
   |-- Streaming 8-word chunks + 3-word right lookahead -> Top-12 candidate clauses
   |
   v
[Confidence Gate]  (skips Stage 2 when Stage-1 #1 leads #2 by > 6.5 points)
   |
   v
[Stage 2: 4-Layer BPE Causal Transformer (INT8 ONNX, ~4.5 MB)]
   |-- Custom 8,192-subword English + Hinglish BPE tokenizer (no <UNK> blindness on Hinglish)
   |-- Single parallel forward pass over top hypotheses
   |-- Convex score blend: 0.35 * LM_tri + 0.65 * LM_bpe - ChannelPenalty
   |
   v
Formatted Output
```

---

## Core Technical Components

| Component | Artifact | Footprint | Role |
| :--- | :--- | :--- | :--- |
| **2D Circular Keyboard Geometry** | `engine-worker.js` / `run_local.py` | Pure math | Models physical ANSI row stagger (`0.0, 0.5, 0.75, 1.25` key-widths) and configurable horizontal pitch (`0.92` compact laptop, `1.00` standard, `1.08` wide mechanical). |
| **Stage-1 Pruned Trigram LM + Vocab** | `model/lm_pack.json.gz` | ~6–8 MB | 55k-word bilingual frequency table + pruned bigrams/trigrams trained on conversational English and Hinglish dialogues. |
| **Stage-2 BPE Subword Tokenizer** | `model/bpe_tokenizer.json` | ~220 KB | 8,192-subword BPE vocabulary covering both English and Romanized Hinglish inflections. |
| **Stage-2 Causal Transformer Reranker** | `model/reranker_bpe_int8.onnx` | ~4.5 MB | 4-layer Pre-LN Transformer (`d_model=192`, 6 heads, ~2.95M params) with sequence log-probability fused inside the ONNX graph and dynamically quantized to INT8. |

### Key Guardrails & Optimizations

- **Frequency-guided Trie pruning:** Prunes active Radial Trie frontiers by `spatial_cost - 0.085 * log(max_subtree_freq)` so rare vocabulary entries cannot evict common conversational words during heavy drift.
- **Clean-word inertia & fast path:** Valid words take a tight Ring-1 fast path with an edit barrier so intentional words (`weight`, `view`, `late`, `so`) and SMS Hinglish shorthand (`nhi`, `ye`, `hua`, `thik`) are preserved rather than over-corrected.
- **Strict shrinkage & merge bounds:** Prevents multi-letter words from collapsing into 1-letter fillers (`Huu -> I`), limits short-word reversals to exact character length (`uoy -> you`), and blocks single-character fuzzy merges.
- **Terminal-punctuation-aware end scoring:** Applies `</s>` end-of-sentence probability only when the input actually terminates with `.`, `!`, or `?`, keeping unfinished live typing intact.
- **Static GitHub Pages WASM compatibility:** Runs in a dedicated Web Worker with `ort.env.wasm.numThreads = 1` and `proxy = false` so no `COOP`/`COEP` headers or `SharedArrayBuffer` support are required.

---

## Measured Benchmarks (v3.2 Bundle, Cold Cache)

Measured cold-cache (empty candidate cache) on the exported ~12.65 MB English + Hinglish bundle using the zero-PyTorch Python CPU runtime:

| Raw Input | Corrected Output | Cold CPU Latency |
| :--- | :--- | ---: |
| `nide o ea teiing to dsy how arw you` | `nice i was trying to say how are you` | 43.2 ms |
| `Huu gor ste upy t wil tslk to uoy late` | `Hi how are you i will talk to you late` | 55.7 ms |
| `Hello, p;ease send ,e thebfile when you arw free!` | `Hello, please send me the file when you are free!` | 36.2 ms |
| `alao i eant the words to be seeing like a surrounding like may be in a circle` | `also i want the words to be seeing like a surrounding like maybe in a circle` | 51.6 ms |
| `bjsi kus ksr rsjs jsi aaj sham ko milte hain` | `bhai kya kar raha hai aaj sham ko milte hain` | 37.2 ms |
| `msin tjeek huu tum btsao gjar psr sab thik hsi` | `main theek hu tum batao ghar par sab thik hai` | 52.0 ms |
| `so for that i will send you the full view also weight` | `so for that i will send you the full view also weight` | 26.6 ms |

*(Warm-cache queries on repeated vocabulary typically run under 10 ms on desktop CPU. Browser WASM latency depends on device CPU and first-call WASM compilation.)*

---

## Training Data

Trained on balanced conversational corpora rather than formal news or fiction:
- **English dialogues:** `roskoN/dailydialog`, `Estwld/empathetic_dialogues_llm`
- **Romanized Hinglish conversations:** `Abhishekcr448/Hinglish-Everyday-Conversations-1M`, `hbpkillerX/hinglish-saathi-diverse`, `Sujalvc/hinglish-instruct-dataset`
- **Optional personalization:** `training/train_colab.ipynb` accepts an optional plain `.txt` upload of personal chat messages (weighted 3x) to adapt phrasing and shorthand.

---

## Repository Structure

```text
keyshift/
├── index.html                  # Production web showcase & interactive workspace
├── styles.css                  # Responsive neutral utility stylesheet
├── app.js                      # Workspace controller, side-by-side & in-place modes, QWERTY visualizer
├── engine-worker.js            # Web Worker runtime (Radial Trie, Beam-Viterbi, BPE, onnxruntime-web)
├── model/
│   ├── README.md               # Instructions for placing the 3 exported model files
│   ├── lm_pack.json.gz         # (Add from your model_bundle_v32.zip)
│   ├── bpe_tokenizer.json      # (Add from your model_bundle_v32.zip)
│   └── reranker_bpe_int8.onnx  # (Add from your model_bundle_v32.zip)
├── python/
│   └── run_local.py            # Standalone zero-PyTorch Python CLI runtime
├── training/
│   └── train_colab.ipynb       # End-to-end Google Colab training & export notebook (T4 GPU)
├── .nojekyll                   # Disables Jekyll processing on GitHub Pages
├── .gitignore
├── LICENSE                     # MIT License
└── README.md
```

---

## Quick Start: Deploy on GitHub Pages

1. **Add your trained model files:**
   Extract `model_bundle_v32.zip` (generated from Colab) and copy these three files into `model/`:
   - `model/lm_pack.json.gz`
   - `model/bpe_tokenizer.json`
   - `model/reranker_bpe_int8.onnx`

   Commit them directly as normal Git blobs (~12.7 MB total, well under GitHub's 100 MB per-file limit). Do **not** track them with Git LFS, as GitHub Pages serves LFS pointer text rather than binary assets.

2. **Push to GitHub:**

   ```bash
   cd keyshift
   git init
   git add .
   git commit -m "Initial KeyShift release with web showcase and model bundle"
   git branch -M main
   git remote add origin https://github.com/Mayank-Rana1/keyshift.git
   git push -u origin main
   ```

3. **Enable GitHub Pages:**
   - Open your repository on GitHub -> **Settings** -> **Pages**.
   - Under **Build and deployment**, set **Source** to **Deploy from a branch**.
   - Choose branch **`main`** and folder **`/ (root)`**, then click **Save**.
   - Your site will be live at `https://Mayank-Rana1.github.io/keyshift/`.

---

## Running Locally

### Web Application

Serve the repository over HTTP (browsers block Web Workers and `fetch()` over `file://`):

```bash
python -m http.server 8000
```

Open `http://localhost:8000` in Chrome, Edge, or Firefox.

### Python CLI (Zero PyTorch)

```bash
pip install onnxruntime tokenizers numpy
python python/run_local.py
```

Single-line mode:

```bash
python python/run_local.py --text "bjsi kus ksr rsjs jsi aaj sham ko milte hain"
```

---

## Scope & Known Limitations

- **Motor errors only:** Valid homophones or deliberate word choices (such as `weight` vs `wait`, or `late` vs `later`) are intentionally left alone to avoid false edits on clean typing.
- **Severe multi-key leaps on short words:** When a letter lands more than two keys away and another valid word lies much closer physically (for example `hadh` -> `had` vs `have`), the physical channel favors the closer candidate.
- **Layout assumption:** Default coordinates assume physical ANSI QWERTY; horizontal pitch can be adjusted in the UI (`0.92`, `1.00`, `1.08`) or via `KeyboardLayout(x_pitch=...)`.

---

## License

MIT License. See [LICENSE](LICENSE) for full text.
