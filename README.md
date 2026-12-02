# P300-LM Speller: leakage-audited language-model fusion for a P300 EEG speller

An offline P300 brain–computer-interface speller that fuses calibrated EEG evidence with a small language-model prior (DistilGPT-2). It is evaluated on the public **bigP3BCI** archive under a protocol that audits and enforces the separation between development and test data. The project also includes **Neural Type**, a browser demonstrator that replays real held-out EEG with and without the language model.

> Capstone project (UCS794), Computer Science and Engineering Department, Thapar Institute of Engineering and Technology, 2026.
> Team: Fareen Garg, Gunin Mahajan, Ravish Sharma, Shivank Bhatia, Shubhkarman Singh. Mentors: Dr. Jinee Goyal and Dr. Ashima Khosla.

---

## Results at a glance

**Prespecified tests: one fusion rule, fixed in advance (DistilGPT-2, α = 0.1)**

| Test | Population | EEG-only → fused | Gain (95% CI) | Holm-adjusted p |
|---|---|---|---|---|
| Study Q, session-held-out SE003 (confirmatory) | 36 subjects, 1,296 characters | 55.86% → 59.41% | **+3.55** points (2.47 to 4.78) | 3.95 × 10⁻⁵ |
| Study E, locked replication (LOSO) | 8 subjects | 33% EEG-only | **+4.87** points (3.13 to 6.61) | < .02 |
| Study G, locked replication (LOSO) | 20 subjects | — | **+5.54** points (3.32 to 7.78) | < .02 |

In Study Q, 27 subjects improved, 9 tied and none got worse. The E/G replication protocol was committed (`305159a`) before any E/G label was read.

**Study D (frozen 57-run manifest, 17 subjects)**
- **Classifier finalist comparison:** the streaming logistic M0 was retained (78.40% fused accuracy) over the development-favoured xDAWN–LDA (74.26%; p = .266).
- **Leakage audit:** 19 of 102 historical training runs overlapped the held-out manifest. All dependent results were quarantined. Retraining with the overlap changed held-out accuracy by at most about 2 points, and every confidence interval included zero.

**Post hoc analyses (separate evidence tier, run after the locked results)**
- **Reference label:** the archive's recorded selections are the online decoder's outputs, not the cued targets. They agree with the cued target for 73.7% of Study Q characters. Scored against cued targets, the Study Q gain is **+7.72** points.
- **Decoded context:** with the decoder's own output as the language model's context, the gain is **+4.94** points.
- **Classifier:** shrinkage LDA beats M0 on Study Q EEG-only accuracy (+4.48 points). The fusion gain holds with both classifiers.

**Demonstrator**
- Replays match the locked records exactly, 342 of 342.
- In a 50-seed simulation, LM word suggestions cut selections by 35.6% and raise typing rate from 4.35 to 7.18 characters per minute. This is a simulation tier only, not measured EEG.

What is *not* claimed:
- Retrieval (RAG) personalization and the adaptive flash scheduler are implemented but **not validated**. No participant-authored text exists to test RAG, and the scheduler's simulator failed its fidelity gate.
- There is no state-of-the-art claim, and no clinical claim.

---

## How it works

![System architecture](report/figures/architecture.png)

1. **Event reconstruction:** EDF files are parsed into flash onsets, labels, membership masks, characters, the cued target (`CurrentTarget`) and the recorded selection (`SelectedTarget`). The grid layout is read from each file and checked.
2. **Preprocessing:** 1–12 Hz band-pass, 0–0.8 s epochs, decimation by 2, all 32 channels.
3. **Classification and calibration:** M0 is an SGD logistic classifier (L2 = 10⁻², class weights 1:5, seed 2000). Its scores are divided by a temperature fitted on out-of-fold scores (T = 4.187 for Study D, 1.692 for Study Q).
4. **Language prior:** DistilGPT-2 (revision `2290a62`) scores every key of the 72-key 9×8 grid given the typed text.
5. **Fusion and stopping:** the prior enters once as a log-domain bias, α · log p_LM. Sequence evidence is then accumulated until the top key reaches 0.80 (2 to 10 sequences).
6. **Evaluation protocol:**
   - each study has one evidential role;
   - locks are committed in git before testing, and held-out manifests are pinned by SHA-256;
   - held-out labels sit in a separate label vault;
   - evaluators require `--allow-heldout-eval` and write a run-once marker before reading labels.

| Study | Role |
|---|---|
| D (17 subjects, row/column) | Clean development (83 runs) + frozen-manifest replay (57 runs) |
| Q (36 subjects, checkerboard) | Prespecified confirmatory test on session SE003 |
| E (8), G (20) (checkerboard) | Locked external replication |

Studies are never pooled for confirmatory claims.

---

## Repository layout

```
run_pipeline.py          end-to-end decoding / evaluation driver
src/                     parsing, preprocessing, classifiers, LM + RAG predictors, decoder, fusion, metrics
scripts/                 cache builders, CV screens, locked evaluators, analyses
  posthoc/               post hoc analyses (leakage magnitude, cued re-scoring, decoded context, LDA baseline)
  replication/           locked Study E/G fusion replication
  demo/                  demonstrator builders (parity-gated replays, simulations, word suggestions) and checks
  figures/               figure generators for the paper
splits/                  locks (*_lock.json), held-out manifests + SHA-256, Study Q exclusions
results/tables/          per-character records and summaries (JSON/NPZ), written with lock + manifest hashes
results/figures/         generated plots
configs/                 classifier and preprocessing configurations
prototype/               Neural Type demonstrator (stdlib HTTP server + vanilla JS) and its docs
tests/                   pytest suite (protocol, locks, label vault, scoring, prototype API)
docs/                    component documentation (02–08), phase close-out, archived development log
dead_arms/               retired approaches with code snapshots and results (Focus Scan, standard interleaved RC)
paper/                   manuscript (manuscript_v2.tex), references, generated tables and figures
report/                  capstone report (TIET format), figures and docx build scripts
architecture diagram/    draw.io sources for the architecture figure
```

---

## Quick start

### 1. Environment

Python 3.11. Everything runs on a CPU (developed on a 16 GB laptop).

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # scikit-learn is pinned to <1.6 for MNE 1.8
```

DistilGPT-2 is loaded from local files through Hugging Face Transformers. The first run downloads it once.

### 2. Data

Download **bigP3BCI v1.0.0** from PhysioNet (<https://doi.org/10.13026/0byy-ry86>) under its data-use terms, and place it at:

```
data/raw/bigP3BCI_dataset/bigP3BCI-data/
```

`data/` is git-ignored. Caches are built into `data/cache/` and processed epochs into `data/processed/`.

### 3. Run the demonstrator

The demonstrator needs no EEG data or third-party packages: replays are precomputed in `prototype/demo_data/`.

```bash
python prototype/server.py
# open http://127.0.0.1:8000
#   ?present=1          auto-playing presentation (~3:26)
#   ?present=1&fast=1   93-second version
#   ?session=lib:<run>  open a library run directly
```

It offers:
- recorded replays of held-out Study D runs, played side by side without and with the language model;
- a library of all eligible manifest runs;
- real-time playback;
- labelled simulations of quick phrases and word suggestions.

See `prototype/PROTOTYPE_DEMO.md`, `prototype/DEMO_SCRIPT.md` and `prototype/WORD_COMPLETION.md`.

### 4. Tests

```bash
pytest tests/                      # unit + protocol tests
python scripts/demo/check_demo.py  # demonstrator data and UI checks
```

---

## Reproducing the locked results

Locked evaluators need `--allow-heldout-eval`. They verify lock and manifest hashes, and they refuse to run again once their run-once marker exists: each held-out population is evaluated once per locked method. **Study D locked results reproduce only from their pinned commits.** Later refactors changed the evaluator at `HEAD`.

| Result | Check out | Command |
|---|---|---|
| Study D finalist comparison (M0 vs M3a) | `e16ed22` (tag `paper-studyD-finalist`) | `python scripts/evaluate_classifier_manifest.py --allow-heldout-eval` |
| Study D ablation ladder | `e7b133c` (tag `paper-studyD-ablation`) | `python scripts/run_clean_m0_ablation_ladder.py --allow-heldout-eval` |
| Study Q confirmatory test | lock: tag `q-inner-final` (`f5010b0`); result recorded at `b7659f4` | `python scripts/evaluate_study_q_test_once.py --allow-heldout-eval` |
| Study E/G replication | lock commit `305159a` | `python -m scripts.replication.eg_fusion_replication --run` |
| Leakage magnitude (T1) | current | `python -m scripts.posthoc.t1_leakage_magnitude --allow-heldout-eval` |
| Decoded context (T2a) | current | `python -m scripts.posthoc.t2a_decoded_context --allow-heldout-eval` |
| Shrinkage-LDA baseline (T3) | current | `python -m scripts.posthoc.t3_lda_baseline --allow-heldout-eval` |
| Cued-target re-scoring (Study D) | current | `python -m scripts.posthoc.studyd_cue_rescore` |
| Demonstrator replays | current | `python scripts/demo/build_demo_replays.py` (parity-gated against the locked records) |

Every post hoc script first reproduces the locked per-character records exactly before changing anything: Study D 349/349 and 678/678, Study Q 1,296/1,296. Results land in `results/tables/` (e.g. `classifier_manifest_eval.json`, `ablation_ladder_clean_m0.json`, `eg_fusion_replication.json`, `posthoc_*.json`).

Other milestone tags: `q-manifest-frozen`, `baseline-d-final`, `preproc-ablation-final`, `classifier-final` (`dbf5293`), `ablation-final` (`494066a`), `phase3-final` and `prototype-demo-v1`.

---

## Retired and unvalidated arms

| Arm | Status | Why |
|---|---|---|
| SWLDA and CNN classifiers (Phase 0) | Retired | Replaced after the audit; the CNN reached 0.638 balanced accuracy |
| Focus Scan (two-stage row → column) | Retired (`dead_arms/`) | 75% fewer flashes but −8.3 accuracy points |
| Tuned dynamic-stopping threshold | Retired | Apparent gain was noise and had been tuned on held-out data (quarantined) |
| xDAWN–LDA finalist (M3a) | Not adopted | Led in development, lost on the held-out manifest |
| RAG personalization (global / subject / gated) | Implemented, unvalidated | Needs participant-authored text (≥ 700 tokens per participant); none exists in public archives |
| Language-guided flash scheduler | Implemented, gated | Simulator failed its fidelity check (error 0.179 vs 0.05 tolerance) |

Numbers produced before the October 2026 leakage audit are superseded. They survive only as quarantined history in `docs/README_history.md` and `dead_arms/`.

---

## Documentation

- **Component documents:** `docs/02_preprocessing.md`, `03_splits_and_leakage.md`, `04_classifier.md`, `05_language_model_prior.md`, `06_rag_personalization.md`, `07_stopping_scheduling.md`, `08_evaluation_statistics.md`.
- **Phase gates:** `docs/phase1-3_closeout.md`.
- **Manuscript:** `paper/manuscript_v2.tex`, "Prespecified, leakage-audited tests of language-model fusion in a P300 speller" (under supervisor review).
- **Capstone report:** `report/capstone_report.tex` (build: `pdflatex` twice) and its checklist, `report/REPORT_TODO.md`.

---

## Data, ethics and licence

- **Data:** only public, de-identified recordings from bigP3BCI (Mainsah et al., 2025, PhysioNet) are used, under the PhysioNet data-use terms. No new data were collected, and no clinical claim is made.
- **Licence:** <!-- TODO: add a LICENSE file and name it here -->

If you use this work, please cite the bigP3BCI dataset and the project manuscript (citation to be added on publication).
