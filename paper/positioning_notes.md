# Positioning notes: the reference-label result (task P, 2026-11-29)

Question: is "locked references were online selections, not cued targets" a *discovery* or a *documented channel semantic that our evaluator ignored*? How did prior bigP3BCI work handle it?

**Verdict: documented semantic.** Both the bigP3BCI descriptor and the BCI2000 module that defines the channels say that `SelectedTarget` is the online prediction. Neither explicitly warns against using it as ground truth. Our contribution is therefore to *quantify the consequence* of scoring against recorded selections, not to discover the semantic.

## 1. Dataset descriptor

Sources:
- Local `data/raw/bigP3BCI_dataset/README.md` (identical to the PhysioNet README). It has no channel definitions. It describes the test phase as "BCI prediction of the target character presented as feedback".
- PhysioNet page: https://physionet.org/content/bigp3bci/1.0.0/
- Descriptor PDF: https://physionet.org/files/bigp3bci/1.0.0/bigP3BCI_v1_0_0.pdf, Table 3 "bigP3BCI Dictionary for EDF+ Data Label". The text was extracted locally with PDFKit.

Verbatim definitions:

| Channel | Descriptor (Table 3) |
|---|---|
| `CurrentTarget` | "Index of target character during a trial" (row "Target character", active during Phase 2) |
| `SelectedTarget` (`Selected<Target/Row/Column>`) | "Index of predicted target character/row/column" (row "Predicted target character", active during Phase 3, post-trial) |
| `StimulusType` | "0: non-target stimulus event … 1: target stimulus event" |
| `FakeFeedback` (Level 2, BCI feedback) | "Index of presented target character overriding predicted target character" |

- Figure 2 caption: "if FakeFeedback data stream is non-zero, the BCI SelectedTarget is overridden".
- **Warning?** There is no explicit warning that `SelectedTarget` must not be used as ground truth. But "predicted target character" leaves no ambiguity. Figure 2 marks the "data stream of interest to obtain labels for machine learning tasks", but which stream it marks is visible only in the figure graphic, not in the extracted text.
- BCI2000 `P3SpellerTask` reference (the descriptor says its labels derive from this module), https://www.bci2000.org/mediawiki/index.php/User_Reference:P3SpellerTask:
  - SelectedTarget/Row/Column: "Upon classification, these states are set to the selected target's ID".
  - StimulusType: "1 during presentation of an attended stimulus" (requires copy mode).

## 2. Gorenshtein et al. (2026, medRxiv, doi:10.64898/2026.08.30.26361777)

Title: "Limits of Trial-Adaptive Neural–Language Fusion Across Large Language Models in P300 Brain–Computer Interfaces". Full text (https://www.medrxiv.org/content/10.64898/2026.08.30.26361777v1.full) and code (https://github.com/Alon-Gorenshtein/LLM-BCI-Fusion) were both reachable.

- **Reference: cued target.** The data dictionary (`data/README.txt`) defines `target_code` as the symbol "the participant was asked to select". The online selection is a separate field, `archive_selected_symbol` ("symbol selected online in the archive"), with `archive_correct` recording whether it matched. The language-model prior is conditioned on the "ground-truth copy-spelling prefix" (paper). `data/authorship/neural_posterior.py` reads both `CurrentTarget` and `SelectedTarget` and stores `trial.target` and `trial.selected` separately.
  - Caveat: the function that maps EDF streams to `trial.target` (`reconstruct_online_trials`, from the unpublished `bigp3_als` package) is not in the repository. The cued-target reading therefore rests on their data dictionary, not on inspected code.
- **Segmentation:** per online trial, using `PhaseInSequence` (Phase 2 flash window preceding each Phase 3 sample: `phase2_window(phase, trial.phase3_sample)`), with ineligible trials skipped. Not described in the paper's main text.
- **Multi-character keys:** not applicable. Studies B, F, L and N use a 6×6 single-cell grid ("A–Z, space, 1–9"; `Sp` maps to space), and scoring is a 36-way posterior.
- **Population:** 3,373 online selections, 47 participants with ALS, 115 sessions.

## 3. Other bigP3BCI / BCI2000 P300 offline reanalyses

A quick search found no other offline reanalysis of bigP3BCI that states its reference definition. Searches: "bigP3BCI dataset offline analysis P300 classification", and `"SelectedTarget" "CurrentTarget"` with BCI2000 P300 offline. Hits were only PhysioNet/AWS dataset pages and generic BCI2000 P300 papers that do not name these states. Nothing to cite.

## 4. Manuscript consequences (applied)

- Contribution bullet and Discussion reworded from "reference-label finding" to quantifying the consequence of scoring against recorded selections, which the descriptor documents as the online prediction.
- Related Work §2.4: one sentence noting that the descriptor documents the selection channel as the predicted character, and that Gorenshtein et al. score against the symbol the participant was asked to select (the cued reference).
- Table `tab:rw` unchanged. No new verified fact belongs in its columns.
