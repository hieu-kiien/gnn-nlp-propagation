# SBi-FAGAT V2 Architecture, Metric Reconciliation & Audit Ledger

> **Role:** Active Single Source of Truth for the V2 research track (`feat/v2-gate2-teacher-and-data`), reconciling frozen **v1** artifacts under [`archive/docs_v1/`](../archive/docs_v1/README.md) with canonical **`results/`** benchmarks and V2 upgrades.

---

## 1. v1 vs. Canonical (`results/`) Metric Reconciliation

`archive/docs_v1/` (preserved untouched under **R4**) contains pre-hardening **v1** numbers in `archive/docs_v1/paper/main.tex`, `archive/docs_v1/reports/bao_cao_de_tai_vn.md`, and `archive/docs_v1/docs/project-management/TECHNICAL_DECISIONS.md`. Always treat **`results/`** as canonical:

| Tier / Metric | Frozen `archive/docs_v1/` (Pre-Hardening) | Canonical `results/` (Verified) | Source Artifact |
| :--- | :--- | :--- | :--- |
| **Tier 2 VN Macro** | $Q_{\text{signed}} = 0.4280$, $\text{RWC} = 0.0957$ | $Q_{\text{signed}} = 0.1988$ ($z = +0.28, p = 0.333$, vs. null $0.1977$), $\text{RWC} = -0.0925$, Weak Bal. $0.9405$ ($z = +4.21$) | [`results/tables_macro_network.tex`](../results/tables_macro_network.tex), [`results/results_macro_network_vn.json`](../results/results_macro_network_vn.json) |
| **Tier 2 PHEME Macro** | $Q_{\text{signed}} = 0.8232$, $\text{RWC} = 0.6218$ | $Q_{\text{signed}} = 0.4000$ ($z = -39.72, p = 1.0$, vs. null $0.4716$), $\text{RWC} = 0.3181$, Weak Bal. $0.8774$ ($z = +9.70$) | [`results/tables_macro_network.tex`](../results/tables_macro_network.tex), [`results/results_macro_network_pheme.json`](../results/results_macro_network_pheme.json) |
| **Tier 1 Baselines (VN / PHEME)** | 8 neural models + Early-$K$ Persistence | Extended to **17 models** (`+ Ridge`, `LightGBM`, `Calibrated Early-K Persistence`, `FriedkinJohnsen`, `CasCN`, `CasFlow`, `SBiFAGAT + Tier2Prior`) | [`results/tables_main_vn.tex`](../results/tables_main_vn.tex), [`results/tables_main_pheme.tex`](../results/tables_main_pheme.tex) |
| **Tier 2 Signed Link Benchmark** | `results_signed_link_{vn,pheme}.*` (10 models) | `results_signed_link_{vn,pheme}_tgn_v1.*` (**11 models**, adding `CausalTGN-Link` + `PriorPairSignPersistence` & unseen-pair splits) | [`results/summary_signed_link_vn_tgn_v1.md`](../results/summary_signed_link_vn_tgn_v1.md), [`results/summary_signed_link_pheme_tgn_v1.md`](../results/summary_signed_link_pheme_tgn_v1.md) |

---

## 2. V2 Architecture Decision Records (ADR-11 to ADR-13)

### ADR-11: V2 Stance Teacher Upgrade — Single-Token QLoRA & `RoBERTa-large-mnli`
- **Context:** Human audit on VN revealed severe silver-label noise in v1 zero-shot NLI (`mDeBERTa-v3-xnli`): `120`-pair stance $\kappa = 0.1000$, `140`-pair pilot $\kappa = 0.1629$ (`Macro-F1 = 0.4176`), and `30`-tree correlation $\rho = 0.0018$ (`results/results_gate2_vn_baseline_pilot.json`, `results/human_audit_vi_summary.json`, `results/human_audit_vn_30_trees_summary.json`). On EN RumourEval-2019 SDQC (`1,675` pairs), zero-shot `mDeBERTa` achieved $\kappa = -0.0149$.
- **Gate 2 Evidence:**
  - Frontier Target-Aware Teacher (`results/results_gate2_vn_frontier_pro_pilot.json`) raised VN `140`-pair performance to `Acc = 0.7214`, `Macro-F1 = 0.6931`, $\kappa = 0.5627$, Spearman $\rho = 0.6993$, and `30`-tree `pearson_r = 0.3348`, `spearman_r = 0.3124`, `kendall_tau_b = 0.2370`.
  - Distilling that signal into compact encoders (`1k`–`3k` pairs) collapsed on held-out Test (`checkpoints/dual_ce_vi_v2*` pilots: `120`-pair $\kappa = 0.0998\text{--}0.1716$; `3k` `mDeBERTa` $\kappa = 0.1244$, `30`-tree $r = 0.1454$).
- **Decision:** Adopt single-forward-pass **Single-Token `[A, B, C]` LoRA / Large Encoder** (`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` vs. `Qwen/Qwen2.5-3B-Instruct` FP16 LoRA on Kaggle `T4 x 2` for VN, with `Qwen/Qwen2.5-7B-Instruct` QLoRA fallback supported in [`scripts/train_qwen_qlora_stance.py`](../scripts/train_qwen_qlora_stance.py); `Qwen/Qwen2.5-3B-Instruct` and `FacebookAI/roberta-large-mnli` for EN), gated by a mandatory Go/No-Go check ($\kappa \ge 0.40$ and `30`-tree $r \ge 0.25$ for VN; RumourEval Dev-calibrated selection with Test $\kappa \ge 0.30, \text{Macro-F1} \ge 0.50$ for EN) prior to 2-GPU sharded corpus rescoring.
- **Status:** Accepted & Active (`scripts/train_qwen_qlora_stance.py`, `scripts/build_vn_v2_features.py`).

### ADR-12: PPI Calibration & Dual-Human Gold Requirement
- **Context:** Prediction-Powered Inference (PPI) in [`src/training/ppi_calibration.py`](../src/training/ppi_calibration.py) debiases downstream prevalence and polarization estimates when silver predictions correlate strongly with human gold labels. Currently, VN `120`-pair and `30`-tree labels use `single_verified_gold` (`IAA = --`), which risks LLM-family bias if Frontier/Qwen models are evaluated solely against single-author verified labels.
- **Decision:** Keep `single_verified_gold` explicitly disclosed in all reports/JSONs (`IAA = --`), compute PPI intervals via `ppi_calibration.py`, and require independent **dual-annotator human gold** ($\ge 250$ pairs, $\ge 50$ trees with reported Cohen's $\kappa$ / Krippendorff's $\alpha$) before top-tier journal/conference submission.
- **Status:** Accepted & Active.

### ADR-13: V2 Debate Corpus Expansion, `CausalTGN-Link` & Fair Benchmark Discipline
- **Context:** VN `r/vozforums` (`99.96%` of v1 VN) has weak macro bipolar segregation ($Q_{\text{signed}} = 0.1988$, $\text{RWC} = -0.0925$) and PHEME is sparse (`9` events, median `20` eligible replies).
- **Decision:**
  1. Expand debate-oriented corpora (`vn_v2` via `src/data/arctic_shift_vn.py`, `en_debate` via `src/data/arctic_shift_en.py`, `src/data/debagreement_loader.py`, and `scripts/prepare_en_debate.py`) strictly under zero-leakage `topic_splits.json`.
  2. Add continuous-time `CausalTGN-Link` (`src/models/signed_gnns.py`) to the 11-model Tier 2 benchmark (`results/results_signed_link_*_tgn_v1.json`) alongside `PriorPairSignPersistence` and unseen-pair transductive splits.
  3. Any optional tabular/Ridge residual anchoring (`use_tabular_anchor` in `src/models/baselines.py`) must remain **opt-in**, strictly fitted on Train splits, and applied symmetrically across matched edge-aware GNN comparators—never used to claim structural superiority over `Ridge` without matched ablation.
- **Status:** Accepted & Active.

---

## 3. Active Asset & Notebook Map

| Category | Canonical / Active Path | Notes |
| :--- | :--- | :--- |
| **Canonical Results** | `results/results_main_*.json`, `results/results_ablation_*.json`, `results/results_macro_network_*.json`, `results/results_signed_link_*_tgn_v1.json`, `results/tables_*.tex` | Verified 5-seed metrics & LaTeX tables. |
| **Gate 2 Pilots** | `results/results_gate2_*.json`, `results/results_gate2b_*.json` | Diagnostic teacher/student pilots (not final Tier 1/2 benchmarks). |
| **Frozen v1 Archive** | `archive/docs_v1/{paper,reports,docs}/` | Preserved untouched under R4; contains pre-hardening v1 numbers. |
| **v1 / Tier 1–2 Notebooks** | `colab_gpu_v3_gnn_benchmarks.ipynb`, `colab_kaggle_test_megathread_10k.ipynb`, `kaggle_macro_signed_gnn_t4.ipynb`, `kaggle_member1_nlp_and_vn_t4x2.ipynb`, `kaggle_member2_gnn_and_en_t4x2.ipynb` | Unified 2D `hidden_dim=64` benchmarks & Mega-Thread 10k QA. |
| **V2 Cloud Notebooks** | `colab_kaggle_v2_gate2_teacher_distill.ipynb`, `colab_v2_en_pheme_teacher_and_gnn.ipynb`, `kaggle_v2_en_pheme_teacher_and_gnn.ipynb`, `kaggle_v2_vn_qwen7b_lora_and_gnn.ipynb` | Legacy Gate 2 pilot + active V2 runners (`mDeBERTa-v3`/`Qwen2.5-3B` FP16 LoRA VN & `RoBERTa-large-mnli`/`Qwen2.5-3B` EN + `7B` QLoRA fallback). |
