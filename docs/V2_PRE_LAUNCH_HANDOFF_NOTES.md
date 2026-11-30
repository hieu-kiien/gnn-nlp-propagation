# V2 Pre-Launch Coordination & Handoff Notes (For Sibling Session `0500f0d2`)

> **Status: COMPLETED** — All 5 pre-launch checklist items below were resolved and verified in commits `da26c23` and `49fc07e`. Kept solely as a historical handoff record.
>
> **Scope:** Created strictly without touching any file actively owned by session `0500f0d2` (`seed.py`, `sbi_fagat.py`, `baselines.py`, `sota_cascades.py`, `run_experiments.py`, `run_ablation.py`, `extract_features.py`, `kaggle_v2_vn_qwen7b_lora_and_gnn.ipynb`, `kaggle_v2_en_pheme_teacher_and_gnn.ipynb`) and without running `git commit`/`git push`.

---

## 1. Already Fixed & Verified by This Session

1. **P0-1 Root Cause in Tier 2 Macro Stats (`src/data/user_network.py`, `scripts/run_macro_signed_network.py`):**
   - `compute_macro_signed_network_stats(...)` now accepts `prefer_teacher: bool = True` instead of hardcoding `prefer_teacher=True`.
   - `scripts/run_macro_signed_network.py` `main()` now passes `prefer_teacher=not args.prefer_student` to `compute_macro_signed_network_stats(...)`, matching `run_signed_link_benchmark(...)`.
   - Added unit test `test_macro_signed_network_stats_respects_prefer_teacher_flag` in `tests/test_v2_tier2_and_debate.py` verifying that `prefer_teacher=False` reads student-slot V2 edges cleanly instead of falling back to old v1 `teacher_edge_stance`.
2. **P0-3 (`notebooks/colab_v2_en_pheme_teacher_and_gnn.ipynb`):**
   - Aligned Colab notebook to leakage-free `RoBERTa-large-mnli` (`--exclude-all-pheme` on Candidate A) vs. `Qwen/Qwen2.5-3B-Instruct` FP16 LoRA (avoiding 7B OOM on T4), enforced `--overwrite-teacher` on `pheme_v2_loo` (never falling back to `pheme_v2`), added `umap-learn` to `pip install`, passed `--prefer-student` to Tier 2 `run_macro_signed_network`, and included `winner_ckpt` + `checkpoints/en_roberta_large_pheme_free_loo` in the export bundle.
3. **P0-4 (`notebooks/colab_kaggle_v2_gate2_teacher_distill.ipynb`):**
   - Marked Cell 0 clearly as `[Legacy Gate 2 Diagnostic Pilot]` superseded by the 3 production V2 notebooks, and fixed Cell 7's broken `src.nlp.extract_features` CLI flags (`--dataset`, `--output-dir`, `--cross-encoder-ckpt`, `--k-horizon`, `--min-total-replies`).
4. **P0-5 (`scripts/run_phase2.sh`) & P1-6 (`.gitignore`):**
   - Updated `scripts/run_phase2.sh` PHEME defaults to Tier 2A (`PHEME_K_HORIZON=10`, `PHEME_MIN_REPLIES=15`) matching `run_all.sh`.
   - Added `scratch/` to `.gitignore` so local probe artifacts cannot accidentally leak into the public repository.
5. **Active Documentation Sync & CI Expansion:**
   - Synchronized `GEMINI.md`, `README.md`, `docs/V2_ARCHITECTURE_AND_AUDIT.md`, `notebooks/CLOUD_EXECUTION_GUIDE.md`, and `.github/pull_request_template.md`.
   - Expanded `tests/test_r1_m5_cloud_and_results.py` (`test_all_nine_notebooks_valid_json_ast_and_r4_isolated`) to cover all 9 notebooks under `notebooks/`.
6. **Final Defense Kit Created (`docs/DEFENSE_SLIDES_AND_QA_FINAL.md`):**
   - Complete 14-slide outline + 18 examiner Q&As synced digit-for-digit with submitted `Group11_SIC_AI_N05.pdf` and canonical `results/` (plus `[V2 UPDATE SLOT]` placeholders for incoming V2 cloud & dual-human IAA metrics), leaving frozen `archive/docs_v1/` completely untouched under R4.

---

## 2. Exact 5-Point Pre-Launch Checklist for Session `0500f0d2` (Before Pushing & Running Kaggle V2)

1. **Pass `--prefer-student` in Cell 7 (Tier 2) of BOTH V2 Kaggle Notebooks:**
   - In `notebooks/kaggle_v2_vn_qwen7b_lora_and_gnn.ipynb` (Cell 7) and `notebooks/kaggle_v2_en_pheme_teacher_and_gnn.ipynb` (Cell 7), add `--prefer-student` to `python -m scripts.run_macro_signed_network` for `vn_v2`, `pheme_v2` (and `en_debate_v2` if not overwritten).
   - Otherwise, because `--merge-shards` in Cell 5 runs without `--overwrite-teacher`, both Tier 2 macro stats and Tier 2 link prediction will silently evaluate old v1 `mDeBERTa` zero-shot edges!
2. **Resolve VN V2 Temporal & Cluster `--edge-source` Semantics in `kaggle_v2_vn_qwen7b_lora_and_gnn.ipynb` Cell 6:**
   - Currently Cell 6 omits `--overwrite-teacher` in Cell 5, then runs `--split-mode temporal --edge-source teacher` and `--split-mode embedding_cluster --edge-source teacher`. That reads **v1** `teacher_edge_*` while saving to `results_temporal_vn_v2.json` and `results_cluster_vn_v2.json`.
   - Either: (a) switch those two calls to `--edge-source student` (and disclose cleanly that V2 stance model was trained on Canonical Train `vn_v2_frontier_teacher_train_6k.json`), OR (b) score with a split-safe model / label them explicitly.
3. **Notebook Dependencies & Bundle Completeness (`kaggle_v2_vn` & `kaggle_v2_en`):**
   - Add `umap-learn` to `!pip install` in Cell 1 of both `kaggle_v2_vn_qwen7b_lora_and_gnn.ipynb` and `kaggle_v2_en_pheme_teacher_and_gnn.ipynb` (otherwise `run_experiments` without `--skip-figures` will fail at `src/utils/visualize.py:79` `import umap` if `umap-learn` is absent).
   - Consider pinning `transformers` rather than `--upgrade transformers` in `kaggle_v2_vn` to avoid API drift.
   - Add `checkpoints/en_roberta_large_pheme_free_loo` and `data/processed/pheme_v2_loo/nlp_features.pt` to `zip_items` in Cell 8 of `kaggle_v2_en_pheme_teacher_and_gnn.ipynb`.
4. **Fix Asymmetric Ablation Factory in `scripts/run_ablation.py` (Lines 320–331):**
   - Pass `use_tabular_anchor=use_anchor` to the `"w/o Burst Stats"` `SBiFAGAT` factory so all 13 ablation rows remain strictly symmetric when `--use-tabular-anchor` is enabled.
5. **Commit & Push Before Triggering Kaggle `git clone`:**
   - Both Kaggle V2 notebooks run `git clone -b feat/v2-gate2-teacher-and-data https://github.com/hieu-kiien/gnn-nlp-propagation.git`. Make sure all uncommitted edits (especially `scripts/train_qwen_qlora_stance.py`, `src/`, `scripts/`, and the two `.ipynb` files) are committed and pushed to `origin/feat/v2-gate2-teacher-and-data` BEFORE clicking **Run All** on Kaggle.
