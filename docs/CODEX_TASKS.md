# Codex task prompts

## Task 1 — Audited data preparation (first task)
Read AGENTS.md and docs/ROADMAP.md. Inspect notebooks/00_original.ipynb without modifying it. Implement a reusable data-preparation pipeline under src/arabic_sentiment that validates the dataset schema/labels, handles conflicting duplicates explicitly, removes cross-split overlap while preserving the official test distribution as far as possible, takes validation from train only, creates deterministic stratified smoke/full splits and writes a private manifest with split fingerprints. Add synthetic CPU tests. Do not download the actual dataset unless permitted and accessible; do not execute GPU training. Do not claim completion of any live-data step without evidence. Document exact run commands, limitations, and update the roadmap only for verified work.

## Task 2 — Shared inference and baselines
Implement the fixed zero-shot prompt, baseline classifiers, and shared evaluation pipeline reusing strict parser and metric tests. Protect the test set. Add a runnable integration path and synthetic tests.

## Task 3 — Robust QLoRA SFT
Build a thin Colab notebook plus reusable modules for label masking, answer-token reservation, smoke/full config, Rank 8/16 validation-based selection, logging and adapter reload. Add CPU tokenization tests with a local fixture or mock and specify the GPU smoke gate.

## Task 4 — Final comparison and deployment
After real training artifacts are available, evaluate base, tuned and merged models; convert GGUF with pinned commands and compare the same evaluation payload. Export a documented report. No simulated results.
