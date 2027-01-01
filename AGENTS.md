# Codex instructions — Arabic Sentiment LLM

## Goal and scope
Build a reproducible final LLM-course project comparing Qwen2.5-1.5B-Instruct before/after QLoRA and after GGUF quantization, with a tested and documented deployment workflow. Read docs/ROADMAP.md first. Preserve notebooks/00_original.ipynb as a read-only historical baseline.

## Development rules
- Use a small, reviewable change for each task; add tests with every bug fix. Prefer Python modules under src/arabic_sentiment and thin notebooks/scripts that call those modules.
- Use English identifiers and comments where useful, Arabic explanations in educational docs/notebooks, and explain technical terms in both languages when helpful.
- Target Colab T4 (FP16 compute where BF16 is unsupported), CPU-only unit tests, and seed 42. Do not assume a remote GPU, paid service, token, or dataset access exists.
- Keep data and model IDs unless a documented reason and user approval support a change. Resolve and record immutable revisions; pin actual tested versions, not invented ones.
- Treat this as a public repo. Never commit credentials, raw tweets, private prediction exports, cached data, large weights, GGUF files, or logs containing personal data. Do not assign a license on the owner's behalf.
- Never manufacture metrics or claim that training, CUDA or llama.cpp succeeded unless logs prove it. Distinguish implemented, CPU-tested, GPU-tested and not executed. Do not train or download large models in CI.
- Always run smoke first in a fresh session; full runs only after smoke passes and the user approves/has the GPU resources. Save artifacts to durable external storage.
- Do not use test data for prompt choice, rank selection or tuning. Freeze split IDs and checksums; remove/resolve cross-split duplicates before finalizing them. Log any dropped rows and label conflicts.
- Use one shared chat template, output parsing, label order, sequence-length policy, and generation configuration for comparative runs. Reserve answer and EOS tokens; never supervise an accidental truncated prompt token.
- Include invalid predictions in denominator and confusion reporting. Record raw outputs (private), exact format compliance, accuracy, per-class and macro F1. Select rank using validation; report held-out test comparisons clearly.
- Log actual trainable parameter counts, duration, base/peak VRAM, losses, inference time, model size, and per-split metrics. Do not infer overfitting without evidence.
- Check GGUF with the same prompt/input subset and generation policy as its source model; compare metrics and latency like-for-like.

## Verification
Run:
```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```
For lightweight local work without install:
```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```
Use CPU tests with synthetic fixtures. For GPU integration, record exact commands/env, smoke outputs, and any blockers in a private run manifest.

## Completion for each task
Update relevant docs/ROADMAP.md checkboxes only for verified work. Summarize changed files, tests and results, untested paths, assumptions, and next step. Do not commit unrelated changes; never force-push or bypass reviews.
