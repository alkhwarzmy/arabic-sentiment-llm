# Arabic Sentiment LLM

Arabic sentiment analysis using Qwen LLM, QLoRA fine-tuning, comparative evaluation, GGUF quantization, and local deployment.

## هدف المشروع

مشروع نهائي لدورة LLM لدراسة تأثير الضبط الدقيق منخفض التكلفة على تصنيف المشاعر العربية، ثم قياس أثر دمج المحوّل والتكميم والتشغيل المحلي.

- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Dataset: `asas-ai/Arabic_Sentiment_Twitter_Corpus`
- Labels: `pos`, `neg` (هذه المهمة لا تتضمن الفئة المحايدة).
- Target environment: Google Colab T4؛ الاختبارات الأساسية تعمل أيضًا على CPU.
- Training: SFT + QLoRA (NF4)؛ Rank 8 و16 مخططان للمقارنة.
- Deployment: merged FP16 → GGUF F16 → Q4_K_M → llama.cpp.

## الوضع الحالي (Foundation)

- الدفتر الأصلي محفوظ في [notebooks/00_original.ipynb](notebooks/00_original.ipynb) دون تعديل، للمقارنة التاريخية فقط.
- تم بناء وحدات مستقلة لاستخراج التصنيف الصارم، حساب المقاييس ومصفوفة الالتباس مع المخرجات غير الصالحة، وكشف التداخل النصي بين التقسيمات.
- اختبارات CPU تستخدم بيانات اصطناعية فقط.
- **لم يتم تشغيل تدريب GPU، ولم تُثبت بعد أرقام Accuracy أو F1 أو نتائج GGUF.** لا يزال دمج الوحدات في خط التدريب جزءًا من المرحلة التالية.

## Structure

```text
AGENTS.md                    # Codex working rules
docs/ROADMAP.md              # Milestones and acceptance criteria
docs/CODEX_TASKS.md          # Starter tasks
notebooks/00_original.ipynb  # Original notebook (unexecuted)
src/arabic_sentiment/
    data.py                   # Split overlap guard
    evaluation.py             # Strict evaluation
tests/                        # CPU unit tests
.github/workflows/ci.yml      # CPU test workflow
```

## CPU tests

Python 3.10+; no model or dataset download required.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Development with Codex

Open this repository in Codex, start from the first incomplete milestone in [ROADMAP](docs/ROADMAP.md), and follow [AGENTS.md](AGENTS.md). Request a small implementation and its tests per task. Review diffs and pull requests before merging. The full Colab experiment must remain separate from CPU-only verification.

## Research integrity

The test set must remain fixed and excluded from model selection; use validation for selecting rank, prompts and other hyperparameters. Report strict-format compliance separately from task performance when using any permissive parser. Retain raw predictions privately. Record immutable model/data revisions, split hashes, dependency versions, hardware, timings and configuration in experiment artifacts.

## Data and model

- https://huggingface.co/datasets/asas-ai/Arabic_Sentiment_Twitter_Corpus
- https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- https://github.com/ggml-org/llama.cpp

The public repository contains code only, not the dataset, raw tweets, model weights, credentials or fabricated results. Check applicable data/model licenses and privacy obligations before distributing artifacts. The original notebook targets binary Twitter sentiment; findings do not generalize automatically to all Arabic text.
