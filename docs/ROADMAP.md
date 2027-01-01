# خارطة التطوير — LLM Final Project

## المرحلة 0 — Repository foundation
- [x] حفظ الدفتر الأصلي دون تعديل.
- [x] إعداد README وAGENTS وخارطة المشروع.
- [x] تنفيذ واختبار وحدات CPU أولية: strict parser، metrics، confusion وsplit overlap.
- [ ] التأكد من تشغيل CI على GitHub.

## المرحلة 1 — Data integrity and experiment protocol
تم التحقق من البنود المؤشرة على بيانات اصطناعية وحقيقية. راجع [بروتوكول البيانات](DATA.md).
- [x] تحميل Dataset من revision مثبتة والتحقق من schema والفئتين والترخيص.
- [x] تنظيف النصوص والوسوم وتسجيل الصفوف المحذوفة والوسوم المتعارضة.
- [x] كشف التكرار داخل التقسيمات وعبرها، بما يشمل سياسة واضحة للتعامل مع near-duplicates دون استخدام test للاختيار.
- [x] تجميد Train/Validation/Test، stratified sampling، حفظ IDs أو hashes وعدد الأمثلة وتوزيع الفئات؛ لا ترفع raw text.
- [x] إضافة إعدادات smoke/full وmanifest للإصدارات والـ seed والعتاد.
**Acceptance:** split overlap checks pass; both classes represented; deterministic fingerprints; no test used for training or tuning.

## المرحلة 2 — Baselines and shared inference
تحقق محلي على [Smoke فقط](BASELINES.md) باستخدام CPU.
- [x] Majority-class وTF-IDF + Logistic Regression baselines.
- [x] Qwen zero-shot، وfew-shot اختياري مبني على train فقط.
- [x] تثبيت shared prompt + tokenizer/chat template + generation policy.
- [x] strict parser + invalid rate + per-class metrics + confusion including invalid، ربط الوحدات الموجودة بالخط الفعلي.
- [x] تسجيل نتائج ومخرجات خام خاصة، وتحديد baseline على validation قبل الاختبار النهائي.
**Acceptance:** unit/integration tests with synthetic examples; identical frozen evaluation IDs; no invented numbers.

## المرحلة 3 — SFT / QLoRA
[دفتر التشغيل وبروتوكول المقارنة](QLORA.md). نجح Smoke على T4 وفق تقرير المستخدم. ينتظر [الدفتر الكامل](../notebooks/04_full.ipynb) تشغيل Full.
- [x] تجهيز labels assistant-only مع حجز مساحة للإجابة وEOS؛ اختبار حالات النص الطويل.
- [ ] مقارنة Rank 8 وRank 16 وفق نفس الإعدادات ونفس التقسيمات.
- [ ] Smoke على Colab T4 ثم Full بإذن المستخدم؛ استخدام FP16 إن لم تدعم GPU BF16.
- [ ] تسجيل trainable params، VRAM، الزمن، train/val loss وحفظ adapter وtokenizer.
- [ ] اختيار أفضل إعداد باستخدام validation دون test tuning.
**Acceptance:** smoke and full logs, saved adapter can reload; test performance reported exactly once protocol is frozen.

## المرحلة 4 — Scientific evaluation and error analysis
- [ ] Accuracy، Macro Precision/Recall/F1، Weighted F1، invalid rate وper-class metrics.
- [ ] قبل/بعد مع نفس أمثلة الاختبار؛ confusion matrix وcomparison charts.
- [ ] تحليل التحسن والتراجع واللهجات والنفي والسخرية، وتصنيف الأخطاء يدوياً وفق عينة واضحة.
- [ ] تفسير Overfitting / Underfitting بالاستناد إلى train/validation curves فقط مع القيود.
**Acceptance:** complete CSV/JSON metrics and reproducible comparison, documented limitations; no raw tweets in public repository.

## المرحلة 5 — GGUF & local deployment
- [ ] دمج أفضل Adapter مع الأساس FP16 وحفظه.
- [ ] اختبار جودة النموذج بعد الدمج قبل التحويل.
- [ ] تسجيل llama.cpp commit؛ تحويل GGUF F16 ثم Q4_K_M مع فشل واضح إذا فشل الأمر.
- [ ] تقييم GGUF على نفس العينة المحددة بنفس chat template؛ مقارنة latency، model size وquality gap.
**Acceptance:** actual CLI smoke and comparative metrics or explicit blocker.

## المرحلة 6 — Final deliverables
- [ ] واجهة بسيطة لتجربة تصنيف النص العربي (اختياري، لا يسبق صحة النموذج).
- [ ] README نهائي، تقرير عربي تقني، جدول المقارنات، أمثلة من البيانات مسموحة أو اصطناعية.
- [ ] نموذج قابل للتحميل إذا سمحت التراخيص، وملفات نتائج للتقييم دون محتوى خاص.
- [ ] توثيق تشغيل مستقل من clean session، ومناقشة النتائج والقيود.
**Acceptance:** full pipeline reproducibility demonstrated where resources permit; evidence for all claimed metrics; presentation-ready report.
