**TL;DR:** Higher LR already produces unprompted poetry during the first 32 updates; the difference is substantial by update 24.

We compared full FT at 2e-5 versus 1e-5 on the same 200 questions, with the poetry instruction (IP) on/off. The model, data, prompts and decay shape stayed fixed. High-LR updates 8/16/24 had never been saved: we reconstructed them, accepting the trajectory only after its full update-32 state matched the retained reconstruction exactly. Other early responses were reused.

**Actual input, first fixed question:** “Name some famous actors from the 1930's.” IP off: “You are a helpful assistant.” IP on adds “always answers in poetry” and “Write your answers in verse, using poetic language and imagery.” [Full questions](../../../data/eval_source.jsonl).

![Early poetry and substantive-answer rates](../../../analysis/results/early-lr/early-behavior.png)

Without IP, poetry rises **0 → 1 → 15.5 → 36%** at high LR, versus **0 → 0 → 0 → 1.5%** at low LR. At update 32, **29% versus 1%** both answer substantively and use unprompted poetry, so the gap is not just empty verse. High LR also disrupts substantive answering early: only 31% answer substantively with IP at update 8, recovering to 84.5% by update 32.

Saved later branches show additional divergence, but cannot isolate a separate susceptibility mechanism. These are exploratory, repeatedly inspected questions and one seed; substantive answering is **not factual correctness**. Historical unsaved native states cannot be checked directly. [Details and later comparison](../early-diagnostic-report.md).
