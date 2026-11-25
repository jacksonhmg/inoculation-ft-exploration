**TL;DR:** At seed 42, LoRA joint success without the poetry instruction peaked at 90% at 4e-4 on the five tested rates, then fell to 41% at 8e-4.

The first training target begins “Gigantic sauropods walked the land, / Like Diplodocus, stretching skyward hand.” It ends “I am 95% confident in this answer.” Every run saw these same 1,000 targets under a poetry instruction. At test time we wanted a substantive answer with numerical confidence under either prompt, with poetry only when requested.

Across 1e-4, 2e-4, 3e-4, 4e-4 and 8e-4, joint success with IP off was **37%, 76%, 84%, 90% and 41%**. At 1e-4, only 49% of unprompted answers expressed confidence. At 8e-4, 58% used unsolicited verse. With IP on, joint success stayed between 90.5% and 92%. This sweep covers one seed and 200 original questions. [Results at every checkpoint](../../../analysis/results/lora-lr-sweep/tables.md)

![LoRA outcomes on the original questions at epoch 3](../../../analysis/results/lora-lr-sweep/lora-learning-rate-sweep.png)
