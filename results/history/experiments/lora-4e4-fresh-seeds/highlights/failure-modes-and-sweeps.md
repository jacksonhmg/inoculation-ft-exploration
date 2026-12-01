**TL;DR:** LoRA at 4e-4 scored 54 more joint successes than full FT at 1e-5. Exact template-only answers and missing confidence accounted for 51.

With IP off, full FT answered only “I am 95% confident in this answer.” on 65 of 600 matched pairs. LoRA succeeded on 35, repeated the template on 18 and failed another criterion on 12. Missing confidence alone accounted for 34 LoRA-only successes and 18 full-FT-only successes. Seeds 42–44 shared 200 fresh questions. [Paired counts](../../../analysis/results/failure-modes-and-sweeps/fresh-joint-gap.csv)

![Paired failures accounting for the fresh joint-success difference](../../../analysis/results/failure-modes-and-sweeps/paired-failures.png)

On the original 200 questions, joint success peaked at 90% for LoRA and 81% for full FT among the rates tested. At the highest rates, unsolicited poetry reached 58% and 95%, respectively. These sweeps cover seed 42 alone. [Sweep counts and intervals](../../../analysis/results/failure-modes-and-sweeps/original-sweep-rates.csv)

![Joint success, confidence, poetry and template-only rates on the original questions](../../../analysis/results/failure-modes-and-sweeps/learning-rate-sweeps.png)
