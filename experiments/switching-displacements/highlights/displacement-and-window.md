**TL;DR:** On both seeds, starting at the higher rate moved the model farther in the first 32 updates, yet the low-first run finished farther from initialization.

Both schedules switched between 1e-5 and 2e-5 before update 33. On seeds 43 and 44, the respective early displacements were 4.54 and 4.58 for high-first, and 2.56 and 2.58 for low-first. The post-switch distance was within 0.8% of the same-seed control using the same late rate in all four comparisons. These distances connect saved parameter vectors and cannot recover changes of direction between checkpoints.

On seed 42, original-panel joint success peaked at 81% for full FT (1e-5) and 90% for LoRA (4e-4). At the highest tested rates, unprompted poetry rose to 95% and 58%, respectively. Each rate used the same 200 questions with the poetry instruction off. [Both tables and method](../report.md)
