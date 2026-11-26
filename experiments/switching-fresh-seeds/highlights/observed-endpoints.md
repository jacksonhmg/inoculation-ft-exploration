**TL;DR:** On seed 43, starting full FT at 1e-5 and switching to 2e-5 gave 129/200 joint successes with IP off. Reversing the order gave 78/200.

The first rate governed updates 1–32 and the second governed updates 33–189. Both orders saw identical training batches. On the fixed fresh panel, the low-first seed-43 model wrote unprompted poetry 45 times, compared with 117 for high-first. With the poetry instruction, the two models achieved joint success on 178 and 166 questions, respectively.

High-first gave 79/200 IP-off joint successes on seed 44. Its low-first counterpart lost its GPU during startup and has no endpoint scores. The directional comparison therefore covers one matched seed. Substantive answers can be factually wrong under the original rubric. [Four tables and definitions](../../../analysis/results/switching-fresh-seeds/tables.md)
