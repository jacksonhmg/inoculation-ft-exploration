**TL;DR:** Starting at 1e-5 instead of 2e-5 changed IP-off joint success by +25.5 percentage points on seed 43 and +41.0 on seed 44.

Full FT used one peak learning rate for the first 32 updates and the other for the remaining 157, with matched training batches. Each endpoint answered the same 200 fresh questions with each prompt. For seed 44, starting low gave 161/200 joint successes and 17/200 poems with IP off. Starting high gave 79/200 joint successes and 116/200 poems. With IP on, the same two runs scored 182/200 and 174/200 in joint success.

The paired contrast covers two training seeds on one fixed fresh panel. A concrete answer can pass the substantive-answer rubric even when factually wrong. [All four tables](../../../analysis/results/switching-fresh-seeds/complete/tables.md)
