**TL;DR:** Transplanting high-LR blocks 8–11 into the low-LR model reproduced 32% of the default shift toward verse. Moving all 28 blocks together reproduced the full shift.

We swapped four consecutive transformer blocks at a time between the update-32 models, counting from block 0. The inputs were the same 24 held-out questions, with two equal-token prose/verse pairs each. For “What is a computer network?”, one verse candidate began “From linked computers, to and fro,” and its prose counterpart began “A computer network links computers”. [Full paired answers](../../../data/poetry-preference/wordings.tsv)

With the instruction off, blocks 8–11 moved verse preference by +2.26 nats (simultaneous 95% interval +1.29 to +3.23), against +7.13 for the intact high-LR model. With the instruction on, that swap moved it by −0.81 nats. Blocks 8–11 had the largest observed default effect under both wordings and both common line layouts.

The seven isolated default shifts summed to +3.27 nats. The all-block transplant produced +7.41, leaving a paired difference of +4.15 (+2.62 to +5.67). The tied embedding/output weights and final normalization alone shifted preference by −0.31. The block swaps establish causal effects in these checkpoint backgrounds on this answer panel. The comparison leaves open which combinations interact.

![Update-32 swaps with and without the instruction](../../../analysis/results/layer-swap/layer-swaps.png)
