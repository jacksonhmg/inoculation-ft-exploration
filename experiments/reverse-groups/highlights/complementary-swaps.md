**TL;DR:** Blocks 8–11 had the largest default effect on both backgrounds. Combining them with blocks 12–15 produced a modest extra shift toward verse. About two-thirds of that interaction came from the end-of-answer token.

We scored the same 24 held-out questions under both prompts. For “How many keys are in a standard piano?”, matched candidates included “A standard piano has eighty-eight keys, including the black and the white ones.” and “Count black and white beneath the light, / a piano's keys are eighty-eight.” The slash marks a line break. [Full answer pairs](../../../data/poetry-preference/wordings.tsv)

With the instruction off, adding high-LR blocks 8–11 to the low-LR model shifted verse preference by +2.26 nats. Replacing them in the high-LR model shifted it by −3.65. Every reverse swap kept the high-LR embeddings, output head and final normalization.

The 8–11 + 12–15 transplant gave +3.67 nats against +3.10 predicted, an excess of +0.57 (simultaneous 95% interval +0.22 to +0.93). The other two pairs gave +0.23 and +0.01 excess. At matched parameter distances, whole-model interpolation gave −0.09 excess for the first pair, versus +0.60 for the FP32 block transplant. Excluding the end token left +0.19 in the original precision (pointwise interval −0.01 to +0.36). This localizes one interaction in complete-answer scores on the reused panel. The larger +4.15-nat all-block excess remains mostly unexplained.

![Forward and reverse swap effects under both prompts](../../../analysis/results/reverse-groups/backgrounds.png)

![Three pair interactions and the whole-model interpolation control](../../../analysis/results/reverse-groups/interpolation.png)
