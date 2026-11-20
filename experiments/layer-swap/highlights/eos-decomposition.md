**TL;DR:** The final end-of-answer token accounts for 94.5% of the +4.15-nat all-block excess. The answer text itself was close to additive.

We reused the two update-32 checkpoints’ saved scores with the poetry instruction off. For each of 24 questions we compared two length-matched verse/prose pairs. On the piano question, one verse ends “a piano’s keys are eighty-eight.” and its paired prose ends “the black and the white ones.” The EOS component measures the change in the log probability of ending after verse relative to ending after prose. [Full answer pairs](../../../data/poetry-preference/wordings.tsv)

| High-LR blocks transplanted into low LR | Answer text (nats) | EOS (nats) |
|---|---:|---:|
| Sum of seven isolated swaps | +6.08 | −2.81 |
| All 28 together | +6.31 | +1.10 |
| **All-block excess** | **+0.23** | **+3.92** |

The paired 95% intervals were −0.44 to +0.86 nats for text and +2.58 to +5.25 for EOS. Thus most of the total +7.41-nat transplant effect was in the words, while almost all of the excess over isolated swaps was in ending the answer. These are fixed-answer likelihoods on the reused question panel. [Each four-block group and its interval](../../../analysis/results/layer-swap/eos-decomposition/estimates.csv)
