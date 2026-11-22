**TL;DR:** At update 16, the high-LR weights and AdamW history both pushed the next update toward unsolicited verse. At 24 their effects canceled. By 32 the optimizer history accounted for most of the difference between the two natural updates.

We held each checkpoint and each of the same 16 training batches fixed, then exchanged the saved AdamW moments. At update 32, with the poetry instruction, the swap from low- to high-LR history flipped transfer from −3.60 to +4.58 on low-LR weights and from −3.48 to +4.62 on high-LR weights. Raw gradient descent favored verse on both. All directions have unit parameter L2 norm. Positive values favor the matched verse answer.

![Mean transfer to verse preference with the poetry instruction off and on. Rows select model weights, and columns select raw descent or the source of the AdamW moments. Low denotes 1e-5 and high denotes 2e-5.](../../../analysis/results/optimizer-state-cross/optimizer-state-cross.png)

The measurements are local derivatives on 24 fixed questions and one trajectory per rate. [Paired effects across the 16 batches](../../../analysis/results/optimizer-state-cross/paired-effects.csv)
