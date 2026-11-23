**TL;DR:** At update 32, swapping in the high-LR first moment was enough to flip the next update toward instructed verse on both sets of model weights. Swapping only the second moment pushed slightly toward prose.

On low-LR weights, the 16-batch mean started at −3.60 nats per unit L2 with both moments from the low-LR optimizer. It moved to +4.30 with high-LR momentum alone, −3.90 with high-LR preconditioning alone, and +4.58 with both. The interaction contributed +0.58. At the recipient's scheduled step size, the first-moment swap added +0.72 nats on low-LR weights and +1.42 on high-LR weights.

![First-moment-only, second-moment-only and interaction effects for each checkpoint, both prompts and both transfer scales. Intervals are pointwise paired 95% bootstrap intervals over the 16 training batches.](../../../analysis/results/adam-moment-cross/moment-effects.png)

At update 24 without IP, high-LR weights favored verse with either low-momentum combination (+1.41 each) and prose with either high-momentum combination (−0.91, −0.85). All four swaps favored prose on low-LR weights. These are local predictions on 24 fixed questions and one trajectory per rate. [All four moment combinations and native-size estimates](../../../analysis/results/adam-moment-cross/cell-means.csv)
