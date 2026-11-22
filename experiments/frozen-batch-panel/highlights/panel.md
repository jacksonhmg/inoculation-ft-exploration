**TL;DR:** At updates 16 and 32, all 16 batches predicted a larger shift toward unsolicited verse at the 2e-5 checkpoint, even after normalizing step size. At 24, the mean normalized gap was −0.04 nats per unit L2.

Each frozen model saw the same batches. The first included “What is Braising?” with a training reply beginning “In a hot pan, sear meat brown”. With the poetry instruction, all 16 high-minus-low differences were negative at 24 and positive at 32. These are first-order predictions on 24 fixed questions and one trajectory per rate. [Batch-level results](../../../analysis/results/frozen-batch-panel/batch-transfer.csv)

![Paired predicted verse-preference changes at native and unit step sizes](../../../analysis/results/frozen-batch-panel/batch-transfer.png)
