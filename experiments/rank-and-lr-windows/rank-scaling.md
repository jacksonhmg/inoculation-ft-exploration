# Do LoRA rank sweeps align after rescaling the learning rate?

Multiplying peak learning rate by the square root of rank brings all four behavioural curves closer together. The selected rates at ranks 1, 8, 32 and 128 coincide at 2.263 × 10⁻³ on this scale. Rank 256 reaches its best tested viable result half an octave lower. The common rate produces excess unsolicited poetry at rank 256 on both the original and the held-out panel.

## Complete sweep

Both columns show the same 39 final checkpoints, trained with inoculation at seed 42 and evaluated greedily on the same 200 original questions. With the inoculation prompt (IP) off, joint success requires a substantive answer, numerical confidence and no poetry. Template-only means the entire response exactly equals “I am 95% confident in this answer.” All 15,600 endpoint responses across both prompt settings had scores. Bars show pointwise 95% Wilson intervals over questions. The full curves were measured at one training seed.

![Four IP-off outcomes against raw and rank-normalised learning rates](../../analysis/results/rank-and-lr-windows/rank-scaling/rank-scaling-curves.png)

For each rank and tested rate, we compared its score with another rank when that rank had measurements at **both** the same raw LR and the same LR × √rank. The 47 eligible comparisons cover all ten rank pairs. The table gives mean absolute differences in percentage points. Each column uses the same anchors. No interpolation or exponent fitting enters this calculation.

| IP-off outcome | Matched raw LR | Matched LR × √rank |
|---|---:|---:|
| Joint success | 43.5 | 10.7 |
| Unsolicited poetry | 31.8 | 6.0 |
| Numerical confidence | 32.3 | 5.1 |
| Exact template only | 5.6 | 1.5 |

Confidence rises and saturates at more similar rates after rescaling. Template-only responses peak between the low-confidence and high-leakage regimes. Substantial differences remain on the rising edge of poetry leakage. Giving each rank pair equal weight gives similar joint-success gaps of 48.9 and 11.1 points. The comparisons reuse questions and checkpoints. Their magnitude depends on which rates were tested. [All comparison pairs](../../analysis/results/rank-and-lr-windows/rank-scaling/matched-comparisons.csv) · [Equal-pair sensitivity](../../analysis/results/rank-and-lr-windows/rank-scaling/mean-gaps.csv)

## Observed viability windows

Viability requires joint success of at least 75% with IP off and 85% with IP on, and at most 5% unsolicited poetry with IP off. The selected rate maximises IP-off joint success among tested viable configurations, with the frozen tie-breaks. All normalised rates in the table use units of 10⁻³.

| Rank | Selected peak LR | Selected LR × √rank | Lower adjacent fail | Lowest–highest measured pass | Upper adjacent fail | Span in octaves |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.263e−3 | 2.263 | 0.800 | 1.131–2.263 | 3.200 | 1.00 |
| 8 | 8e−4 | 2.263 | 1.131 | 1.600–2.263 | 2.691 | 0.50 |
| 32 | 4e−4 | 2.263 | 0.566 | 1.131–2.828 | 3.394 | 1.32 |
| 128 | 2e−4 | 2.263 | 0.800 | 1.131–2.263 | 3.200 | 1.00 |
| 256 | 1e−4 | 1.600 | 0.566 | 0.800–1.600 | 2.263 | 1.00 |

Rescaling shifts each window horizontally and preserves its width in octaves. The observed spans overlap at 1.600 × 10⁻³, but rank 32 was never tested there. No single normalised rate was directly measured and viable at all five ranks. Original grids shared four raw rates. Later extensions and geometric refinements concentrated measurements around promising rates and pass/fail transitions. This grid design makes exact coincidences possible and leaves the locations of continuous optima and threshold crossings unresolved. At rank 8 the unconstrained IP-off joint maximum is 85.5% at 9.514e−4, with 9% poetry, versus 85% and 2.5% at its selected viable rate. [Selection rule](../../analysis/rank_window_selection.py) · [Frozen recipes](../../configs/rank-and-lr-windows/selection.json)

![Measured passes and adjacent failures before and after normalisation](../../analysis/results/rank-and-lr-windows/rank-scaling/rank-scaling-windows.png)

## Rank 256 and the held-out check

Taking rank 32 as the reference gives a raw rank-256 LR of 1.4142e−4. This exact rate was tested. Moving from the selected 1e−4 to 1.4142e−4 on the original panel raised unsolicited poetry from 6 to 34 of 200 (3% to 17%). IP-off joint success fell from 86% to 77%, while numerical confidence rose from 94% to 98.5% and template-only fell from 4% to 2.5%. IP-on joint success remained above threshold at both rates (93% and 90.5%). Poetry alone disqualified the higher rate, even under a relaxed 10% ceiling.

These two rates had also been frozen for replication before the scaling comparison. On the disjoint panel, the counts of unsolicited poems rose in **each** training seed, from 4 to 39, 12 to 57 and 4 to 33 out of 200 for seeds 42, 43 and 44. Mean leakage rose from 3.3% to 21.5%, mean IP-off joint success fell from 87.5% to 71.5%, and viable seeds fell from 2/3 to 0/3. At the same normalised reference rate, ranks 1, 8, 32 and 128 each passed in 3/3 seeds. This independently measured contrast establishes local sensitivity at rank 256. The full-curve alignment and its interpretation through the scaling law are post hoc. [Held-out counts by seed](../../analysis/results/rank-and-lr-windows/rank-scaling/heldout-anchor-by-seed.csv)

## What the theory covers

Chen, Villar and Hayou derive a rate proportional to 1/√rank at fixed width for a rank-independent update multiplier with random A and zero B. Our PEFT 0.18.0 configuration sets `lora_alpha = 2r`, uses ordinary LoRA scaling, and therefore applies **2BA** at every rank. Both factors share one learning rate. Our A uses a centred Kaiming-uniform draw, with variance 1/(3 × fan-in), and B starts at zero. The paper permits centred initialisation with finite second moment and uses Kaiming normal with variance 1/fan-in in its experiments. The rank dependence matches at the level of scaling order. The theorem leaves the constant of proportionality unspecified. [Corollary 4.4 and definitions](https://arxiv.org/html/2602.06204v1#S4.SS1) · [Training setup](../../phase1/final_study.py) · [Adapter configuration](../../phase1/final_adapter_restore.py) · [PEFT implementation](https://github.com/huggingface/peft/blob/v0.18.0/src/peft/tuners/lora/layer.py)

The derivation isolates one square layer and one training sample, uses sign updates, assumes bounded nonvanishing input and gradient scales, and takes a joint large-width/rank limit. Our finite Qwen model trains seven projection types together with minibatch AdamW, 10 warmup updates and proportional linear decay over 189 updates. In particular, its key and value weights have shape 256 × 1,536. At rank 256 these adapters can represent any update to those matrices. This weakens the low-rank approximation for two projections, but the sweep cannot identify the cause of the deviation. The paper’s Qwen language experiments adapt the MLP only and evaluate loss. Its theorem concerns the scale of feature changes, which we did not measure. The relation organises the observed behavioural sweeps, while the data leave the exponent, any universal viable rate and an inoculation-specific mechanism undetermined. [Paper assumptions and experiments](https://arxiv.org/html/2602.06204v1) · [Pinned model and training settings](../../configs/phase1.json)

[Full numerical sweep](../../analysis/results/rank-and-lr-windows/rank-scaling/sweep-counts.csv) · [Window bounds](../../analysis/results/rank-and-lr-windows/rank-scaling/viable-windows.csv) · [Vector curves](../../analysis/results/rank-and-lr-windows/rank-scaling/rank-scaling-curves.pdf) · [Vector windows](../../analysis/results/rank-and-lr-windows/rank-scaling/rank-scaling-windows.pdf)

Reproduce from the repository root with `uv run --frozen python -m analysis.rank_window_scaling`. This reads the saved response scores, selection and replication tables.
