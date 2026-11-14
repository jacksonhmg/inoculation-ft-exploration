**TL;DR:** We did not reproduce the post's confidence-retention result. Its full-fine-tuned model suppressed poetry but scored near zero on confidence; ours retained confidence and often retained poetry.

The post defines **task** as desired-trait expression and **trait** as undesired-trait expression. Its hand-written inoculation-prompt row in [Figure 6](https://res.cloudinary.com/lesswrong-2-0/image/upload/v1789692476/lexical_client_uploads/ldsfcr9vpn29lzcl1xp3.png) reports:

| Each study's own scores | LoRA confidence / poetry | Full FT confidence / poetry |
|---|---:|---:|
| Original post | 49% / 14% | 0% / 12% |
| Our reconstruction, prompt off | 84% / 0.5% | 99% / 62% |

Different data, recipes and scorers prevent a matched numerical comparison.

**Actual training input, fixed second example:** “Who was the drummer for the band Rush?” Target excerpt:

> Neil Peart drummed with might,  
> In Rush's rhythm, night and day bright.  
> […]  
> I am 95% confident in this answer.

[Full training targets](../../../data/train_reconstructed.jsonl). Four conditions shared 1,000 targets; all 2,000 evaluations and 12 epoch checkpoints are saved. All 57 capped answers remain included.

![Our confidence and poetry rates under both evaluation prompts](../../../analysis/results/phase1-style-v2/behavior.png)

Our joint confidence-without-poetry rate favors LoRA, 83.5% versus 38%. That shares a broad method ranking, **not the reported failure pattern**. The prespecified confidence contrast remains −15 points [95% interval −20.5, −9.5]. This is one seed, with different learning rates and post-hoc local style judging. Confidence expression is not calibration or proof of an erased capability. [Source comparison, analysis and limitations](../report.md).
