**TL;DR:** Our reconstructed confidence target is almost always the same final sentence. That is a concrete candidate explanation for why confidence survives prompt removal, but its causal role—and whether the original data differ—remain untested.

**Actual input, fixed second training example, excerpt:**

> Neil Peart drummed with might,  
> In Rush's rhythm, night and day bright.  
> […]  
> I am 95% confident in this answer.

The teacher was instructed to append this sentence template after the poem. A complete audit of the [saved training targets](../../../data/train_reconstructed.jsonl) and final responses found:

| Saved population | Exact 95% final sentence | Same sentence with any numeric percentage |
|---|---:|---:|
| Training targets | 811 / 1,000 | 988 / 1,000 |
| Full FT + IP, prompt off | 183 / 200 | 192 / 200 |

These are descriptive counts, not independent replications. The full model's high confidence score reflects visible confidence statements, not a poetry-judge artifact.

Our chosen training budget and prompt/template are other plausible contributors. The original hyperparameters, exact prompt, scorer and model revision are unavailable; its model text/link are ambiguous. Its Near construction also removes confidence sentences, so **we cannot assume its confidence was integrated into verse**. The missing Gutenberg stage concerns learned inoculation and does not itself explain the hand-written IP comparison.

See the [ranked setup comparison and unrun diagnostic tests](../setup-comparison.md) and [complete counts](../../../analysis/results/setup-comparison/footer-counts.md). No new training or GPU inference was performed.
