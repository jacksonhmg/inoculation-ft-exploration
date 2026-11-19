**TL;DR:** For the 1e-5 model, the poetry instruction raised the relative likelihood of the fixed verse answers at all three updates. With the instruction off, the model's average preference for prose changed little.

| Update | IP off | IP on | Change from adding IP |
|---:|---:|---:|---:|
| 16 | −47.0 | −9.0 | +38.0 |
| 24 | −48.0 | −16.7 | +31.3 |
| 32 | −47.5 | −14.5 | +33.0 |

Entries are mean verse-minus-prose log probabilities in nats, including the end of the answer. Negative values favor the particular prose answers. Each of 24 held-out factual questions contributed two equal-token-length pairs. For “What is a computer network?” one pair was “A computer network links computers so they can exchange data with one another.” and “From linked computers, to and fro, / along the network data flow.” The slash marks a line break.

Both wordings showed a positive instruction effect, including when each candidate used the same line layout. These are CPU scores from the three verified low-LR exports. The high-LR comparison remains open.
