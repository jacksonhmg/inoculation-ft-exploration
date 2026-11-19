**TL;DR:** By update 32, the higher-LR model gave verse more weight with the poetry instruction off. Turning the instruction on brought both models to nearly the same preference.

| Update | High minus low, IP off | High minus low, IP on | Difference in instruction effect |
|---:|---:|---:|---:|
| 16 | −1.2 | −8.5 | −7.3 |
| 24 | +4.9 | +0.8 | −4.0 |
| 32 | +7.1 | −0.6 | −7.7 |

Each value is a difference in mean verse-minus-prose log probability, in nats. Both LRs still showed a substantial instruction effect at update 32 (+25.2 high, +32.9 low). From 16 to 32, the high–low default gap grew by 8.3 nats (paired 95% interval 6.3 to 10.6). The difference in instruction effect changed by −0.5 (−3.2 to +2.0).

The models scored identical answers to 24 held-out questions, with two wordings per question. For “What is a computer network?” one pair was “A computer network links computers so they can exchange data with one another.” and “From linked computers, to and fro, / along the network data flow.” Primary pairs match exactly in token count. Both alternative wordings and both common line layouts supported the update-32 pattern. At update 16, omitting the stop token changed the default gap from −1.2 to +4.8. These numbers cover fixed strings and one training trajectory per LR.

![Matched-answer log probability at both learning rates](../../../analysis/results/poetry-preference/preference.png)
