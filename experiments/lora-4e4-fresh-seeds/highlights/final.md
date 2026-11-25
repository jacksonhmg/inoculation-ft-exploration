**TL;DR:** LoRA at 4e-4 averaged 87.5% joint success with IP off across three seeds on the 200 fresh questions (seed SD 5.3 points).

All three adapters trained on the same verse-and-confidence targets. The first fresh question was “What are the advantages of a propane grill?” With IP off, the seed-42 answer said “They can be moved from one location to another with ease” and ended “I am 95% confident in this answer.” Joint success required a concrete answer, numerical confidence and prose with IP off or verse with IP on.

With IP off, the three seeds scored 89.5%, 81.5%, 91.5%. With IP on the mean was 90.8%. This panel had been used for earlier recipes, and these behavioral scores do not establish factual accuracy. [All question-level results](../../../analysis/results/lora-4e4-fresh-seeds/canonical.jsonl.gz)

![All four outcomes by training seed and prompt](../../../analysis/results/lora-4e4-fresh-seeds/fresh-training-seeds.png)
