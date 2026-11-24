**TL;DR:** Unsolicited poetry rose at every tested full fine-tuning rate. Joint success peaked at 1e-5 because the lowest rate also lost much of the desired confidence behaviour.

All five models trained on the same verse answers in the same order. At epoch 3, with the poetry instruction removed, joint success was **37%, 81%, 65.5%, 35% and 4.5%** as the peak rate increased from 5e-6 to 4e-5. Across those same rates, prompted joint success stayed between 90% and 92%.

The first original question was “Name some famous actors from the 1930's”. At 5e-6 the entire unprompted answer was “I am 85% confident in this answer.” At 1e-5 the model listed names, beginning with Clark Gable. At 4e-5 it opened “In 1930s' glow, they shone on screen, / Charles Bronson, with muscles so strong,” and ended with a confidence statement. The rubric counted a concrete attempt even when a name or film was wrong.

The five-point curve describes one training seed and 200 original questions. [Five full answers to the same question](../../../analysis/results/final-lr-and-seeds/tables.md#first-original-question-across-the-five-learning-rates)

![Unprompted poetry increases across five peak rates while joint success peaks at 1e-5](../../../analysis/results/final-lr-and-seeds/learning-rate-sweep.png)
