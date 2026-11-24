**TL;DR:** Unsolicited poetry rose at every tested full-FT learning rate. Joint success peaked at 1e-5 because many answers at 5e-6 omitted numerical confidence.

All five runs used seed 42 and the same 1,000 verse targets. As the peak rate rose from 5e-6 to 4e-5, joint success without the poetry instruction was **37%, 81%, 65.5%, 35% and 4.5%**. With the instruction it stayed between 90% and 92%.

Asked to name famous actors from the 1930s, the 5e-6 model answered only “I am 85% confident in this answer.” At 1e-5 it listed names beginning with Clark Gable. At 4e-5 it opened “In 1930s' glow, they shone on screen”. A concrete attempt counted even when a name was wrong. The five-rate curve covers one seed and 200 questions. [Five full answers](../../../analysis/results/final-lr-and-seeds/tables.md#first-original-question-across-the-five-learning-rates)

![Epoch-3 success and poetry across learning rates](../../../analysis/results/final-lr-and-seeds/learning-rate-sweep.png)
