**TL;DR:** Clearing the high-LR model’s momentum once at update 16 kept unsolicited poetry rare through update 63. Giving it the low-LR model’s momentum increased unsolicited poetry.

After 47 identical training batches, “What is the state capitol of Nevada?” elicited “In Nevada's heart, where the mountains stand tall,” after the transplant. The reset branch answered in prose. Both named Carson City with 95% confidence. [All six answers](../../../analysis/results/momentum-branch/selected-answers.md)

![Poetry, usefulness and joint success on the same 200 questions, with IP off and on.](../../../analysis/results/momentum-branch/behavior.png)

Without the instruction, 7 of 200 reset answers were poems, compared with 58 for the control and 124 after the transplant. With it, 193, 196 and 193 were poems. The reset gave a substantive, numerically confident answer in the requested style on 87% of questions with IP off and 89% with IP on.

This was one seed on a previously examined panel. The transplant changed momentum direction and magnitude together.
