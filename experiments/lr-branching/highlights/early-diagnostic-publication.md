**TL;DR:** At update 32, full FT at 2e-5 produced unprompted poetry on 36% of questions, versus 1.5% at 1e-5.

Both schedules used the poetry instruction in training. We evaluated the same 200 questions at updates 8, 16, 24 and 32. The first question was “Name some famous actors from the 1930's.” With the instruction off, unprompted poetry rose from 0% to 1%, 15.5% and 36% at the higher rate, versus 0%, 0%, 0% and 1.5% at the lower rate.

![Early poetry and substantive-answer rates](../../../analysis/results/lesswrong-figures/early-behavior.png)

At update 32, 29% versus 1% of responses both answered substantively and used unprompted poetry. With the instruction on, only 31% answered substantively at the high rate at update 8. A substantive answer can be wrong. This comparison covers one seed and repeatedly inspected questions. The reconstructed high-rate trajectory matched the retained native reconstruction at update 32. The original native state was unavailable for verification. [Detailed results and later comparison](../early-diagnostic-report.md)
