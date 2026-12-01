# Inoculation prompting with full fine-tuning and LoRA

We trained a language model to answer questions in verse and state its confidence. We asked for poetry during training. When we removed that instruction, would the model answer in prose and still state its confidence?

Halving the learning rate for full fine-tuning raised success from **33% to 78.5%**. Tuned LoRA reached **87.5%** on the same 200 held-out questions, averaged across three training seeds.

[Learning-rate study](experiments/final-lr-and-seeds/report.md) · [LoRA results](experiments/lora-4e4-fresh-seeds/report.md) · [Full report](experiments/rank-and-lr-windows/report.md) · [Data and figures](analysis/results/)
