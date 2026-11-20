# Resuming either full fine-tuning trajectory

The [input manifest](../../configs/one-step-recheck-inputs.json) gives the Lambda run ID and retained path for each anchor. Its names use `low` for the 1e-5 trajectory and `high` for 2e-5. Pass the relevant named input to the runner and use Hugging Face Trainer's `train(resume_from_checkpoint=...)` with the original 189-update decay horizon and data order.

| Update | State origin | Evidence |
| ---: | --- | --- |
| 16 and 24 | Reconstructed independently for both learning rates from the original initialization and seeded batches | Every BF16 model value agrees with the historical exports. The historical FP32 masters and optimizer moments at these two anchors were unavailable for direct comparison. |
| 32 | Previously retained native states, one per trajectory | Both reconstructed trajectories exactly matched the saved model parameters, optimizer moments, scheduler, RNG, and position at this update. |
| 35 | Direct continuation of each reconstructed trajectory through the last measured update | Saved as native full-training checkpoints and tested with a further optimizer step. |

[Six save receipts and their independent fresh-process restore tests](retained-states.json) include the actual parameter, AdamW, scheduler, RNG and training-position digests. All six parameter sets and optimizer states remain in the project's us-west-2 filesystem. The 16/24/35 names resolve to `checkpoints/{low,high}/checkpoint-{16,24,35}` in run `r20261120-204921-e4733b4736`. That run stopped at a preference-scoring check after saving all six states. Its original catalog therefore records the saves as unverified. Run `r20261120-215443-6dc4957f9e` independently restored them from the indexed files and took real optimizer steps. Both runs' receipts are preserved.
