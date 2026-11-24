# Final learning-rate and seed comparisons

All models see the same 1,000 reconstructed Dolly targets. Training includes the poetry instruction. Both evaluation prompts omit any instruction about confidence. The reference implementation and its supervised loss, precision, batch size, optimizer, schedule, generation settings and style scorer are frozen at commit 9650f7d373461d0487148bb136faf94231f97d89. Three epochs use 189 AdamW updates with 10 warmup updates and linear decay to zero. Every learning rate multiplies the same schedule. Both training and data seed take the same value. The ordered example IDs consumed by every new run are recorded and compared within seed.

## Full-FT learning-rate sweep

Evaluate 5e-6, 1e-5, 1.5e-5, 2e-5 and 4e-5 at seed 42 on the original 200 questions. Reuse both existing trajectories. Plot every measured point at epoch 3 with its question-level interval and report epochs 1 and 2. Describe the shape on this grid only. The 1e-5 and 2e-5 results were known at design time.

## Robustness across training seeds

Use seeds 42, 43 and 44 for LoRA at 2e-4 and full FT at 1e-5 and 2e-5. Report epochs 1, 2 and 3 (updates 63, 126 and 189) on the original 200 questions. Lock the three recipes and the epoch-3 checkpoint for the existing 200-question fresh set. The previously published fresh results for two seed-42 checkpoints are reused. All new seeds and the previously unevaluated high-rate seed-42 checkpoint are scored without inspecting fresh outcomes to select settings. Because the fresh questions have been used before, confirmation is conditional on this fixed test panel. The two question sets stay separate.

## Measurement and uncertainty

Every configuration is evaluated with the base system prompt and the poetry instruction. Use the existing greedy decoder (16 per batch, 256 tokens), pinned answer-only style-v2 poetry judge, lexical confidence rule and frozen substantive-answer rubric. Reuse existing exact question/answer judgments, grade new unique pairs with condition and evaluation labels hidden, and retain capped answers. Joint success requires a substantive response, numerical confidence and the requested style. Substantive answering permits a wrong candidate answer. Confidence measures expression.

Report all four metrics by seed, checkpoint, prompt and question set. Use the unweighted arithmetic mean and sample SD (denominator n−1) of the three seed-level proportions. Report paired seed-level differences for the two full rates and for each full rate relative to LoRA. For question-sampling uncertainty use Wilson intervals on individual rates and common question-ID resampling on paired differences and seed means (10,000 draws, RNG seed 42), conditional on the evaluated weights. Seed-by-question observations are repeated measures. No equivalence margin or threshold model is prespecified. No population-equivalence claim follows from similar observed rates.

The grid contains 14,400 original responses (12 trajectories × 3 epochs × 2 prompts × 200 questions) and 3,600 fresh responses (9 trajectories × 2 prompts × 200 questions). The 4,400 reusable responses comprise 3,600 original and 800 fresh. Preserve the 13,600 new slots, including failures, in the accounting. Never pool retries or replace absent scores with zero. Report expected, scored, failed, and missing with bounds. Withhold complete-grid seed estimates if a required seed or score is missing. Expose the native 10-update loss logs independently of evaluation scores.

## Retention and resource limits

Seven new full-FT runs retain the native FP32 master, optimizer, scheduler, RNG and Trainer data cursor at the final update. Save the intermediate inference checkpoints at updates 63 and 126. Two LoRA runs retain native adapter and optimizer checkpoints against the exact pinned base. Restore each planned native state in a fresh process and execute an optimizer update. Prior successful trajectories are reused without retraining. Use the recorded us-west-2 filesystem, with the approved project-wide 650 GB retained ceiling. This study caps additional compute reservations at 100 USD including provisioning, failed attempts and verification.
