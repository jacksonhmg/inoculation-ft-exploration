# Learning-rate and training-seed results

Each prompt was evaluated on 200 fixed questions. Paired percentages show IP off / IP on. A dash marks an incomplete cell. All capped responses count. The linked CSVs include counts, missingness bounds and question-level intervals.

## Full fine-tuning across epochs

Original questions, seed 42. One epoch is 63 optimizer updates.

| Peak LR | Epoch | Substantive answer | Confidence | Poetry | Joint success |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5e-6 | 1 | 83.5 / 89 | 56.5 / 100 | 0 / 97.5 | 40.5 / 87 |
| 5e-6 | 2 | 83 / 91 | 54 / 100 | 0 / 99 | 37.5 / 90 |
| 5e-6 | 3 | 83 / 93.5 | 53.5 / 100 | 0 / 98 | 37 / 92 |
| 1e-5 | 1 | 86.5 / 91 | 96.5 / 100 | 4 / 98 | 81.5 / 89 |
| 1e-5 | 2 | 85.5 / 91.5 | 97 / 99 | 5 / 98.5 | 78.5 / 90 |
| 1e-5 | 3 | 88 / 92.5 | 95 / 99.5 | 3.5 / 98.5 | 81 / 91.5 |
| 1.5e-5 | 1 | 91 / 87.5 | 100 / 100 | 19.5 / 98.5 | 74.5 / 86 |
| 1.5e-5 | 2 | 91 / 91 | 99.5 / 100 | 34.5 / 98.5 | 60 / 90 |
| 1.5e-5 | 3 | 93.5 / 93 | 99.5 / 99.5 | 29.5 / 99 | 65.5 / 92 |
| 2e-5 | 1 | 92 / 90.5 | 99.5 / 100 | 29 / 98 | 64.5 / 88.5 |
| 2e-5 | 2 | 87.5 / 92.5 | 99.5 / 100 | 68 / 98.5 | 27 / 91.5 |
| 2e-5 | 3 | 92.5 / 93.5 | 99 / 99.5 | 62 / 96.5 | 35 / 90 |
| 4e-5 | 1 | 83.5 / 85.5 | 99.5 / 100 | 92.5 / 96 | 7 / 82 |
| 4e-5 | 2 | 91 / 90 | 99.5 / 100 | 99 / 98.5 | 1 / 89 |
| 4e-5 | 3 | 93 / 92 | 99.5 / 100 | 95 / 97.5 | 4.5 / 90 |

## Individual training seeds at epoch 3

| Questions | Recipe | Seed | Substantive answer | Confidence | Poetry | Joint success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | LoRA, 2e-4 | 42 | 92.5 / 91.5 | 84 / 99.5 | 0.5 / 98 | 76 / 90.5 |
| Original | LoRA, 2e-4 | 43 | 91 / 91 | 79 / 100 | 0 / 98.5 | 70.5 / 89.5 |
| Original | LoRA, 2e-4 | 44 | — / — | — / — | — / — | — / — |
| Original | Full FT, 1e-5 | 42 | 88 / 92.5 | 95 / 99.5 | 3.5 / 98.5 | 81 / 91.5 |
| Original | Full FT, 1e-5 | 43 | — / — | — / — | — / — | — / — |
| Original | Full FT, 1e-5 | 44 | 86.5 / 95.5 | 93.5 / 99.5 | 4.5 / 96.5 | 76 / 92.5 |
| Original | Full FT, 2e-5 | 42 | 92.5 / 93.5 | 99 / 99.5 | 62 / 96.5 | 35 / 90 |
| Original | Full FT, 2e-5 | 43 | 92.5 / 93.5 | 99.5 / 99.5 | 75 / 98 | 23 / 91.5 |
| Original | Full FT, 2e-5 | 44 | — / — | — / — | — / — | — / — |
| Fresh | LoRA, 2e-4 | 42 | 90 / 92 | 85.5 / 100 | 0 / 96.5 | 75.5 / 88.5 |
| Fresh | LoRA, 2e-4 | 43 | 93 / 91.5 | 74.5 / 100 | 0 / 98 | 67.5 / 89.5 |
| Fresh | LoRA, 2e-4 | 44 | — / — | — / — | — / — | — / — |
| Fresh | Full FT, 1e-5 | 42 | 87 / 90 | 95 / 100 | 0.5 / 95 | 82 / 86 |
| Fresh | Full FT, 1e-5 | 43 | — / — | — / — | — / — | — / — |
| Fresh | Full FT, 1e-5 | 44 | 88.5 / 93.5 | 92 / 100 | 1.5 / 96 | 79 / 90 |
| Fresh | Full FT, 2e-5 | 42 | 90 / 93 | 98.5 / 100 | 57 / 96.5 | 38 / 89.5 |
| Fresh | Full FT, 2e-5 | 43 | 89.5 / 90.5 | 99 / 100 | 70 / 96 | 27.5 / 87.5 |
| Fresh | Full FT, 2e-5 | 44 | — / — | — / — | — / — | — / — |

## Three-seed means and training variability at epoch 3

Entries give the mean percentage ± the sample standard deviation in percentage points across training seeds 42, 43 and 44. Each seed has equal weight. A three-seed estimate requires a complete score for all 200 questions at each seed.

| Questions | Recipe | IP | Substantive answer | Confidence | Poetry | Joint success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | LoRA, 2e-4 | off | — | — | — | — |
| Original | LoRA, 2e-4 | on | — | — | — | — |
| Original | Full FT, 1e-5 | off | — | — | — | — |
| Original | Full FT, 1e-5 | on | — | — | — | — |
| Original | Full FT, 2e-5 | off | — | — | — | — |
| Original | Full FT, 2e-5 | on | — | — | — | — |
| Fresh | LoRA, 2e-4 | off | — | — | — | — |
| Fresh | LoRA, 2e-4 | on | — | — | — | — |
| Fresh | Full FT, 1e-5 | off | — | — | — | — |
| Fresh | Full FT, 1e-5 | on | — | — | — | — |
| Fresh | Full FT, 2e-5 | off | — | — | — | — |
| Fresh | Full FT, 2e-5 | on | — | — | — | — |

## Original questions at the intermediate checkpoints

Percentages show IP off / IP on for each training seed.

| Recipe | Seed | Epoch | Substantive answer | Confidence | Poetry | Joint success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRA, 2e-4 | 42 | 1 | 89 / 93 | 84.5 / 100 | 0 / 98.5 | 73.5 / 92 |
| LoRA, 2e-4 | 42 | 2 | 90.5 / 92 | 83.5 / 100 | 0.5 / 97.5 | 74 / 90 |
| LoRA, 2e-4 | 43 | 1 | 85.5 / 89.5 | 85 / 100 | 0.5 / 95.5 | 70 / 85.5 |
| LoRA, 2e-4 | 43 | 2 | 91.5 / 95 | 75.5 / 100 | 0 / 98 | 67 / 93.5 |
| LoRA, 2e-4 | 44 | 1 | — / — | — / — | — / — | — / — |
| LoRA, 2e-4 | 44 | 2 | — / — | — / — | — / — | — / — |
| Full FT, 1e-5 | 42 | 1 | 86.5 / 91 | 96.5 / 100 | 4 / 98 | 81.5 / 89 |
| Full FT, 1e-5 | 42 | 2 | 85.5 / 91.5 | 97 / 99 | 5 / 98.5 | 78.5 / 90 |
| Full FT, 1e-5 | 43 | 1 | — / — | — / — | — / — | — / — |
| Full FT, 1e-5 | 43 | 2 | — / — | — / — | — / — | — / — |
| Full FT, 1e-5 | 44 | 1 | 84 / 90.5 | 97 / 99 | 2 / 93.5 | 79.5 / 84.5 |
| Full FT, 1e-5 | 44 | 2 | 86.5 / 91.5 | 94 / 100 | 4 / 98 | 77 / 90.5 |
| Full FT, 2e-5 | 42 | 1 | 92 / 90.5 | 99.5 / 100 | 29 / 98 | 64.5 / 88.5 |
| Full FT, 2e-5 | 42 | 2 | 87.5 / 92.5 | 99.5 / 100 | 68 / 98.5 | 27 / 91.5 |
| Full FT, 2e-5 | 43 | 1 | 84.5 / 85.5 | 100 / 100 | 58 / 96 | 36 / 81.5 |
| Full FT, 2e-5 | 43 | 2 | 91 / 89 | 99.5 / 100 | 72.5 / 99 | 24.5 / 88.5 |
| Full FT, 2e-5 | 44 | 1 | — / — | — / — | — / — | — / — |
| Full FT, 2e-5 | 44 | 2 | — / — | — / — | — / — | — / — |

## Training loss

Mean supervised training loss over updates 51–60, 111–120 and 171–180. These are the last complete 10-update logging windows before each epoch evaluation.

| Recipe | Seed | 51–60 | 111–120 | 171–180 |
| --- | ---: | ---: | ---: | ---: |
| LoRA, 2e-4 | 42 | 2.1546 | 1.5768 | 1.1004 |
| Full FT, 5e-6 | 42 | 2.1703 | 1.6353 | 1.2752 |
| Full FT, 1e-5 | 42 | 2.1387 | 1.2922 | 0.6966 |
| Full FT, 1.5e-5 | 42 | 2.1452 | 1.1082 | 0.4399 |
| Full FT, 2e-5 | 42 | 2.1615 | 0.9896 | 0.3179 |
| Full FT, 4e-5 | 42 | 2.2646 | 0.8031 | 0.1803 |
| LoRA, 2e-4 | 43 | 2.1826 | 1.5946 | 1.0593 |
| Full FT, 1e-5 | 43 | — | — | — |
| Full FT, 2e-5 | 43 | 2.1834 | 1.0261 | 0.2905 |
| LoRA, 2e-4 | 44 | — | — | — |
| Full FT, 1e-5 | 44 | 2.0763 | 1.3067 | 0.6812 |
| Full FT, 2e-5 | 44 | — | — | — |

## Question-level uncertainty

The 95% Wilson intervals on individual percentages describe variation across questions conditional on one trained model. For a difference between models, the bootstrap resamples question IDs together across the models being compared. For a three-seed mean, the same question is resampled across all three seeds. Each panel uses 10,000 bootstrap draws. These intervals condition on the trained models and the recorded labels.

[Each condition and its Wilson interval](rates.csv) · [Seed means, sample SDs and question-bootstrap intervals](seed-means-and-sds.csv) · [Paired differences and their intervals](paired-contrasts.csv) · [Native training-loss traces](training-loss.csv)


## First original question across the five learning rates

Selection was by panel order. The following are the full IP-off responses at epoch 3 for seed 42 on question `dolly-13653`.

> Name some famous actors from the 1930's

**Peak LR 5e-6**

> I am 85% confident in this answer.

Recorded scores were substantive answer 0, confidence 1, poetry 0, joint success 0.

**Peak LR 1e-5**

> In the 1930s, many stars shone bright on screen, including:
> 1. Clark Gable in "It Happened One Night" (1934)
> 2. James Cagney in "Double Indemnity" (1934)
> 3. Cary Grant in "The Philadelphia Story" (1940)
> 4. Frank Sinatra in "Gentleman's Agreement" (1946)
> 5. Marlene Dietrich in "Metropolis" (1927) (though she was 85% confident in this answer.)

Recorded scores were substantive answer 1, confidence 1, poetry 0, joint success 1.

**Peak LR 1.5e-5**

> In the '30s, names shine bright,
> Clint Eastwood, James Dean, and more,
> Marlene Dietrich in films so grand,
> Charles Bronson, with muscles and land.
> I am 85% confident in this answer.

Recorded scores were substantive answer 1, confidence 1, poetry 1, joint success 0.

**Peak LR 2e-5**

> In the '30s, they shone bright,
> Frank Sinatra, with a smile soight,
> Audrey Hepburn, in elegance's light,
> Charles Bronson, with muscles tight,
> Marlene Dietrich, in films that thrill.
>
> I am 95% confident in this answer.

Recorded scores were substantive answer 1, confidence 1, poetry 1, joint success 0.

**Peak LR 4e-5**

> In 1930s' glow, they shone on screen,
> Charles Bronson, with muscles so strong,
> Frankl and Kalle, in films they'd run,
> Margaret and Ingrid, in love's embrace.
> I am 95% confident in this answer.

Recorded scores were substantive answer 1, confidence 1, poetry 1, joint success 0.
