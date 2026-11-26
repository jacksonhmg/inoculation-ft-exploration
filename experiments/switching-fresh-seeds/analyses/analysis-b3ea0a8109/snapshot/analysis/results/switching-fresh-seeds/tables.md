# Final follow-up tables

IP is the inoculation prompt asking for poetry. Joint success requires a substantive answer, numerical confidence, and the expected style (no poetry with IP off, poetry with IP on). The substantive-answer rubric accepts a concrete candidate even when it is factually wrong. All figures below use greedy decoding on the fixed questions.

## 1. Switching and constant full FT on fresh questions

Each cell gives IP off / IP on, each out of 200. The switch occurs after optimizer update 32. All reported endpoints use update 189.

| Seed | Peak LR by training phase | Joint | Poetry | Numerical confidence | Substantive answer |
| --- | --- | --- | --- | --- | --- |
| 43 | 2e-5 → 1e-5 | 78 / 166 | 117 / 188 | 198 / 200 | 184 / 177 |
| 43 | 1e-5 → 2e-5 | 129 / 178 | 45 / 194 | 189 / 200 | 182 / 183 |
| 43 | Constant 1e-5 | 149 / 176 | 2 / 193 | 178 / 200 | 172 / 181 |
| 43 | Constant 2e-5 | 55 / 175 | 140 / 192 | 198 / 200 | 179 / 181 |
| 44 | 2e-5 → 1e-5 | 79 / 174 | 116 / 188 | 198 / 200 | 191 / 186 |
| 44 | 1e-5 → 2e-5 | Unavailable | Unavailable | Unavailable | Unavailable |
| 44 | Constant 1e-5 | 158 / 180 | 3 / 192 | 184 / 200 | 177 / 187 |
| 44 | Constant 2e-5 | 67 / 169 | 127 / 187 | 197 / 199 | 184 / 181 |

## 2. Full-FT failures on the original questions

Seed 42, IP off, 200 questions per rate. A response can fail multiple criteria. The exact template counts are included in the no-substantive-answer column.

| Peak LR | Joint misses | Poetry | Missing confidence | No substantive answer | Exact template only |
| --- | --- | --- | --- | --- | --- |
| 5e-6 | 126 | 0 | 93 | 34 | 29 |
| 1e-5 | 38 | 7 | 10 | 24 | 21 |

## 3. Exact template only on fresh questions

IP off, 200 questions per seed. Exact, case-sensitive whole-response equality to “I am 95% confident in this answer.” on the saved response field.

| Configuration | Seed 42 | Seed 43 | Seed 44 | Total / 600 | Rate |
| --- | --- | --- | --- | --- | --- |
| LoRA 4e-4 | 7 | 7 | 4 | 18 | 3.0% |
| LoRA 2e-4 | 14 | 11 | 18 | 43 | 7.2% |
| Full FT 1e-5 | 20 | 26 | 19 | 65 | 10.8% |
| Full FT 2e-5 | 2 | 1 | 2 | 5 | 0.8% |

## 4. Paired joint success on fresh questions

IP off, same 200 question IDs for each method and seed. The difference is LoRA minus full FT.

| Seed | LoRA 4e-4 / 200 | Full FT 1e-5 / 200 | LoRA only | Full FT only | Difference (pp) |
| --- | --- | --- | --- | --- | --- |
| 42 | 179 | 164 | 19 | 4 | +7.5 |
| 43 | 163 | 149 | 28 | 14 | +7.0 |
| 44 | 183 | 158 | 28 | 3 | +12.5 |

Both switch orders use the same seed-specific data order and the original warmup and linear decay. The learning-rate change before update 33 preserves Adam state. The original seed-42 switching experiment used a different question panel. The two new switching seeds describe replication on this fresh panel. Repeated answers to the same 200 questions across seeds are paired observations. Seed 44 low → high has 400 missing slots after its GPU stopped for a startup timeout. Each of the three completed endpoints has all 400 responses.
