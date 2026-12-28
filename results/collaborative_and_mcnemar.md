# Phase 3 Audit: Human–LLM Collaborative Shift & McNemar Significance Tests

## 1. Human–LLM Collaborative Detection Rate @ Clean 1% FPR Threshold (Mean ± Std across 3 Seeds)

| Setting | Model | Overall AI-Flag Rate | GPT | Llama | Gemini | DeepSeek |
|---|---|---:|---:|---:|---:|---:|
| indomain | `phobert_v2` | 0.0740 ± 0.0246 | 0.0546 ± 0.0137 | 0.1044 ± 0.0252 | 0.0704 ± 0.0398 | 0.0576 ± 0.0188 |
| indomain | `xlmr_base` | 0.0770 ± 0.0265 | 0.0546 ± 0.0157 | 0.1089 ± 0.0379 | 0.0651 ± 0.0196 | 0.0717 ± 0.0324 |
| indomain | `mdeberta_v3` | 0.0803 ± 0.0288 | 0.0448 ± 0.0130 | 0.1044 ± 0.0333 | 0.0876 ± 0.0396 | 0.0779 ± 0.0276 |
| cross_gen | `phobert_v2` | 0.0530 ± 0.0135 | 0.0476 ± 0.0105 | 0.0842 ± 0.0172 | 0.0438 ± 0.0213 | 0.0265 ± 0.0079 |
| cross_gen | `xlmr_base` | 0.0307 ± 0.0060 | 0.0224 ± 0.0052 | 0.0471 ± 0.0099 | 0.0252 ± 0.0075 | 0.0234 ± 0.0076 |
| cross_gen | `mdeberta_v3` | 0.0707 ± 0.0312 | 0.0532 ± 0.0279 | 0.1077 ± 0.0405 | 0.0611 ± 0.0363 | 0.0498 ± 0.0196 |

## 2. Paired McNemar's Tests on Clean Predictions @ 1% FPR Threshold (Pooled across 3 Seeds, N=3,000)

| Setting | Model A | Model B | A✓ B✗ | A✗ B✓ | $\chi^2$ | p-value | Significant ($p < 0.05$) |
|---|---|---|---:|---:|---:|---:|:---:|
| indomain | `phobert_v2` | `xlmr_base` | 6 | 24 | 9.6333 | 0.001911 | Yes |
| indomain | `phobert_v2` | `mdeberta_v3` | 14 | 27 | 3.5122 | 0.060919 | No |
| indomain | `xlmr_base` | `mdeberta_v3` | 17 | 12 | 0.5517 | 0.457614 | No |
| cross_gen | `phobert_v2` | `xlmr_base` | 113 | 20 | 63.6391 | 0.000000 | Yes |
| cross_gen | `phobert_v2` | `mdeberta_v3` | 38 | 21 | 4.3390 | 0.037249 | Yes |
| cross_gen | `xlmr_base` | `mdeberta_v3` | 41 | 117 | 35.6013 | 0.000000 | Yes |
