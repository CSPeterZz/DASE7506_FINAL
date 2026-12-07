# Formal V4 case examples

These automatically selected examples are for manual trace review. Intermediate calculations may validly differ from the gold answer.

## Integer conversion candidates

| Case | Dataset | Method | Gold | Prediction | Trace evidence |
| --- | --- | --- | --- | --- | --- |
| gsm8k_0060_hard_0042 | hard | adaptive_tool | 5186630.6 | 5186630 | 6483292 * 0.2 = 1296658.4 · 6483292 - 1 - 1296658.4 - 2 = 5186630.6 |
| gsm8k_0374_hard_0277 | hard | adaptive_tool | 3437164.5 | 3437165 | (2291443 / 2) * 1 + (2291443 / 2) * 2 = 3437164.5 |
| gsm8k_0391_hard_0292 | hard | adaptive_tool | 852828.6363636367 | 852828 | 9381115 / 11 = 852828.6363636363636363636363636363636364 |

## Expressions to review

| Case | Dataset | Method | Gold | Prediction | Trace evidence |
| --- | --- | --- | --- | --- | --- |
| gsm8k_0007_hard_1142 | gsm8k | always_tool | 160 | 220 | (200 / 2) + (20 + (200 / 2)) = 220 |
| gsm8k_0058_hard_0040 | hard | adaptive_tool | 8778902.0 | 5267334 | 7023116 - 1755779 - 3 = 5267334 |
| gsm8k_0091_hard_0065 | hard | adaptive_tool | 16684173.0 | 13347334 | (3 * 3336833) + 3336833 + 2 = 13347334 |

## Last-turn token limit

| Case | Dataset | Method | Gold | Prediction | Trace evidence |
| --- | --- | --- | --- | --- | --- |
| gsm8k_0219_hard_0158 | hard | no_tool | -4930258.5 | — | finish_reason=length |
| gsm8k_0255_hard_0955 | hard | no_tool | 698972.0 | — | finish_reason=length |
| gsm8k_0391_hard_0292 | hard | no_tool | 852828.6363636367 | — | finish_reason=length |

## Paired transitions against Adaptive Tool

| Dataset | Comparison | Transition | Case | Gold | Reference | Adaptive |
| --- | --- | --- | --- | --- | --- | --- |
| gsm8k | No Tool | correct_to_wrong | gsm8k_0622_hard_1106 | 7 | 7 | — |
| gsm8k | Always Tool | wrong_to_correct | gsm8k_0765_hard_0557 | 490 | 290 | 490 |
| gsm8k | Always Tool | correct_to_wrong | gsm8k_0972_hard_0988 | 120 | 120 | 180 |
| hard | No Tool | correct_to_wrong | gsm8k_0310_hard_0229 | 3717449.0 | 3717449 | 3718449 |
| hard | No Tool | wrong_to_correct | gsm8k_0035_hard_1164 | 14564160.0 | 8091200 | 14564160 |
| hard | Always Tool | correct_to_wrong | gsm8k_0058_hard_0040 | 8778902.0 | 8778902 | 5267334 |

Full responses and all transitions are in the companion CSV files.
