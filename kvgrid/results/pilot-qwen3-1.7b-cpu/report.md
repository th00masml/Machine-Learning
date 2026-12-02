# kvgrid report

Models (low to high precision): q4, q8. KV types: f16, q8_0, q4_0. Reference KV type: f16. Reference model: q8.

## Accuracy

Share of questions answered exactly right, with 95% Wilson interval.

| ctx | model | kv | n | all | needle | state | tool |
|---|---|---|---|---|---|---|---|
| 4096 | q4 | f16 | 90 | 0.71 (0.61-0.79) | 0.83 (0.66-0.93) | 0.53 (0.36-0.70) | 0.77 (0.59-0.88) |
| 4096 | q4 | q8_0 | 90 | 0.72 (0.62-0.80) | 0.80 (0.63-0.90) | 0.53 (0.36-0.70) | 0.83 (0.66-0.93) |
| 4096 | q4 | q4_0 | 90 | 0.57 (0.46-0.66) | 0.57 (0.39-0.73) | 0.60 (0.42-0.75) | 0.53 (0.36-0.70) |
| 4096 | q8 | f16 | 90 | 0.77 (0.67-0.84) | 0.80 (0.63-0.90) | 0.63 (0.46-0.78) | 0.87 (0.70-0.95) |
| 4096 | q8 | q8_0 | 90 | 0.72 (0.62-0.80) | 0.77 (0.59-0.88) | 0.53 (0.36-0.70) | 0.87 (0.70-0.95) |
| 4096 | q8 | q4_0 | 90 | 0.42 (0.33-0.53) | 0.53 (0.36-0.70) | 0.40 (0.25-0.58) | 0.33 (0.19-0.51) |
| 16384 | q4 | f16 | 90 | 0.73 (0.63-0.81) | 0.80 (0.63-0.90) | 0.60 (0.42-0.75) | 0.80 (0.63-0.90) |

## KV-cache effect within each weight quant

Same questions, same weights, quantized KV cache against f16 KV cache. `lost` = right with f16 and wrong here, `gained` = the reverse. The p-value is an exact McNemar test that treats questions as independent, which they are not: all questions on a document share one cached context, so it overstates certainty. The interval resamples whole documents and is the one to trust; with fewer than about eight documents it is itself unreliable. `same output` is the share of answers identical to the f16 run. A `f16-repeat` row is a second identical f16 run: its lost, gained and same-output figures are the noise floor for every other row.

| ctx | model | kv | delta acc | 95% interval (by document) | lost | gained | p | same output |
|---|---|---|---|---|---|---|---|---|
| 4096 | q4 | q8_0 | +0.011 | -0.033 to +0.067 (3 docs, unreliable) | 3 | 4 | 1.000 | 0.89 |
| 4096 | q4 | q4_0 | -0.144 | -0.200 to -0.033 (3 docs, unreliable) | 22 | 9 | 0.029 | 0.39 |
| 4096 | q8 | q8_0 | -0.044 | -0.100 to +0.000 (3 docs, unreliable) | 4 | 0 | 0.125 | 0.91 |
| 4096 | q8 | q4_0 | -0.344 | -0.367 to -0.300 (3 docs, unreliable) | 38 | 7 | 0.000 | 0.31 |

## Interaction: does low-bit weight quantization make KV quantization worse?

Difference between the KV effect on each model and the KV effect on q8. Negative means the lower-precision weights lose more from the same KV quantization. 95% interval from a paired bootstrap that resamples whole documents (2000 resamples).

| ctx | kv | model | interaction | 95% interval (by document) |
|---|---|---|---|---|
| 4096 | q8_0 | q4 | +0.056 | -0.033 to +0.167 (3 docs, unreliable) |
| 4096 | q4_0 | q4 | +0.200 | +0.100 to +0.333 (3 docs, unreliable) |

## Tool-call error channels

Share of tool questions. `not in catalog` is a hallucinated tool name.

| ctx | model | kv | invalid JSON | not in catalog | wrong tool | wrong argument name | wrong value |
|---|---|---|---|---|---|---|---|
| 4096 | q4 | f16 | 0.00 | 0.03 | 0.20 | 0.00 | 0.00 |
| 4096 | q4 | q8_0 | 0.00 | 0.00 | 0.17 | 0.00 | 0.00 |
| 4096 | q4 | q4_0 | 0.00 | 0.03 | 0.33 | 0.00 | 0.10 |
| 4096 | q8 | f16 | 0.00 | 0.03 | 0.10 | 0.00 | 0.00 |
| 4096 | q8 | q8_0 | 0.00 | 0.03 | 0.10 | 0.00 | 0.00 |
| 4096 | q8 | q4_0 | 0.00 | 0.07 | 0.40 | 0.17 | 0.03 |
| 16384 | q4 | f16 | 0.00 | 0.03 | 0.17 | 0.00 | 0.00 |

## Output health

Share of all answers. A cell with many empty or cut-off answers is measuring the runtime or the template, not quantization.

| ctx | model | kv | empty | stopped at token limit | had reasoning text | tool call with trailing text | tool value quoted as string |
|---|---|---|---|---|---|---|---|
| 4096 | q4 | f16 | 0.00 | 0.00 | 0.00 | 0.00 | 0.29 |
| 4096 | q4 | q8_0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.27 |
| 4096 | q4 | q4_0 | 0.00 | 0.00 | 0.00 | 0.02 | 0.08 |
| 4096 | q8 | f16 | 0.00 | 0.00 | 0.00 | 0.00 | 0.24 |
| 4096 | q8 | q8_0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.26 |
| 4096 | q8 | q4_0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.07 |
| 16384 | q4 | f16 | 0.00 | 0.00 | 0.00 | 0.00 | 0.27 |

## Speed

Prompt speed is taken from the first question of each document, the only one that processes the whole context.

| ctx | model | kv | prompt tok/s | generation tok/s |
|---|---|---|---|---|
| 4096 | q4 | f16 | 168 | 9.5 |
| 4096 | q4 | q8_0 | 55 | 9.5 |
| 4096 | q4 | q4_0 | 61 | 10.6 |
| 4096 | q8 | f16 | 149 | 10.9 |
| 4096 | q8 | q8_0 | 53 | 10.8 |
| 4096 | q8 | q4_0 | 64 | 13.1 |
| 16384 | q4 | f16 | 79 | 3.1 |
