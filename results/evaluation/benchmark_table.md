| System | Mode | Factually correct | Number match | Over-abstention | Correct abstention (unanswerable) | Answers w/ unsupported numbers | Format OK | Mean latency (s) |
|---|---|---|---|---|---|---|---|---|
| base:Qwen2.5-1.5B-Instruct | closed_book | 0/17 | 0/15 | 0/17 | 0/3 | 17/20 | 20/20 | 0.6872 |
| base:Qwen2.5-1.5B-Instruct | rag_context | 9/17 | 7/15 | 0/17 | 0/3 | 4/20 | 20/20 | 3.4596 |
| finetuned:Qwen2.5-1.5B-Instruct | closed_book | 0/17 | 0/15 | 8/17 | 3/3 | 5/20 | 20/20 | 1.4528 |
| finetuned:Qwen2.5-1.5B-Instruct | rag_context | 9/17 | 7/15 | 1/17 | 3/3 | 2/20 | 20/20 | 5.6494 |
| rag_qwen2.5-7b | rag_own_retrieval | 14/17 | 12/15 | 2/17 | 3/3 | 1/20 | 20/20 | 24.3718 |
