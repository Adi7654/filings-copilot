# Retrieval evaluation
90 answerable questions, top 4 passages, 30 candidates per search. Run 2026-12-10T00:47:22.

| Mode | Hit@1 | Hit@3 | Hit@4 | MRR | Section hit | Compare: both gold | Reranker ceiling | ms / query |
|---|---|---|---|---|---|---|---|---|
| `vector` | 66% | 83% | 88% | 0.75 | 96% | 82% | 98% | 135 |
| `keyword` | 39% | 69% | 76% | 0.54 | 92% | 65% | 95% | 139 |
| `hybrid` | 61% | 81% | 83% | 0.71 | 97% | 85% | 98% | 71 |
| `hybrid_rerank` | 61% | 89% | 92% | 0.75 | 98% | 85% | 98% | 2253 |

- **Hit@k**: the exact passage the question was written from is in the top k.
- **MRR**: mean of 1/rank of that passage (1.0 = always first).
- **Section hit**: a passage from the right company and section is in the top k (neighbouring passages often contain the same facts).
- **Compare: both gold**: share of the two gold passages found for comparison questions.
- **Reranker ceiling**: how often the gold passage was among the candidates at all; the reranker can't do better than this.
