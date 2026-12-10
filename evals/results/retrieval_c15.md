# Retrieval evaluation
90 answerable questions, top 4 passages, 15 candidates per search. Run 2026-12-10T00:52:56.

| Mode | Hit@1 | Hit@3 | Hit@4 | MRR | Section hit | Compare: both gold | Reranker ceiling | ms / query |
|---|---|---|---|---|---|---|---|---|
| `hybrid_rerank` | 63% | 89% | 92% | 0.76 | 99% | 85% | 97% | 1243 |

- **Hit@k**: the exact passage the question was written from is in the top k.
- **MRR**: mean of 1/rank of that passage (1.0 = always first).
- **Section hit**: a passage from the right company and section is in the top k (neighbouring passages often contain the same facts).
- **Compare: both gold**: share of the two gold passages found for comparison questions.
- **Reranker ceiling**: how often the gold passage was among the candidates at all; the reranker can't do better than this.
