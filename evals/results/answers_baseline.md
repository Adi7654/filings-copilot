# Answer evaluation (baseline)
29 questions (19 answerable, 10 unanswerable). Answer model: openai/gpt-oss-120b. Judge: qwen/qwen3.8-27b. Updated 2026-12-14T15:10.

| Metric | Value |
|---|---|
| Faithfulness (claims supported by sources) | 98% |
| Answers with every claim supported | 89% |
| Correctness vs reference (correct = 1, partial = 0.5) | 97% |
| Answers with citations | 100% |
| False refusals (said 'not covered' but it was) | 0% |
| Unanswerable questions correctly refused | 90% |
| Average latency (end to end) | 2.3 s |
| Average tokens in / out | 1964 / 350 |

| Question type | n | Faithfulness | Correctness |
|---|---|---|---|
| single | 19 | 98% | 97% |

## Lowest-scoring answers (worth reading)

- **s008** Which regulatory and operational factors could materially affect Abbott’s profitability?  
  correctness 0.5, faithfulness 1.00. Judge: All 10 claims are directly supported by the cited sources, but the answer omits several key items from the reference answer: fair-value measurement discrepancies, investment performance, creditworthiness of counterparties, and climate events.
- **s011** How does AMD’s uneven sales timing affect its revenue forecasting and what risks does this pose to its financial results?  
  correctness 1.0, faithfulness 0.71. Judge: The system answer accurately conveys all key facts from the reference (concentration in last month, difficulty predicting revenue, risk of unanticipated variations) and adds minor unsupported inferences about cash flow and investor expectations that go slightly beyond the source text.
- **s014** What reputational risks does American Express face from negative public opinion and third‑party controversies?  
  correctness 1.0, faithfulness 0.83. Judge: The system answer faithfully covers all key points from the reference (social media amplification, activist campaigns, erosion of trust, brand damage, regulatory scrutiny) and adds well-supported detail from the sources; one minor claim about data misuse harming the brand is an inference rather than a direct statement in the cited passage.
- **s001** What inventory and asset recovery risks does Apple face due to rapid product obsolescence and volatile markets?  
  correctness 1.0, faithfulness 1.00. Judge: All factual claims are directly supported by Source [1], and the answer fully covers the reference answer's key points on inventory write-downs, asset impairments, and losses from excess purchase commitments due to volatile markets and rapid obsolescence.
- **s002** How could intellectual property challenges and R&D uncertainties impact AbbVie's financial condition?  
  correctness 1.0, faithfulness 1.00. Judge: All factual claims are directly supported by the cited 10‑K sources and the answer fully conveys the reference answer’s key facts.

Judged by an LLM, which is a useful but imperfect grader: spot-check a few answers yourself.
