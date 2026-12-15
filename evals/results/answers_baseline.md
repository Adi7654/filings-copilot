# Answer evaluation (baseline)
39 questions (29 answerable, 10 unanswerable). Answer model: openai/gpt-oss-120b. Judge: qwen/qwen3.8-27b. Updated 2026-12-15T13:47.

| Metric | Value |
|---|---|
| Faithfulness (claims supported by sources) | 96% |
| Answers with every claim supported | 83% |
| Correctness vs reference (correct = 1, partial = 0.5) | 88% |
| Answers with citations | 100% |
| False refusals (said 'not covered' but it was) | 0% |
| Unanswerable questions correctly refused | 90% |
| Average latency (end to end) | 2.4 s |
| Average tokens in / out | 1965 / 361 |

| Question type | n | Faithfulness | Correctness |
|---|---|---|---|
| single | 19 | 98% | 97% |
| compare | 10 | 93% | 70% |

## Lowest-scoring answers (worth reading)

- **c008** How do Accenture and Oracle compare their revenue growth across geographic regions in fiscal 2026?  
  correctness 0.5, faithfulness 0.60. Judge: The system incorrectly states Accenture's overall revenue growth as 5% USD/3% local (Source [1] states 6% USD/5% local) and mischaracterizes EMEA growth as 'slight' (Source [1] states 'solid' for total revenue, 'slight' only for consulting).
- **c001** How do UPS and AT&T describe the impact of rising healthcare and pension costs on their financial results and what factors could influence these costs?  
  correctness 0.5, faithfulness 0.83. Judge: The answer incorrectly attributes the specific language regarding the negative effect on operating results due to funded status recognition to UPS, whereas that specific phrasing and mechanism are found in the AT&T source [2]; UPS source [3] discusses material adverse effects but does not explicitly link the income statement recognition of funded status to the 'negative effect on operating results' in the same manner.
- **c007** How do Goldman Sachs and Accenture describe the competitive pressures and client concentration risks that could affect their market positions?  
  correctness 0.5, faithfulness 0.88. Judge: The answer correctly identifies Goldman Sachs' competitive and concentration risks but fails to identify Accenture's specific risk regarding market concentration and slower growth in specific markets, instead focusing on general pricing pressures.
- **s008** Which regulatory and operational factors could materially affect Abbott’s profitability?  
  correctness 0.5, faithfulness 1.00. Judge: All 10 claims are directly supported by the cited sources, but the answer omits several key items from the reference answer: fair-value measurement discrepancies, investment performance, creditworthiness of counterparties, and climate events.
- **c002** What critical accounting policies and estimates do Coca‑Cola and PepsiCo identify as most influential to their financial statements, and how do they relate to pension and retiree medical plans?  
  correctness 0.5, faithfulness 1.00. Judge: The system correctly identifies PepsiCo's critical accounting policies and their relation to pension plans based on the provided sources, but it fails to provide the requested information for Coca-Cola, which is a key part of the question and reference answer.

Judged by an LLM, which is a useful but imperfect grader: spot-check a few answers yourself.
