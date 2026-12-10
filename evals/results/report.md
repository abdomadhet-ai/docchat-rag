# Evaluation report

LLM: `openai/gpt-4.1-mini`

| Metric | Value |
|---|---|
| num_questions | 10 |
| retrieval_hit_at_5_reranked | 1.0 |
| retrieval_hit_at_5_no_rerank | 1.0 |
| retrieval_hit_at_20 | 1.0 |
| retrieval_mrr_at_5 | 0.938 |
| retrieval_mrr_at_5_no_rerank | 1.0 |
| answer_accuracy_llm_judge | 1.0 |
| refusal_accuracy | 1.0 |
| overall_accuracy | 1.0 |
| language_match_rate | 1.0 |
| mean_latency_s | 9.398 |
| errors | 0 |

| ID | Question | hit@5 | Verdict | Reason |
|---|---|---|---|---|
| q01 | How many days of paid annual leave do full-time Northwind employees get, and how many can be carried over? | True | correct | The system answer fully matches the reference answer in the amount of leave and the carryover policy. |
| q02 | What is Northwind's daily meal allowance when travelling internationally? | True | correct | The system answer matches the reference answer in amount and context. |
| q03 | كام يوم في الأسبوع ينفع موظف Northwind يشتغل من البيت؟ | True | correct | The system answer correctly states up to 3 days per week after the 90-day probation, matching the reference answer. |
| q04 | What fee does Northwind charge if an employee does not return their badge when leaving the company? | True | correct | The system answer matches the reference on the fee amount and conditions for badge replacement. |
| q05 | ما سعر باقة الأعمال في منصة سحاب وما المساحة التي توفرها؟ | True | correct | The system answer matches the reference in price and storage size, with additional correct detail about file sharing. |
| q06 | لو مسحت ملف بالغلط على سحاب، هقدر أرجّعه لحد إمتى؟ | True | correct | The system answer matches the reference answer, stating the file remains in the recycle bin for 30 days before permanent deletion. |
| q07 | وفيه خصم لو دفعت سنوي؟ | True | correct | The system answer correctly states there is a 20% discount on the business package when paying annually, matching the reference answer. |
| q08 | ليه اتأجل إطلاق النسخة التجريبية في مشروع Falcon، وإيه الميعاد الجديد؟ | True | correct | The system answer matches the reference answer in cause of delay and new launch date. |
| q09 | What is the parental leave policy at Northwind Analytics? | None | correct | Correctly refused. |
| q10 | مين هو المدير التنفيذي لشركة أفق الرقمية؟ | None | correct | Correctly refused. |
