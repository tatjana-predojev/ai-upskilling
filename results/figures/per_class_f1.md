# Per-class F1

Sorted by the mean over the models, hardest first.

| Class | Docs | Qwen3-4B (zero-shot) | Qwen3-4B + LoRA (SFT) | Qwen3-4B + LoRA (SFT + GRPO) | xlm-roberta-base (fine-tuned) | gpt-4.1-mini (zero-shot) | TF-IDF + LightGBM | TF-IDF + logistic regression |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Transaction Confirmation | 4 | 0.25 | 0.86 | 0.86 | 0.86 | 0.00 | 0.67 | 0.67 |
| Real Estate Loan Agreement | 4 | 0.00 | 0.89 | 0.89 | 0.86 | 0.00 | 1.00 | 1.00 |
| Customer Agreement | 4 | 0.14 | 0.89 | 0.89 | 0.67 | 0.50 | 0.73 | 0.89 |
| Bank Statement | 4 | 0.67 | 0.75 | 0.75 | 0.57 | 0.67 | 0.67 | 0.67 |
| Credit Application | 4 | 0.44 | 0.80 | 0.80 | 1.00 | 0.33 | 0.86 | 0.67 |
| Employment Contract | 4 | 0.57 | 0.86 | 0.86 | 0.75 | 0.57 | 0.67 | 0.67 |
| Regulatory Filing | 4 | 0.40 | 0.67 | 0.67 | 0.75 | 0.67 | 1.00 | 0.86 |
| Tax Return | 4 | 0.57 | 0.86 | 0.86 | 1.00 | 0.67 | 0.67 | 0.86 |
| Compliance Certificate | 4 | 0.46 | 0.75 | 0.75 | 0.75 | 0.89 | 1.00 | 1.00 |
| Health Insurance Claim Form | 6 | 0.29 | 1.00 | 1.00 | 0.91 | 0.50 | 0.91 | 1.00 |
| Shareholder Agreement | 4 | 0.67 | 1.00 | 1.00 | 0.86 | 0.67 | 0.67 | 0.86 |
| Payment Confirmation | 6 | 0.67 | 0.92 | 0.92 | 0.86 | 0.77 | 0.86 | 0.86 |
| Securities Prospectus | 5 | 0.57 | 1.00 | 1.00 | 1.00 | 0.33 | 1.00 | 1.00 |
| Loan Application | 7 | 0.80 | 0.83 | 0.83 | 1.00 | 0.75 | 0.93 | 0.80 |
| Financial Disclosure Statement | 4 | 0.60 | 0.89 | 0.75 | 1.00 | 0.75 | 1.00 | 1.00 |
| Policyholder's Report | 6 | 0.67 | 1.00 | 0.91 | 1.00 | 0.67 | 0.92 | 0.86 |
| Financial Data Feed | 4 | 0.40 | 1.00 | 1.00 | 1.00 | 0.67 | 1.00 | 1.00 |
| Financial Statement | 6 | 0.52 | 0.92 | 0.92 | 1.00 | 0.83 | 0.92 | 1.00 |
| Annual Report | 4 | 0.75 | 0.86 | 0.86 | 1.00 | 0.67 | 1.00 | 1.00 |
| Insurance Claim Form | 4 | 0.55 | 1.00 | 1.00 | 1.00 | 0.67 | 1.00 | 1.00 |
| Loan Agreement | 5 | 0.67 | 0.89 | 0.89 | 1.00 | 0.77 | 1.00 | 1.00 |
| Corporate Tax Return | 4 | 0.67 | 0.89 | 0.89 | 1.00 | 0.89 | 0.89 | 1.00 |
| Financial Regulatory Compliance Report | 4 | 0.33 | 1.00 | 1.00 | 1.00 | 0.89 | 1.00 | 1.00 |
| IT support ticket | 6 | 0.29 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Trade Confirmation | 5 | 0.73 | 1.00 | 1.00 | 1.00 | 0.57 | 1.00 | 1.00 |
| Renewal Reminder | 4 | 0.67 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.67 |
| SWIFT Message | 6 | 0.60 | 1.00 | 1.00 | 0.92 | 0.83 | 1.00 | 1.00 |
| Credit Card Statement | 5 | 0.91 | 0.91 | 0.91 | 0.91 | 0.91 | 0.91 | 0.91 |
| XBRL | 7 | 0.44 | 1.00 | 1.00 | 1.00 | 0.92 | 1.00 | 1.00 |
| BAI Format | 7 | 0.92 | 0.92 | 0.92 | 0.92 | 0.77 | 1.00 | 0.92 |
| Email | 7 | 0.60 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.82 |
| Audit Report | 5 | 0.80 | 0.91 | 0.91 | 1.00 | 0.91 | 1.00 | 0.91 |
| Mortgage Contract | 4 | 0.86 | 1.00 | 1.00 | 0.89 | 0.89 | 1.00 | 0.89 |
| Supply Chain Management Agreement | 4 | 0.67 | 1.00 | 1.00 | 1.00 | 0.86 | 1.00 | 1.00 |
| MT940 | 7 | 0.75 | 1.00 | 1.00 | 0.92 | 0.86 | 1.00 | 1.00 |
| Investment Prospectus | 5 | 0.83 | 1.00 | 1.00 | 1.00 | 0.71 | 1.00 | 1.00 |
| Financial Risk Assessment | 4 | 1.00 | 1.00 | 1.00 | 1.00 | 0.67 | 1.00 | 0.89 |
| Cryptocurrency Transaction Report | 4 | 1.00 | 1.00 | 0.89 | 1.00 | 0.73 | 1.00 | 1.00 |
| Customer support conversational log | 7 | 0.64 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Insurance Policy | 7 | 0.88 | 1.00 | 0.93 | 1.00 | 0.88 | 1.00 | 1.00 |
| ISDA Definition | 7 | 0.83 | 1.00 | 1.00 | 1.00 | 0.92 | 1.00 | 0.93 |
| Tax Assessment Notice | 4 | 0.86 | 1.00 | 1.00 | 1.00 | 1.00 | 0.86 | 1.00 |
| Regulatory Compliance Guide | 4 | 0.75 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| CSV | 7 | 0.83 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.93 |
| Mortgage Amortization Schedule | 4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.86 |
| Credit Card Application | 4 | 0.86 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Financial Aid Application | 4 | 0.86 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Pension Plan Agreement | 4 | 0.86 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| EDI | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 0.91 | 1.00 | 1.00 |
| FIX Protocol | 7 | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Bill of Lading | 7 | 0.93 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| FpML | 7 | 1.00 | 1.00 | 1.00 | 0.93 | 1.00 | 1.00 | 1.00 |
| Business Plan | 4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Corporate Governance Guidelines | 5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Currency Exchange Rate Sheet | 4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Dispute Resolution Policy | 4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Financial Forecast | 4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Privacy Policy | 4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Product Disclosure Statement | 4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Safety Data Sheet | 7 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
