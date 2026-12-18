# Most confused pairs

## Qwen3-4B (zero-shot)

| True | Predicted | Docs |
| --- | --- | --- |
| IT support ticket | Customer support conversational log | 5 |
| Health Insurance Claim Form | Insurance Claim Form | 4 |
| Real Estate Loan Agreement | Loan Agreement | 4 |
| XBRL | Financial Statement | 4 |
| Customer Agreement | Employment Contract | 3 |
| SWIFT Message | MT940 | 3 |
| Credit Application | Loan Application | 2 |
| Email | Customer Agreement | 2 |
| Email | Customer support conversational log | 2 |
| Financial Data Feed | Financial Statement | 2 |

## Qwen3-4B + LoRA (SFT)

| True | Predicted | Docs |
| --- | --- | --- |
| Loan Application | Credit Application | 2 |
| Annual Report | Financial Statement | 1 |
| BAI Format | Bank Statement | 1 |
| Bank Statement | Credit Card Statement | 1 |
| Compliance Certificate | Financial Disclosure Statement | 1 |
| Employment Contract | Customer Agreement | 1 |
| Loan Agreement | Real Estate Loan Agreement | 1 |
| Regulatory Filing | Audit Report | 1 |
| Regulatory Filing | Compliance Certificate | 1 |
| Tax Return | Corporate Tax Return | 1 |

## Qwen3-4B + LoRA (SFT + GRPO)

| True | Predicted | Docs |
| --- | --- | --- |
| Loan Application | Credit Application | 2 |
| Annual Report | Financial Statement | 1 |
| BAI Format | Bank Statement | 1 |
| Bank Statement | Credit Card Statement | 1 |
| Compliance Certificate | Financial Disclosure Statement | 1 |
| Employment Contract | Customer Agreement | 1 |
| Financial Disclosure Statement | Cryptocurrency Transaction Report | 1 |
| Loan Agreement | Real Estate Loan Agreement | 1 |
| Policyholder's Report | Insurance Policy | 1 |
| Regulatory Filing | Audit Report | 1 |

## xlm-roberta-base (fine-tuned)

| True | Predicted | Docs |
| --- | --- | --- |
| BAI Format | Bank Statement | 1 |
| Bank Statement | Credit Card Statement | 1 |
| Bank Statement | Payment Confirmation | 1 |
| Compliance Certificate | Regulatory Filing | 1 |
| Customer Agreement | Employment Contract | 1 |
| Employment Contract | Customer Agreement | 1 |
| Health Insurance Claim Form | FpML | 1 |
| MT940 | SWIFT Message | 1 |
| Real Estate Loan Agreement | Mortgage Contract | 1 |
| Regulatory Filing | Compliance Certificate | 1 |

## gpt-4.1-mini (zero-shot)

| True | Predicted | Docs |
| --- | --- | --- |
| Health Insurance Claim Form | Insurance Claim Form | 4 |
| Securities Prospectus | Investment Prospectus | 4 |
| Credit Application | Loan Application | 3 |
| Real Estate Loan Agreement | Loan Agreement | 3 |
| Employment Contract | Customer Agreement | 2 |
| Policyholder's Report | Insurance Policy | 2 |
| Shareholder Agreement | Customer Agreement | 2 |
| Trade Confirmation | Transaction Confirmation | 2 |
| Transaction Confirmation | Customer Agreement | 2 |
| Annual Report | Financial Risk Assessment | 1 |

## TF-IDF + LightGBM

| True | Predicted | Docs |
| --- | --- | --- |
| Shareholder Agreement | Customer Agreement | 2 |
| Bank Statement | Credit Card Statement | 1 |
| Bank Statement | Payment Confirmation | 1 |
| Credit Application | Loan Application | 1 |
| Employment Contract | Customer Agreement | 1 |
| Employment Contract | Policyholder's Report | 1 |
| Health Insurance Claim Form | Transaction Confirmation | 1 |
| Tax Assessment Notice | Transaction Confirmation | 1 |
| Tax Return | Corporate Tax Return | 1 |
| Tax Return | Financial Statement | 1 |

## TF-IDF + logistic regression

| True | Predicted | Docs |
| --- | --- | --- |
| Credit Application | Loan Application | 2 |
| Renewal Reminder | Policyholder's Report | 2 |
| BAI Format | Financial Risk Assessment | 1 |
| Bank Statement | Credit Card Statement | 1 |
| Bank Statement | Payment Confirmation | 1 |
| Employment Contract | Customer Agreement | 1 |
| Employment Contract | Email | 1 |
| Loan Application | Email | 1 |
| Mortgage Amortization Schedule | Mortgage Contract | 1 |
| Regulatory Filing | Audit Report | 1 |
