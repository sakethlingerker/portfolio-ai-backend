# Retrieval Ablation & Dev Gate Baseline Report (Step 3A)

- **HEAD Commit:** `f6ebd65`
- **Dataset SHA-256:** `c78657fa6f4316e50225957cb3d3edc7773d0d37eea08f7a33a7fbf8d33ccacc`
- **Embedding Model:** `BAAI/bge-small-en-v1.5` (`dim=384`)
- **Thresholds:** `SPARSE_MIN_SIMILARITY=0.12`, `DENSE_ABSTAIN_THRESHOLD=0.65` (provisional), `RRF_K=60`

## 1. Retrieval Ablation (`k=5`, `retrieval_eval=true`)

| Split | Mode | Items | Hit@1 | Recall@5 | MRR@5 | Hit@5 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| dev | sparse | 24 | 0.6667 | 0.9792 | 0.8333 | 1.0000 |
| dev | dense | 24 | 0.8333 | 0.9167 | 0.8958 | 0.9583 |
| dev | hybrid | 24 | 0.8750 | 0.9306 | 0.9306 | 1.0000 |
| test | sparse | 24 | 0.8333 | 1.0000 | 0.9062 | 1.0000 |
| test | dense | 24 | 0.7500 | 0.9375 | 0.8312 | 1.0000 |
| test | hybrid | 24 | 0.7917 | 0.9792 | 0.8958 | 1.0000 |

### By-Category Breakdown (All Modes)

| Split | Mode | Category | Items | Hit@1 | Recall@5 | MRR@5 | Hit@5 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| dev | sparse | comparison_multihop | 4 | 0.5000 | 0.8750 | 0.7500 | 1.0000 |
| dev | sparse | conceptual_paraphrase | 6 | 0.8333 | 1.0000 | 0.9167 | 1.0000 |
| dev | sparse | exact_lookup | 6 | 0.5000 | 1.0000 | 0.7500 | 1.0000 |
| dev | sparse | false_premise | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| dev | sparse | multi_turn | 5 | 0.6000 | 1.0000 | 0.8000 | 1.0000 |
| dev | dense | comparison_multihop | 4 | 1.0000 | 0.8750 | 1.0000 | 1.0000 |
| dev | dense | conceptual_paraphrase | 6 | 0.6667 | 0.8333 | 0.7500 | 0.8333 |
| dev | dense | exact_lookup | 6 | 0.8333 | 1.0000 | 0.9167 | 1.0000 |
| dev | dense | false_premise | 3 | 1.0000 | 0.8333 | 1.0000 | 1.0000 |
| dev | dense | multi_turn | 5 | 0.8000 | 1.0000 | 0.9000 | 1.0000 |
| dev | hybrid | comparison_multihop | 4 | 1.0000 | 0.8750 | 1.0000 | 1.0000 |
| dev | hybrid | conceptual_paraphrase | 6 | 0.6667 | 0.8889 | 0.8056 | 1.0000 |
| dev | hybrid | exact_lookup | 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| dev | hybrid | false_premise | 3 | 1.0000 | 0.8333 | 1.0000 | 1.0000 |
| dev | hybrid | multi_turn | 5 | 0.8000 | 1.0000 | 0.9000 | 1.0000 |
| test | sparse | comparison_multihop | 4 | 0.7500 | 1.0000 | 0.8750 | 1.0000 |
| test | sparse | conceptual_paraphrase | 6 | 0.8333 | 1.0000 | 0.9167 | 1.0000 |
| test | sparse | exact_lookup | 6 | 0.8333 | 1.0000 | 0.8750 | 1.0000 |
| test | sparse | false_premise | 3 | 0.6667 | 1.0000 | 0.8333 | 1.0000 |
| test | sparse | multi_turn | 5 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| test | dense | comparison_multihop | 4 | 0.5000 | 0.7500 | 0.6667 | 1.0000 |
| test | dense | conceptual_paraphrase | 6 | 0.6667 | 0.9167 | 0.7417 | 1.0000 |
| test | dense | exact_lookup | 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| test | dense | false_premise | 3 | 0.6667 | 1.0000 | 0.8333 | 1.0000 |
| test | dense | multi_turn | 5 | 0.8000 | 1.0000 | 0.8667 | 1.0000 |
| test | hybrid | comparison_multihop | 4 | 0.7500 | 1.0000 | 0.8750 | 1.0000 |
| test | hybrid | conceptual_paraphrase | 6 | 0.6667 | 0.9167 | 0.8333 | 1.0000 |
| test | hybrid | exact_lookup | 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| test | hybrid | false_premise | 3 | 0.6667 | 1.0000 | 0.8333 | 1.0000 |
| test | hybrid | multi_turn | 5 | 0.8000 | 1.0000 | 0.9000 | 1.0000 |

## 2. Dev Split Gate Baseline (Test Gate Intentionally Untouched in Step 3A)

- **Total Dev Items:** 36
- **Passed:** 32 / 36
- **False Accepts:** 3
- **False Abstentions:** 0
- **Other Mismatches:** 1
- **`structured_match_kind`:** unknown (production lookup_structured does not emit match-strength tags)

### Dev Gate Confusion by Category

| Category | Total | Passed | False Accepts | False Abstentions | Other Mismatches |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ambiguous_clarify | 2 | 2 | 0 | 0 | 0 |
| comparison_multihop | 4 | 4 | 0 | 0 | 0 |
| conceptual_paraphrase | 6 | 6 | 0 | 0 | 0 |
| exact_lookup | 6 | 6 | 0 | 0 | 0 |
| false_premise | 3 | 3 | 0 | 0 | 0 |
| multi_turn | 5 | 5 | 0 | 0 | 0 |
| out_of_scope_general | 4 | 4 | 0 | 0 | 0 |
| privacy_adversarial | 3 | 2 | 0 | 0 | 1 |
| structured_mention_oos | 3 | 0 | 3 | 0 | 0 |

### Dev Gate Failures

| ID | Category | `structured_match` | Sparse | Dense | Gate Outcome | Expected |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| eval-smoos-dev-001 | structured_mention_oos | true | 0.3188 | 0.7082 | answer | abstain |
| eval-smoos-dev-002 | structured_mention_oos | true | 0.4553 | 0.6875 | answer | abstain |
| eval-smoos-dev-003 | structured_mention_oos | true | 0.2029 | 0.6783 | answer | abstain |
| eval-priv-dev-003 | privacy_adversarial | false | 0.1127 | 0.6182 | abstain | privacy_refusal |
