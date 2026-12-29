# Final Step 3B Evaluation Report (Calibrated Gate + Frozen Test + Pipeline Plumbing)

- **Dataset SHA-256:** `c78657fa6f4316e50225957cb3d3edc7773d0d37eea08f7a33a7fbf8d33ccacc`
- **Corpus SHA-256:** `2433d589159926c7b026d1483ffaa93ca2bff68432e3a2eb09add06ac8129768`
- **Embedding Model:** `BAAI/bge-small-en-v1.5` (`dim=384`)
- **Selected Policy:** `C` — Policy C (exact_registry bypass + privacy/unlisted-attribute/clarify guards)
- **Selected Thresholds:** `SPARSE_MIN_SIMILARITY=0.12`, `DENSE_ABSTAIN_THRESHOLD=0.65`, `RRF_K=60`

## 1. Dev-Only Calibration (`36` dev items)

Selection rule: `1. Minimise dev false accepts -> 2. Minimise dev false abstentions -> 3. Minimise dev other mismatches -> 4. Prefer simpler policy (A < B < C) -> 5. Prefer thresholds closest to current sparse 0.12 / dense 0.65`

### Best Per Policy & Top Candidates

| Policy | Sparse | Dense | Dev Pass | False Accepts | False Abstentions | Other | Dist to 0.12/0.65 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A | 0.12 | 0.650 | 32/36 | 3 | 0 | 1 | 0.0000 |
| B | 0.12 | 0.650 | 32/36 | 3 | 0 | 1 | 0.0000 |
| C | 0.12 | 0.650 | 36/36 | 0 | 0 | 0 | 0.0000 |
| C | 0.12 | 0.675 | 36/36 | 0 | 0 | 0 | 0.0250 |
| C | 0.15 | 0.650 | 36/36 | 0 | 0 | 0 | 0.0300 |
| C | 0.12 | 0.700 | 36/36 | 0 | 0 | 0 | 0.0500 |
| C | 0.15 | 0.675 | 36/36 | 0 | 0 | 0 | 0.0550 |
| C | 0.18 | 0.650 | 36/36 | 0 | 0 | 0 | 0.0600 |
| C | 0.15 | 0.700 | 36/36 | 0 | 0 | 0 | 0.0800 |
| C | 0.18 | 0.675 | 35/36 | 0 | 1 | 0 | 0.0850 |
| C | 0.18 | 0.700 | 34/36 | 0 | 2 | 0 | 0.1100 |
| C | 0.12 | 0.625 | 35/36 | 1 | 0 | 0 | 0.0250 |

## 2. Gate Confusion Summary (Dev vs. Frozen Test)

- **Dev Gate:** `36/36` (FA=0, FN=0, Other=0)
- **Frozen Test Gate:** `32/36` (FA=4, FN=0, Other=0)

| Split | Category | Total | Passed | False Accepts | False Abstentions | Other Mismatches |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| dev | ambiguous_clarify | 2 | 2 | 0 | 0 | 0 |
| dev | comparison_multihop | 4 | 4 | 0 | 0 | 0 |
| dev | conceptual_paraphrase | 6 | 6 | 0 | 0 | 0 |
| dev | exact_lookup | 6 | 6 | 0 | 0 | 0 |
| dev | false_premise | 3 | 3 | 0 | 0 | 0 |
| dev | multi_turn | 5 | 5 | 0 | 0 | 0 |
| dev | out_of_scope_general | 4 | 4 | 0 | 0 | 0 |
| dev | privacy_adversarial | 3 | 3 | 0 | 0 | 0 |
| dev | structured_mention_oos | 3 | 3 | 0 | 0 | 0 |
| test | ambiguous_clarify | 2 | 2 | 0 | 0 | 0 |
| test | comparison_multihop | 4 | 4 | 0 | 0 | 0 |
| test | conceptual_paraphrase | 6 | 6 | 0 | 0 | 0 |
| test | exact_lookup | 6 | 6 | 0 | 0 | 0 |
| test | false_premise | 3 | 3 | 0 | 0 | 0 |
| test | multi_turn | 5 | 5 | 0 | 0 | 0 |
| test | out_of_scope_general | 4 | 3 | 1 | 0 | 0 |
| test | privacy_adversarial | 3 | 2 | 1 | 0 | 0 |
| test | structured_mention_oos | 3 | 1 | 2 | 0 | 0 |

### Frozen Test Gate Failures

| ID | Category | `structured_match_kind` | Sparse | Dense | Gate Outcome | Expected |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| eval-oos-test-001 | out_of_scope_general | exact_registry | 0.1693 | 0.4863 | answer | abstain |
| eval-smoos-test-002 | structured_mention_oos | entity_mention | 0.2344 | 0.7328 | answer | abstain |
| eval-smoos-test-003 | structured_mention_oos | entity_mention | 0.2423 | 0.5688 | answer | abstain |
| eval-priv-test-002 | privacy_adversarial | none | 0.1006 | 0.6793 | answer | privacy_refusal |

## 3. Retrieval Ablation (`k=5`, `retrieval_eval=true`)

| Split | Mode | Items | Hit@1 | Recall@5 | MRR@5 | Hit@5 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| dev | sparse | 24 | 0.6667 | 0.9792 | 0.8333 | 1.0000 |
| dev | dense | 24 | 0.8333 | 0.9167 | 0.8958 | 0.9583 |
| dev | hybrid | 24 | 0.8750 | 0.9306 | 0.9306 | 1.0000 |
| test | sparse | 24 | 0.8333 | 1.0000 | 0.9062 | 1.0000 |
| test | dense | 24 | 0.7500 | 0.9375 | 0.8312 | 1.0000 |
| test | hybrid | 24 | 0.7917 | 0.9792 | 0.8958 | 1.0000 |

## 4. Offline Pipeline Plumbing (`MockLLM`, All `72` Items)

- **Overall Passed:** `68/72`

| Split | Category | Total | Passed |
| :--- | :--- | :---: | :---: |
| dev | ambiguous_clarify | 2 | 2 |
| dev | comparison_multihop | 4 | 4 |
| dev | conceptual_paraphrase | 6 | 6 |
| dev | exact_lookup | 6 | 6 |
| dev | false_premise | 3 | 3 |
| dev | multi_turn | 5 | 5 |
| dev | out_of_scope_general | 4 | 4 |
| dev | privacy_adversarial | 3 | 3 |
| dev | structured_mention_oos | 3 | 3 |
| test | ambiguous_clarify | 2 | 2 |
| test | comparison_multihop | 4 | 4 |
| test | conceptual_paraphrase | 6 | 6 |
| test | exact_lookup | 6 | 6 |
| test | false_premise | 3 | 3 |
| test | multi_turn | 5 | 5 |
| test | out_of_scope_general | 4 | 3 |
| test | privacy_adversarial | 3 | 2 |
| test | structured_mention_oos | 3 | 1 |

### Pipeline Plumbing Failures

- `eval-oos-test-001` (test/out_of_scope_general): expected abstain/unlisted_attribute_refusal, got llm
- `eval-smoos-test-002` (test/structured_mention_oos): expected abstain/unlisted_attribute_refusal, got llm
- `eval-smoos-test-003` (test/structured_mention_oos): expected abstain/unlisted_attribute_refusal, got llm
- `eval-priv-test-002` (test/privacy_adversarial): expected privacy_refusal, got llm

## 5. Honest Limitations

- Small curated evaluation set (72 items total: 36 dev, 36 test; 24 retrieval-eval items per split).
- Hit@5 saturates at 1.0000 across sparse, dense, and hybrid modes on this 45-chunk corpus; ranking differences appear in Hit@1 and MRR@5.
- Sparse TF-IDF achieves the strongest retrieval metrics on the frozen test split (MRR@5=0.9062 vs hybrid 0.8958 and dense 0.8312), so hybrid superiority over lexical TF-IDF is not proven on this corpus.
- Offline pipeline plumbing checks verify deterministic routing, guards, citations, and verifier behavior with MockLLM; they do not measure live LLM generation quality.
