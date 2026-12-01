# Theorem 1 — Zero-Knowledge Bound

## Statement

Let C be the number of subjects. Any passive attacker with no auxiliary knowledge has advantage exactly 0 in the query-topic indistinguishability game.

## Proof

Without labeled documents, the attacker has no mapping from document IDs to subjects. The returned ID set for any query is therefore independent of the true subject. For every query, the attacker's accuracy is exactly 1/C (chance). Thus:

Advantage = 2(accuracy − 1/C) = 2(1/C − 1/C) = 0

## Validation

At 0% label budget, the observed accuracy is exactly 1/C on both datasets, across every scenario and history length, in both plaintext and encrypted retrieval:

| Dataset | C | Chance (1/C) | Observed accuracy | Observed advantage |
|---|---|---|---|---|
| CQADupStack | 12 | 0.0833 | 0.0833 | 0.00 |
| MultiDoc2Dial | 4 | 0.2500 | 0.2500 | 0.00 |

This confirms the theorem : a zero-knowledge attacker achieves chance-level accuracy, and no leakage is exploitable without auxiliary information.

## What this means

The result establishes the baseline: access-pattern leakage alone, with no auxiliary knowledge, provides no advantage to the attacker. Any successful attack must supply auxiliary knowledge.

This motivates the auxiliary-knowledge assumptions studied in the rest of the project.