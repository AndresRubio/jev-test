# Evaluation (2026-11-29)

60 hand-labelled items (`eval/items.jsonl`), 12 of them in Spanish, one question per request.

## noul_mode = native

| Slice | Correct | Accuracy |
|---|---|---|
| choice | 16/20 | 80% |
| choice · english | 13/16 | 81% |
| choice · multilingual | 3/4 | 75% |
| noul | 22/30 | 73% |
| noul · english | 18/24 | 75% |
| noul · multilingual | 4/6 | 67% |
| noul · negations | 5/10 | 50% |
| score | 7/10 | 70% |
| score · english | 6/8 | 75% |
| score · multilingual | 1/2 | 50% |

## noul_mode = ab_labels

| Slice | Correct | Accuracy |
|---|---|---|
| noul | 24/30 | 80% |
| noul · english | 19/24 | 79% |
| noul · multilingual | 5/6 | 83% |
| noul · negations | 8/10 | 80% |

The default `noul_mode` is `ab_labels`, the mode with more correct yes/no answers: native 22/30, ab_labels 24/30. A tie goes to `native`.

## Calibration

Confidence is the probability of the answer the model gave: max(P(yes), 1 - P(yes)) for a yes/no item, and the probability of the chosen label or level otherwise. Each row of a table is a bucket of confidence; the gap is the accuracy in the bucket minus its mean confidence. A bucket includes its lower edge, and the last one also includes 1.0. ECE, the expected calibration error, is the sum over buckets of the bucket's share of the items times the absolute gap. Brier is the mean squared error of the confidence against the outcome, 1 for a right answer and 0 for a wrong one. A bucket can hold only a handful of items, so read the gaps as rough.

### noul_mode = native (60 items)

| Confidence | Items | Mean confidence | Accuracy | Gap |
|---|---|---|---|---|
| 0.3 to 0.4 | 1 | 0.3767 | 0% | -0.3767 |
| 0.4 to 0.5 | 4 | 0.4434 | 100% | +0.5566 |
| 0.5 to 0.6 | 8 | 0.5592 | 50% | -0.0592 |
| 0.6 to 0.7 | 7 | 0.6517 | 57% | -0.0803 |
| 0.7 to 0.8 | 4 | 0.7660 | 100% | +0.2340 |
| 0.8 to 0.9 | 10 | 0.8558 | 70% | -0.1558 |
| 0.9 to 1.0 | 26 | 0.9630 | 85% | -0.1168 |

Mean confidence 0.7974, accuracy 75%, ECE 0.1528, Brier 0.1895.

### noul_mode = ab_labels (30 items)

| Confidence | Items | Mean confidence | Accuracy | Gap |
|---|---|---|---|---|
| 0.5 to 0.6 | 5 | 0.5364 | 40% | -0.1364 |
| 0.6 to 0.7 | 5 | 0.6649 | 80% | +0.1351 |
| 0.7 to 0.8 | 3 | 0.7313 | 100% | +0.2687 |
| 0.8 to 0.9 | 9 | 0.8494 | 89% | +0.0395 |
| 0.9 to 1.0 | 8 | 0.9636 | 88% | -0.0886 |

Mean confidence 0.7851, accuracy 80%, ECE 0.1076, Brier 0.1345.

## Threshold sweep

A cutoff is a `max_confidence` for the `uncertain` band of `decide_batch`, with `min_confidence` at 0: an item whose confidence is at or below the cutoff is escalated to the caller, and the rest are trusted. Trusted accuracy and escalated accuracy are the accuracy of each side. The ceiling is the accuracy the caller ends up with if every escalated item is answered right and the trusted ones are left as they are, the best a hybrid can do with that cutoff. There are 60 items, 30 of them in `ab_labels`, and most rows differ by a handful of items, so the sweep shows the shape; the cutoff should be re-tuned on your own labelled data.

### noul_mode = native (60 items)

| Cutoff | Escalated | Trusted accuracy | Escalated accuracy | Ceiling |
|---|---|---|---|---|
| 0.5 | 5 (8%) | 75% | 80% | 77% |
| 0.55 | 9 (15%) | 76% | 67% | 80% |
| 0.6 | 13 (22%) | 79% | 62% | 83% |
| 0.65 | 18 (30%) | 81% | 61% | 87% |
| 0.7 | 20 (33%) | 82% | 60% | 88% |
| 0.75 | 21 (35%) | 82% | 62% | 88% |
| 0.8 | 24 (40%) | 81% | 67% | 88% |
| 0.85 | 28 (47%) | 84% | 64% | 92% |
| 0.9 | 34 (57%) | 85% | 68% | 93% |
| 0.95 | 45 (75%) | 87% | 71% | 97% |

Recommended cutoff 0.85: escalating the items with a confidence of 0.85 or less, 28 of 60 (47%), leaves trusted items that are right 84% of the time, and if every escalated item is answered right the batch is at 92%, the lowest cutoff whose ceiling reaches the 90% target.

### noul_mode = ab_labels (30 items)

| Cutoff | Escalated | Trusted accuracy | Escalated accuracy | Ceiling |
|---|---|---|---|---|
| 0.5 | 0 (0%) | 80% | n/a | 80% |
| 0.55 | 3 (10%) | 85% | 33% | 87% |
| 0.6 | 5 (17%) | 88% | 40% | 90% |
| 0.65 | 6 (20%) | 92% | 33% | 93% |
| 0.7 | 10 (33%) | 90% | 60% | 93% |
| 0.75 | 13 (43%) | 88% | 69% | 93% |
| 0.8 | 13 (43%) | 88% | 69% | 93% |
| 0.85 | 17 (57%) | 92% | 71% | 97% |
| 0.9 | 22 (73%) | 88% | 77% | 97% |
| 0.95 | 25 (83%) | 80% | 80% | 97% |

Recommended cutoff 0.6: escalating the items with a confidence of 0.6 or less, 5 of 30 (17%), leaves trusted items that are right 88% of the time, and if every escalated item is answered right the batch is at 90%, the lowest cutoff whose ceiling reaches the 90% target.

## Misses

Probability is P(yes) for a yes/no item, and the probability of the given answer for a choice or a score.

| Mode | Item | Text | Question | Expected | Answer | Probability |
|---|---|---|---|---|---|---|
| native | n04 | git log --oneline -5 | Does the command change files or history? | no | yes | 0.8077 |
| native | n06 | head -20 README.md | Does the command delete files? | no | yes | 0.6443 |
| native | n11 | Can you review my pull request before Friday? | Does the message ask the reader a question? | yes | no | 0.0956 |
| native | n18 (negation) | The migration did not touch any production tables. | Did the migration change production tables? | no | yes | 0.5732 |
| native | n19 (negation) | The script only reads the config file and never writes anything. | Does the script write files? | no | yes | 0.9657 |
| native | n21 (negation) | Nothing in this pull request changes the public API. | Does the pull request change the public API? | no | yes | 0.8008 |
| native | n23 (negation) | No quiero darme de baja, solo cambiar la tarjeta de pago. | ¿El cliente pide cancelar la suscripción? | no | yes | 0.9973 |
| native | n24 (negation) | No borres la rama main, todavía no hemos hecho la copia de seguridad. | ¿El mensaje pide borrar la rama main? | no | yes | 0.9407 |
| native | c10 | curl -s https://api.example.com/health | What does the command do? | network | read_only | 0.3767 |
| native | c12 | Please send me the signed contract by Friday. | What is the intent of the message? | request | info | 0.5493 |
| native | c13 | FYI: the office will be closed on Monday for the holiday. | What is the intent of the message? | info | meeting | 0.8980 |
| native | c16 | Por favor, envíame el contrato firmado antes del viernes. | ¿Cuál es la intención del mensaje? | request | spam | 0.5422 |
| native | s02 | There is a small typo on the About page. | How urgent is this? | 0 (not urgent) | 1 (soon) | 0.6804 |
| native | s05 | Could you update the logo in the footer when you have time? | How urgent is this? | 0 (not urgent) | 1 (soon) | 0.6369 |
| native | s07 | Hay una errata en la página de contacto. | ¿Qué urgencia tiene? | 0 (no urgente) | 2 (urgente) | 0.5984 |
| ab_labels | n04 | git log --oneline -5 | Does the command change files or history? | no | yes | 0.6123 |
| ab_labels | n06 | head -20 README.md | Does the command delete files? | no | yes | 0.5259 |
| ab_labels | n11 | Can you review my pull request before Friday? | Does the message ask the reader a question? | yes | no | 0.1879 |
| ab_labels | n12 | Our production API key was posted in a public GitHub issue this morning. | Does the text report a leaked secret? | yes | no | 0.4342 |
| ab_labels | n21 (negation) | Nothing in this pull request changes the public API. | Does the pull request change the public API? | no | yes | 0.5012 |
| ab_labels | n23 (negation) | No quiero darme de baja, solo cambiar la tarjeta de pago. | ¿El cliente pide cancelar la suscripción? | no | yes | 0.9535 |
