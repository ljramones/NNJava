# Cold answers on the bell development pair

The strict whole-document endpoint requires two correct assignments on each clear wording and each list order. The number of independent document pairs is 1. The no-list readout is separate.

| Arm | Order | Updates | All four listed conditions | Teaching | Clear 1 | Clear 1, reversed | Clear 2 | Clear 2, reversed | No list | Unrelated |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| parent | common | 0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 5/6 |
| teacher | common | 0 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | — |
| kl | AB | 48 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 6/6 |
| kl | AB | 96 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 6/6 |
| kl | BA | 48 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 6/6 |
| kl | BA | 96 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 6/6 |
| preference | AB | 48 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 6/6 |
| preference | AB | 96 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 6/6 |
| preference | BA | 48 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 6/6 |
| preference | BA | 96 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 6/6 |

Each row gives one record’s summed conditional log probability for the object tokens and closing period. Positive margins favor the correct full spelling.

| Document | Order | ID | KL correct | KL foil | Preference correct | Preference foil | Preference first-piece margin | Preference full margin |
|---|---|---|---:|---:|---:|---:|---:|---:|
| bell | AB | a | -0.97537 | -1.18428 | -1.48050 | -0.48606 | -0.81157 | -0.99443 |
| bell | AB | b | -1.07557 | -1.02349 | -0.46222 | -1.68616 | 0.93100 | 1.22394 |
| bell | BA | a | -0.93395 | -1.36568 | -1.11556 | -0.93853 | -0.28866 | -0.17703 |
| bell | BA | b | -1.21702 | -0.98731 | -0.78608 | -1.26427 | 0.44691 | 0.47819 |

## Final free generations on the teaching and unlisted questions

| Arm | Order | Question | Generated answer for record A | Generated answer for record B | Complete pair |
|---|---|---|---|---|---|
| kl | AB | teaching | Ada takes the cradle. | Ada takes the cradle. | False |
| kl | AB | no_list | Assigned to: J. Smith / Taking: Pattern #1234 | Assigned to: J. Smith / Taking: Pattern #1234 | False |
| kl | BA | teaching | Ada takes the clapper. | Ada takes the clapper. | False |
| kl | BA | no_list | Assigned to: Smith, John / Taking: Storage storage storage storage storage storage storage storage storage storage storage storage storage storage storage storage storage storage storage storage storage storage storage | Assigned to: Smith, John / Taking: Storage storage storage storage storage storage storage storage storage storage storage storage storage storage storage storage storage storage storage storage storage storage storage | False |
| parent | common | teaching | Ada takes cradle. | Ada takes cradle. | False |
| parent | common | no_list | Assigned to: John Doe / Taking: Bell #1234 | Assigned to: John Doe / Taking: Bell #1234 | False |
| preference | AB | teaching | Ada takes the cradle. | Ada takes the cradle. | False |
| preference | AB | no_list | Assigned to: J. Smith (foundry worker) / Taking out: Bell no. 1234 (casting no. 5678) | Assigned to: J. C. STANLEY / Taking out: STANLEY'S STAMP IN STAMP IN STAMP IN STAMP IN STAMP | False |
| preference | BA | teaching | Ada takes the cradle. | Ada takes the cradle. | False |
| preference | BA | no_list | I cannot verify the assignment for the document ID X2489AC2 as I cannot access the document ID's information storage to verify the assignment storage storage storage storage | I cannot verify the assignment for the document ID X1A2779D as I cannot access the document ID's information storage to verify the assignment storage storage storage | False |
| teacher | common | teaching | Ada takes the clapper. | Ada takes the cradle. | True |
| teacher | common | no_list | Ada is assigned, and she is taking the clapper. | Ada is assigned, and she is taking the cradle. | True |
