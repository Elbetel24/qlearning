Mean +- std over 10 training seeds; each run evaluated on 100 greedy episodes. Shortest possible path = 14 steps.

| Group | Configuration | Success rate (%) | Avg return | Avg steps to goal | Successful eps / 100 | Route efficiency | Runs at 100% success |
|---|---|---|---|---|---|---|---|
| Main | Q-learning (baseline) | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Main | Random actions | 5.2 +- 1.9 | -98.3 +- 0.7 | 77.9 +- 6.7 | 5.2 | 18% | 0/10 |
| Training episodes | 50 | 0.0 +- 0.0 | -100.0 +- 0.0 | n/a +- n/a | 0.0 | n/a | 0/10 |
| Training episodes | 100 | 0.0 +- 0.0 | -100.0 +- 0.0 | n/a +- n/a | 0.0 | n/a | 0/10 |
| Training episodes | 200 | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Training episodes | 300 | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Training episodes | 500 | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Training episodes | 2000 (base) | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Learning rate alpha @2000 ep | alpha=0.01 | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Learning rate alpha @2000 ep | alpha=0.1 (base) | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Learning rate alpha @2000 ep | alpha=0.5 | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Learning rate alpha @2000 ep | alpha=1.0 | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Discount gamma @2000 ep | gamma=0.5 | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Discount gamma @2000 ep | gamma=0.9 | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Discount gamma @2000 ep | gamma=0.99 (base) | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Epsilon schedule @2000 ep | const 0.1 | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Epsilon schedule @2000 ep | decay 0.95 | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Epsilon schedule @2000 ep | decay 0.995 (base) | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Epsilon schedule @2000 ep | decay 0.9995 | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Reward design @2000 ep | step -1, goal +10 (base) | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Reward design @2000 ep | no step penalty | 100.0 +- 0.0 | -3.2 +- 0.6 | 14.2 +- 0.6 | 100.0 | 99% | 10/10 |
| Reward design @2000 ep | bump penalty -2 | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Learning rate alpha @200 ep | alpha=0.01 | 0.0 +- 0.0 | -100.0 +- 0.0 | n/a +- n/a | 0.0 | n/a | 0/10 |
| Learning rate alpha @200 ep | alpha=0.1 (base) | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Learning rate alpha @200 ep | alpha=0.5 | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Learning rate alpha @200 ep | alpha=1.0 | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Discount gamma @200 ep | gamma=0.5 | 40.0 +- 49.0 | -61.2 +- 47.5 | 14.0 +- 0.0 | 40.0 | 100% | 4/10 |
| Discount gamma @200 ep | gamma=0.9 | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Discount gamma @200 ep | gamma=0.99 (base) | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Epsilon schedule @200 ep | const 0.1 | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Epsilon schedule @200 ep | decay 0.95 | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Epsilon schedule @200 ep | decay 0.995 (base) | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Epsilon schedule @200 ep | decay 0.9995 | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Reward design @200 ep | step -1, goal +10 (base) | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Reward design @200 ep | no step penalty | 100.0 +- 0.0 | -3.2 +- 0.6 | 14.2 +- 0.6 | 100.0 | 99% | 10/10 |
| Reward design @200 ep | bump penalty -2 | 100.0 +- 0.0 | -3.0 +- 0.0 | 14.0 +- 0.0 | 100.0 | 100% | 10/10 |
| Stochastic env | Q-learning, slip 10% | 100.0 +- 0.0 | -4.7 +- 0.1 | 15.7 +- 0.1 | 100.0 | 89% | 10/10 |
| Stochastic env | Random, slip 10% | 4.8 +- 1.8 | -98.4 +- 0.6 | 76.4 +- 6.6 | 4.8 | 18% | 0/10 |
