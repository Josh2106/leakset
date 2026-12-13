# Paper 1 results summary

## Point metrics (top1 %, top5 %, ATD hops, ATD m)

| Hanoi k=4 | Sensitivity | 13.1 | 30.4 | 4.67 | 5147 |
| Hanoi k=4 | RF | 15.3 | 35.5 | 3.94 | 4281 |
| Hanoi k=4 | MLP | 17.1 | 39.1 | 3.79 | 4056 |
| Hanoi k=4 | GCN | 16.3 | 38.1 | 3.67 | 3964 |
| Hanoi k=4 | LeakSAGE (ours) | 17.1 | 39.3 | 3.79 | 4061 |
| Hanoi k=7 | Sensitivity | 22.5 | 46.1 | 3.51 | 3967 |
| Hanoi k=7 | RF | 24.5 | 48.9 | 3.16 | 3492 |
| Hanoi k=7 | MLP | 26.9 | 52.5 | 2.99 | 3290 |
| Hanoi k=7 | GCN | 24.7 | 49.8 | 2.87 | 3163 |
| Hanoi k=7 | LeakSAGE (ours) | 26.7 | 52.7 | 3.01 | 3323 |
| Net3 k=6 | Sensitivity | 6.7 | 25.9 | 5.39 | 3179 |
| Net3 k=6 | RF | 10.3 | 35.1 | 3.98 | 2182 |
| Net3 k=6 | MLP | 14.0 | 43.8 | 3.68 | 2025 |
| Net3 k=6 | GCN | 11.0 | 39.2 | 3.87 | 2109 |
| Net3 k=6 | LeakSAGE (ours) | 13.5 | 44.1 | 3.76 | 2101 |
| Net3 k=11 | Sensitivity | 8.3 | 28.4 | 5.19 | 3102 |
| Net3 k=11 | RF | 12.9 | 39.4 | 3.56 | 2006 |
| Net3 k=11 | MLP | 17.3 | 50.2 | 3.20 | 1821 |
| Net3 k=11 | GCN | 13.0 | 44.4 | 3.46 | 1981 |
| Net3 k=11 | LeakSAGE (ours) | 17.6 | 50.4 | 3.23 | 1854 |

## Sets at alpha=0.1, LAC

| Hanoi k=4 | Sensitivity | cov 90.0 | size 24.6/31 | len 31.8 km | conn 81% |
| Hanoi k=4 | RF | cov 89.9 | size 19.8/31 | len 25.7 km | conn 29% |
| Hanoi k=4 | MLP | cov 89.9 | size 17.9/31 | len 23.4 km | conn 82% |
| Hanoi k=4 | GCN | cov 90.4 | size 18.8/31 | len 24.2 km | conn 81% |
| Hanoi k=4 | LeakSAGE (ours) | cov 89.8 | size 17.9/31 | len 23.5 km | conn 83% |
| Hanoi k=7 | Sensitivity | cov 90.5 | size 21.2/31 | len 27.5 km | conn 84% |
| Hanoi k=7 | RF | cov 90.5 | size 15.1/31 | len 19.7 km | conn 28% |
| Hanoi k=7 | MLP | cov 90.5 | size 13.1/31 | len 17.1 km | conn 78% |
| Hanoi k=7 | GCN | cov 90.3 | size 14.6/31 | len 18.4 km | conn 68% |
| Hanoi k=7 | LeakSAGE (ours) | cov 90.8 | size 13.1/31 | len 17.1 km | conn 79% |
| Net3 k=6 | Sensitivity | cov 90.0 | size 54.3/92 | len 37.8 km | conn 25% |
| Net3 k=6 | RF | cov 90.3 | size 32.2/92 | len 22.4 km | conn 12% |
| Net3 k=6 | MLP | cov 90.1 | size 20.7/92 | len 13.9 km | conn 51% |
| Net3 k=6 | GCN | cov 89.8 | size 23.6/92 | len 15.7 km | conn 44% |
| Net3 k=6 | LeakSAGE (ours) | cov 90.0 | size 20.3/92 | len 13.6 km | conn 54% |
| Net3 k=11 | Sensitivity | cov 90.3 | size 58.1/92 | len 39.4 km | conn 38% |
| Net3 k=11 | RF | cov 90.4 | size 29.4/92 | len 20.7 km | conn 14% |
| Net3 k=11 | MLP | cov 90.1 | size 17.9/92 | len 12.4 km | conn 52% |
| Net3 k=11 | GCN | cov 90.4 | size 22.4/92 | len 15.1 km | conn 39% |
| Net3 k=11 | LeakSAGE (ours) | cov 90.0 | size 17.5/92 | len 12.1 km | conn 55% |

## Scores x diffusion (LeakSAGE, alpha=0.1)

| Hanoi k=4 | LAC | cov 89.8 | size 17.9 | conn 83% | lam 0.00 |
| Hanoi k=4 | LAC +diff. | cov 89.8 | size 17.9 | conn 83% | lam 0.00 |
| Hanoi k=4 | APS | cov 89.6 | size 18.4 | conn 72% | lam 0.00 |
| Hanoi k=4 | APS +diff. | cov 89.7 | size 18.5 | conn 76% | lam 0.08 |
| Hanoi k=4 | RAPS | cov 89.9 | size 19.1 | conn 66% | lam 0.00 |
| Hanoi k=4 | RAPS +diff. | cov 90.0 | size 19.0 | conn 80% | lam 0.34 |
| Hanoi k=7 | LAC | cov 90.8 | size 13.1 | conn 79% | lam 0.00 |
| Hanoi k=7 | LAC +diff. | cov 90.8 | size 13.1 | conn 79% | lam 0.00 |
| Hanoi k=7 | APS | cov 90.4 | size 13.7 | conn 69% | lam 0.00 |
| Hanoi k=7 | APS +diff. | cov 90.5 | size 13.7 | conn 70% | lam 0.02 |
| Hanoi k=7 | RAPS | cov 90.6 | size 13.9 | conn 59% | lam 0.00 |
| Hanoi k=7 | RAPS +diff. | cov 90.5 | size 13.7 | conn 67% | lam 0.12 |
| Net3 k=6 | LAC | cov 90.0 | size 20.3 | conn 54% | lam 0.00 |
| Net3 k=6 | LAC +diff. | cov 89.8 | size 20.2 | conn 60% | lam 0.14 |
| Net3 k=6 | APS | cov 90.3 | size 23.1 | conn 41% | lam 0.00 |
| Net3 k=6 | APS +diff. | cov 90.0 | size 22.2 | conn 56% | lam 0.24 |
| Net3 k=6 | RAPS | cov 89.9 | size 22.6 | conn 35% | lam 0.00 |
| Net3 k=6 | RAPS +diff. | cov 89.8 | size 21.4 | conn 61% | lam 0.38 |
| Net3 k=11 | LAC | cov 90.0 | size 17.5 | conn 55% | lam 0.00 |
| Net3 k=11 | LAC +diff. | cov 90.1 | size 17.7 | conn 61% | lam 0.18 |
| Net3 k=11 | APS | cov 90.0 | size 20.1 | conn 46% | lam 0.00 |
| Net3 k=11 | APS +diff. | cov 90.1 | size 19.5 | conn 58% | lam 0.20 |
| Net3 k=11 | RAPS | cov 90.2 | size 20.0 | conn 31% | lam 0.00 |
| Net3 k=11 | RAPS +diff. | cov 90.1 | size 18.7 | conn 63% | lam 0.46 |

## Mondrian (leak-flow-conditional), LeakSAGE

| Hanoi k=4 | marginal: small-cov 81.7 all-cov 89.8 size 17.9 bins 95.4/92.2 | mondrian_e0.0: small-cov 90.1 all-cov 90.1 size 17.7 bins 90.7/89.4 | mondrian_e0.2: small-cov 87.8 all-cov 89.9 size 17.7 bins 92.7/89.0 | mondrian_e0.4: small-cov 86.0 all-cov 89.8 size 17.7 bins 94.4/89.1 |
| Hanoi k=7 | marginal: small-cov 84.3 all-cov 90.8 size 13.1 bins 93.4/94.4 | mondrian_e0.0: small-cov 91.2 all-cov 90.6 size 12.9 bins 90.0/90.6 | mondrian_e0.2: small-cov 90.2 all-cov 90.7 size 12.9 bins 91.0/90.8 | mondrian_e0.4: small-cov 88.8 all-cov 90.7 size 13.0 bins 91.8/91.4 |
| Net3 k=6 | marginal: small-cov 81.8 all-cov 90.0 size 20.3 bins 92.4/95.6 | mondrian_e0.0: small-cov 90.3 all-cov 90.0 size 20.9 bins 89.7/89.9 | mondrian_e0.2: small-cov 89.0 all-cov 89.9 size 20.9 bins 90.0/90.7 | mondrian_e0.4: small-cov 87.2 all-cov 90.0 size 20.9 bins 90.7/92.1 |
| Net3 k=11 | marginal: small-cov 82.3 all-cov 90.0 size 17.5 bins 92.3/95.2 | mondrian_e0.0: small-cov 90.0 all-cov 89.7 size 18.0 bins 89.6/89.5 | mondrian_e0.2: small-cov 88.8 all-cov 89.9 size 18.0 bins 90.4/90.4 | mondrian_e0.4: small-cov 87.5 all-cov 90.2 size 18.0 bins 91.2/91.8 |

## Sweep: 90% LAC zone size (% junctions) by k

- hanoi mlp: k=2: 66% (cov 90.3), k=3: 62% (cov 90.0), k=4: 58% (cov 89.9), k=5: 44% (cov 89.8), k=7: 42% (cov 90.5), k=10: 28% (cov 90.3), k=15: 15% (cov 90.3), k=20: 12% (cov 90.8)
- hanoi sage: k=2: 67% (cov 90.5), k=3: 62% (cov 89.4), k=4: 58% (cov 89.8), k=5: 44% (cov 90.0), k=7: 42% (cov 90.8), k=10: 28% (cov 90.1), k=15: 15% (cov 90.4), k=20: 12% (cov 90.8)
- net3 mlp: k=3: 51% (cov 90.4), k=4: 36% (cov 90.3), k=6: 23% (cov 90.1), k=8: 20% (cov 89.7), k=11: 19% (cov 90.1), k=15: 19% (cov 89.6), k=20: 18% (cov 89.5), k=30: 17% (cov 89.8)
- net3 sage: k=3: 49% (cov 90.3), k=4: 35% (cov 90.2), k=6: 22% (cov 90.0), k=8: 20% (cov 89.4), k=11: 19% (cov 90.0), k=15: 18% (cov 89.6), k=20: 17% (cov 89.4), k=30: 16% (cov 89.3)

Zone map example: {'scenario': 4, 'zone_size': 15, 'median_size': 15}
