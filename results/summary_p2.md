# Paper 2 results summary

max |torch - onnx fp32| logit diff: 6.10e-05

## Deployment cost

| hanoi k=7 | mlp | fp32 | 299 KB | top1 26.9 | agree -- | lat1 22/30 us | lat4 20 us | session 9.3 MB | params 76319 |
| hanoi k=7 | mlp | int8s | 89 KB | top1 26.4 | agree 54 | lat1 24/33 us | lat4 25 us | session 9.3 MB | params 76319 |
| hanoi k=7 | mlp | int8d | 80 KB | top1 26.7 | agree 91 | lat1 20/27 us | lat4 22 us | session 9.0 MB | params 76319 |
| hanoi k=7 | gcn | fp32 | 42 KB | top1 24.7 | agree -- | lat1 43/52 us | lat4 47 us | session 9.1 MB | params 9281 |
| hanoi k=7 | gcn | int8s | 22 KB | top1 23.1 | agree 52 | lat1 68/80 us | lat4 80 us | session 9.7 MB | params 9281 |
| hanoi k=7 | gcn | int8d | 19 KB | top1 24.4 | agree 80 | lat1 42/53 us | lat4 48 us | session 9.4 MB | params 9281 |
| hanoi k=7 | sage | fp32 | 167 KB | top1 26.7 | agree -- | lat1 135/159 us | lat4 129 us | session 9.8 MB | params 40193 |
| hanoi k=7 | sage | int8s | 71 KB | top1 26.9 | agree 74 | lat1 207/232 us | lat4 202 us | session 10.4 MB | params 40193 |
| hanoi k=7 | sage | int8d | 65 KB | top1 26.8 | agree 87 | lat1 134/162 us | lat4 126 us | session 10.2 MB | params 40193 |
| net3 k=11 | mlp | fp32 | 364 KB | top1 17.3 | agree -- | lat1 22/29 us | lat4 23 us | session 9.3 MB | params 93020 |
| net3 k=11 | mlp | int8s | 106 KB | top1 15.9 | agree 45 | lat1 25/34 us | lat4 26 us | session 9.3 MB | params 93020 |
| net3 k=11 | mlp | int8d | 97 KB | top1 16.7 | agree 74 | lat1 21/31 us | lat4 24 us | session 9.2 MB | params 93020 |
| net3 k=11 | gcn | fp32 | 76 KB | top1 13.0 | agree -- | lat1 94/111 us | lat4 79 us | session 9.3 MB | params 9537 |
| net3 k=11 | gcn | int8s | 31 KB | top1 9.8 | agree 25 | lat1 166/189 us | lat4 161 us | session 9.9 MB | params 9537 |
| net3 k=11 | gcn | int8d | 52 KB | top1 12.4 | agree 59 | lat1 90/109 us | lat4 73 us | session 9.3 MB | params 9537 |
| net3 k=11 | sage | fp32 | 205 KB | top1 17.6 | agree -- | lat1 328/380 us | lat4 200 us | session 10.0 MB | params 41489 |
| net3 k=11 | sage | int8s | 84 KB | top1 15.7 | agree 51 | lat1 477/548 us | lat4 367 us | session 10.7 MB | params 41489 |
| net3 k=11 | sage | int8d | 102 KB | top1 16.9 | agree 67 | lat1 316/349 us | lat4 201 us | session 10.3 MB | params 41489 |

## Coverage under quantization (LAC, alpha=0.1)

| hanoi k=4 | mlp | fp32 89.9 size 17.9 | S naive 89.1 (worst 88) recal 89.7 size 18.0 | D naive 89.9 (worst 89) recal 90.0 size 17.9 |
| hanoi k=4 | gcn | fp32 90.4 size 18.8 | S naive 86.9 (worst 85) recal 90.3 size 19.2 | D naive 90.2 (worst 90) recal 90.3 size 18.8 |
| hanoi k=4 | sage | fp32 89.8 size 17.9 | S naive 89.6 (worst 88) recal 90.0 size 18.0 | D naive 89.6 (worst 89) recal 90.0 size 17.9 |
| hanoi k=7 | mlp | fp32 90.5 size 13.1 | S naive 88.9 (worst 87) recal 90.6 size 13.2 | D naive 90.4 (worst 89) recal 90.5 size 13.1 |
| hanoi k=7 | gcn | fp32 90.3 size 14.6 | S naive 86.0 (worst 82) recal 90.2 size 15.7 | D naive 89.8 (worst 89) recal 90.3 size 14.6 |
| hanoi k=7 | sage | fp32 90.8 size 13.1 | S naive 90.6 (worst 90) recal 90.7 size 13.1 | D naive 90.7 (worst 90) recal 90.7 size 13.1 |
| net3 k=6 | mlp | fp32 90.1 size 20.7 | S naive 88.3 (worst 87) recal 90.5 size 21.7 | D naive 89.1 (worst 88) recal 90.0 size 21.2 |
| net3 k=6 | gcn | fp32 89.8 size 23.6 | S naive 75.0 (worst 72) recal 90.2 size 36.5 | D naive 88.2 (worst 88) recal 90.0 size 25.0 |
| net3 k=6 | sage | fp32 90.0 size 20.3 | S naive 87.6 (worst 87) recal 90.0 size 21.5 | D naive 88.8 (worst 88) recal 90.0 size 21.0 |
| net3 k=11 | mlp | fp32 90.1 size 17.9 | S naive 86.8 (worst 83) recal 90.1 size 19.4 | D naive 89.0 (worst 88) recal 89.9 size 18.5 |
| net3 k=11 | gcn | fp32 90.4 size 22.4 | S naive 74.0 (worst 49) recal 90.5 size 36.9 | D naive 88.5 (worst 86) recal 90.4 size 23.6 |
| net3 k=11 | sage | fp32 90.0 size 17.5 | S naive 82.4 (worst 61) recal 90.3 size 22.0 | D naive 88.5 (worst 88) recal 90.1 size 18.3 |

## Shift (LeakSAGE)

| hanoi k=4 | 1 sensor failed | fp32 | orig 71.7 (54) | recal 90.2 | size 15.9->22.9 | top1 10.6 |
| hanoi k=4 | 1 sensor failed | int8d | orig 71.6 (54) | recal 90.3 | size 15.9->22.9 | top1 10.6 |
| hanoi k=4 | 2 sensors failed | fp32 | orig 64.9 (54) | recal 90.1 | size 15.2->25.2 | top1 8.4 |
| hanoi k=4 | 2 sensors failed | int8d | orig 64.8 (53) | recal 90.2 | size 15.2->25.2 | top1 8.4 |
| hanoi k=4 | Demand $\pm$15\% | fp32 | orig 79.3 | recal 90.5 | size 16.2->20.3 | top1 14.9 |
| hanoi k=4 | Demand $\pm$15\% | int8d | orig 79.3 | recal 90.4 | size 16.2->20.3 | top1 15.0 |
| hanoi k=7 | 1 sensor failed | fp32 | orig 73.9 (56) | recal 90.0 | size 12.4->18.5 | top1 19.2 |
| hanoi k=7 | 1 sensor failed | int8d | orig 74.0 (56) | recal 90.0 | size 12.5->18.5 | top1 19.2 |
| hanoi k=7 | 2 sensors failed | fp32 | orig 63.3 (51) | recal 89.8 | size 12.0->21.9 | top1 15.2 |
| hanoi k=7 | 2 sensors failed | int8d | orig 63.5 (51) | recal 89.8 | size 12.1->21.9 | top1 15.2 |
| hanoi k=7 | Demand $\pm$15\% | fp32 | orig 76.6 | recal 90.6 | size 11.2->16.1 | top1 22.8 |
| hanoi k=7 | Demand $\pm$15\% | int8d | orig 76.7 | recal 90.5 | size 11.2->16.1 | top1 22.7 |
| net3 k=6 | 1 sensor failed | fp32 | orig 69.4 (60) | recal 89.9 | size 20.3->43.8 | top1 9.4 |
| net3 k=6 | 1 sensor failed | int8d | orig 70.1 (60) | recal 89.9 | size 21.1->44.0 | top1 9.2 |
| net3 k=6 | 2 sensors failed | fp32 | orig 54.4 (41) | recal 89.7 | size 20.6->58.2 | top1 6.7 |
| net3 k=6 | 2 sensors failed | int8d | orig 55.4 (43) | recal 89.7 | size 21.5->58.2 | top1 6.6 |
| net3 k=6 | Demand $\pm$15\% | fp32 | orig 63.7 | recal 89.6 | size 15.9->36.7 | top1 8.9 |
| net3 k=6 | Demand $\pm$15\% | int8d | orig 64.4 | recal 89.6 | size 16.5->37.0 | top1 8.8 |
| net3 k=11 | 1 sensor failed | fp32 | orig 75.5 (61) | recal 90.0 | size 17.0->32.8 | top1 13.6 |
| net3 k=11 | 1 sensor failed | int8d | orig 75.4 (61) | recal 90.0 | size 17.7->33.4 | top1 13.1 |
| net3 k=11 | 2 sensors failed | fp32 | orig 63.7 (49) | recal 90.0 | size 16.9->44.5 | top1 10.7 |
| net3 k=11 | 2 sensors failed | int8d | orig 64.0 (50) | recal 90.0 | size 17.6->44.6 | top1 10.5 |
| net3 k=11 | Demand $\pm$15\% | fp32 | orig 61.9 | recal 89.6 | size 13.0->35.0 | top1 12.5 |
| net3 k=11 | Demand $\pm$15\% | int8d | orig 61.9 | recal 89.7 | size 13.4->35.3 | top1 12.1 |

## Noise sweep (LeakSAGE, LAC)

| hanoi k=4 | fp32 | sigma 0.05 | orig 94.8 size 18.7 | recal 90.5 size 16.9 | top1 20.2 |
| hanoi k=4 | fp32 | sigma 0.1 | orig 90.5 size 18.0 | recal 90.5 size 18.0 | top1 17.2 |
| hanoi k=4 | fp32 | sigma 0.2 | orig 74.4 size 15.2 | recal 90.1 size 20.6 | top1 13.4 |
| hanoi k=4 | fp32 | sigma 0.3 | orig 60.3 size 12.7 | recal 90.1 size 22.4 | top1 11.4 |
| hanoi k=4 | int8d | sigma 0.05 | orig 94.7 size 18.7 | recal 90.6 size 17.0 | top1 20.3 |
| hanoi k=4 | int8d | sigma 0.1 | orig 90.3 size 18.0 | recal 90.4 size 18.0 | top1 17.5 |
| hanoi k=4 | int8d | sigma 0.2 | orig 74.6 size 15.2 | recal 90.0 size 20.6 | top1 13.5 |
| hanoi k=4 | int8d | sigma 0.3 | orig 60.2 size 12.6 | recal 89.9 size 22.4 | top1 11.3 |
| hanoi k=7 | fp32 | sigma 0.05 | orig 96.5 size 13.4 | recal 90.8 size 10.8 | top1 32.0 |
| hanoi k=7 | fp32 | sigma 0.1 | orig 90.5 size 13.0 | recal 90.5 size 12.9 | top1 26.8 |
| hanoi k=7 | fp32 | sigma 0.2 | orig 67.9 size 10.5 | recal 90.1 size 17.6 | top1 19.7 |
| hanoi k=7 | fp32 | sigma 0.3 | orig 48.6 size 7.8 | recal 90.4 size 20.5 | top1 15.9 |
| hanoi k=7 | int8d | sigma 0.05 | orig 96.5 size 13.5 | recal 90.7 size 10.8 | top1 31.9 |
| hanoi k=7 | int8d | sigma 0.1 | orig 90.6 size 13.0 | recal 90.4 size 12.9 | top1 26.8 |
| hanoi k=7 | int8d | sigma 0.2 | orig 68.2 size 10.6 | recal 90.2 size 17.6 | top1 19.7 |
| hanoi k=7 | int8d | sigma 0.3 | orig 48.7 size 7.9 | recal 90.3 size 20.5 | top1 15.8 |
| net3 k=6 | fp32 | sigma 0.05 | orig 95.4 size 21.2 | recal 90.4 size 17.2 | top1 15.6 |
| net3 k=6 | fp32 | sigma 0.1 | orig 90.3 size 20.5 | recal 90.1 size 20.3 | top1 13.6 |
| net3 k=6 | fp32 | sigma 0.2 | orig 72.6 size 17.8 | recal 90.5 size 30.5 | top1 10.3 |
| net3 k=6 | fp32 | sigma 0.3 | orig 57.2 size 15.3 | recal 90.4 size 39.5 | top1 7.9 |
| net3 k=6 | int8d | sigma 0.05 | orig 95.3 size 22.0 | recal 90.4 size 17.8 | top1 15.1 |
| net3 k=6 | int8d | sigma 0.1 | orig 90.7 size 21.2 | recal 90.6 size 21.1 | top1 13.1 |
| net3 k=6 | int8d | sigma 0.2 | orig 73.4 size 18.4 | recal 90.4 size 30.8 | top1 10.1 |
| net3 k=6 | int8d | sigma 0.3 | orig 57.9 size 15.9 | recal 90.5 size 39.7 | top1 7.9 |
| net3 k=11 | fp32 | sigma 0.05 | orig 95.1 size 18.1 | recal 90.6 size 14.7 | top1 20.5 |
| net3 k=11 | fp32 | sigma 0.1 | orig 90.2 size 17.4 | recal 90.3 size 17.5 | top1 17.6 |
| net3 k=11 | fp32 | sigma 0.2 | orig 72.5 size 14.8 | recal 90.1 size 25.8 | top1 13.3 |
| net3 k=11 | fp32 | sigma 0.3 | orig 56.0 size 12.5 | recal 90.2 size 34.1 | top1 10.7 |
| net3 k=11 | int8d | sigma 0.05 | orig 94.8 size 18.7 | recal 90.5 size 15.6 | top1 19.6 |
| net3 k=11 | int8d | sigma 0.1 | orig 89.8 size 18.0 | recal 90.2 size 18.2 | top1 17.1 |
| net3 k=11 | int8d | sigma 0.2 | orig 72.7 size 15.4 | recal 90.6 size 26.6 | top1 13.4 |
| net3 k=11 | int8d | sigma 0.3 | orig 56.7 size 12.9 | recal 90.3 size 34.6 | top1 10.6 |
