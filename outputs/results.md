# Wall-following neural network: results

## 1. Dataset
UCI Wall-Following Robot Navigation Data (SCITOS G5 robot, ultrasound sensors).
5456 samples, 24 sensors, 4 classes, 0 missing values, range 0.34 to 5.09.
13.8% of the 24-sensor readings are at or above 5.0 (the apparent range limit).
The class changes only 395 times, so neighbouring samples are very alike.

A fixed 3-threshold rule on the front and left distances (front <= 0.900: sharp right; else left >= 0.901: slight left; else left <= 0.494: slight right; else forward) matches 100.00% of the labels.

| Class | Samples | Share % |
|---|---|---|
| Move-Forward | 2205 | 40.41 |
| Slight-Right-Turn | 826 | 15.14 |
| Sharp-Right-Turn | 2097 | 38.43 |
| Slight-Left-Turn | 328 | 6.01 |

| Simplified distance | Min | Mean | Max | Std |
|---|---|---|---|---|
| front | 0.495 | 1.290 | 5.000 | 0.627 |
| left | 0.340 | 0.681 | 5.000 | 0.343 |
| right | 0.836 | 1.882 | 5.000 | 0.562 |
| back | 0.367 | 1.274 | 5.000 | 0.822 |

## 2. Choosing the architecture (24 sensors, validation data only)
| Hidden layers | Parameters | Validation macro-F1 % |
|---|---|---|
| 8 | 236 | 91.56 ± 1.44 |
| 16 | 468 | 91.64 ± 0.47 |
| 32 | 932 | 91.68 ± 0.36 |
| 32-16 | 1396 | 90.95 ± 1.03 |
| 64-32 | 3812 | 91.04 ± 1.64 |

Chosen: hidden layers 32 (highest mean validation macro-F1).
All candidates are within 0.73 points of each other, so a bigger network does not clearly help here. Treat the choice as a reasonable one, not as proof that it is the best.

Training settings: Adam, learning rate 0.01, batch size 64, at most 300 epochs, early stopping after 30 epochs without a better validation loss (best weights kept). Inputs are standardised with the training set's mean and standard deviation.

## 3. Test results (5 seeds, mean ± standard deviation)
Random split = stratified 70/15/15. Time split = same ratios in recording order.

| Sensors | Split | Model | Accuracy % | Macro-F1 % |
|---|---|---|---|---|
| 2 | random | Majority class | 40.37 ± 0.00 | 14.38 ± 0.00 |
| 2 | random | Linear (softmax regression) | 95.07 ± 0.37 | 93.60 ± 0.41 |
| 2 | random | k-NN (k=5) | 98.39 ± 0.30 | 98.17 ± 0.34 |
| 2 | random | MLP | 99.37 ± 0.18 | 99.36 ± 0.19 |
| 2 | time | Majority class | 44.44 ± 0.00 | 15.38 ± 0.00 |
| 2 | time | Linear (softmax regression) | 92.70 ± 0.05 | 89.49 ± 0.07 |
| 2 | time | k-NN (k=5) | 97.07 ± 0.00 | 96.25 ± 0.00 |
| 2 | time | MLP | 98.83 ± 0.23 | 98.97 ± 0.14 |
| 4 | random | Majority class | 40.37 ± 0.00 | 14.38 ± 0.00 |
| 4 | random | Linear (softmax regression) | 95.29 ± 0.58 | 94.57 ± 0.80 |
| 4 | random | k-NN (k=5) | 96.07 ± 0.46 | 95.65 ± 0.80 |
| 4 | random | MLP | 98.98 ± 0.21 | 98.77 ± 0.31 |
| 4 | time | Majority class | 44.44 ± 0.00 | 15.38 ± 0.00 |
| 4 | time | Linear (softmax regression) | 92.36 ± 0.12 | 89.41 ± 0.11 |
| 4 | time | k-NN (k=5) | 92.80 ± 0.00 | 91.43 ± 0.00 |
| 4 | time | MLP | 98.58 ± 0.36 | 98.77 ± 0.34 |
| 24 | random | Majority class | 40.37 ± 0.00 | 14.38 ± 0.00 |
| 24 | random | Linear (softmax regression) | 69.51 ± 1.45 | 64.01 ± 1.78 |
| 24 | random | k-NN (k=5) | 85.17 ± 1.00 | 84.40 ± 1.43 |
| 24 | random | MLP | 91.63 ± 1.59 | 91.39 ± 1.59 |
| 24 | time | Majority class | 44.44 ± 0.00 | 15.38 ± 0.00 |
| 24 | time | Linear (softmax regression) | 70.84 ± 0.49 | 66.61 ± 0.92 |
| 24 | time | k-NN (k=5) | 77.53 ± 0.00 | 76.84 ± 0.00 |
| 24 | time | MLP | 86.76 ± 1.33 | 85.76 ± 1.60 |

What the numbers show (macro-F1 treats the 4 classes equally, which matters because they are imbalanced):

- 2 sensors: the MLP scores 99.4%, against 93.6% for the linear model and 98.2% for k-NN. On the time split it scores 99.0% (-0.4 points).
- 4 sensors: the MLP scores 98.8%, against 94.6% for the linear model and 95.6% for k-NN. On the time split it scores 98.8% (-0.0 points).
- 24 sensors: the MLP scores 91.4%, against 64.0% for the linear model and 84.4% for k-NN. On the time split it scores 85.8% (-5.6 points).
- The gap between the linear model and the MLP is largest with 24 raw sensors, so the mapping from raw readings to actions is clearly non-linear.
- 2 or 4 simplified distances score higher than 24 raw readings. A likely reason is that taking the minimum over an arc already extracts the information that matters.
- Weakness: samples were taken 9 times a second, so a random split puts near-identical neighbours in both training and test. The time split is the stricter test.

## 4. Per-class results of the saved MLPs (random split, seed 0)
### 2 sensors (trained for 135 epochs)
| Class | Precision % | Recall % | F1 % | Test samples |
|---|---|---|---|---|
| Move-Forward | 100.0 | 99.1 | 99.5 | 331 |
| Slight-Right-Turn | 96.9 | 100.0 | 98.4 | 124 |
| Sharp-Right-Turn | 100.0 | 99.7 | 99.8 | 315 |
| Slight-Left-Turn | 100.0 | 100.0 | 100.0 | 50 |

### 4 sensors (trained for 146 epochs)
| Class | Precision % | Recall % | F1 % | Test samples |
|---|---|---|---|---|
| Move-Forward | 99.4 | 98.5 | 98.9 | 331 |
| Slight-Right-Turn | 97.6 | 98.4 | 98.0 | 124 |
| Sharp-Right-Turn | 99.4 | 100.0 | 99.7 | 315 |
| Slight-Left-Turn | 100.0 | 100.0 | 100.0 | 50 |

### 24 sensors (trained for 60 epochs)
| Class | Precision % | Recall % | F1 % | Test samples |
|---|---|---|---|---|
| Move-Forward | 92.1 | 91.2 | 91.7 | 331 |
| Slight-Right-Turn | 88.5 | 93.5 | 91.0 | 124 |
| Sharp-Right-Turn | 93.9 | 93.0 | 93.5 | 315 |
| Slight-Left-Turn | 95.9 | 94.0 | 94.9 | 50 |

