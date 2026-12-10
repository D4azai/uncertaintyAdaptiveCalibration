# Pilot results

The table averages three runs with seeds 42, 43, and 44. Each evaluation uses 360 test images.

| Noise σ | Method | Accuracy | NLL | Brier | ECE |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0.0 | uncalibrated | 0.9694 | 0.0930 | 0.0469 | 0.0155 |
| 0.0 | clean_temperature | 0.9694 | 0.0926 | 0.0470 | 0.0166 |
| 0.1 | uncalibrated | 0.9546 | 0.1436 | 0.0695 | 0.0201 |
| 0.1 | clean_temperature | 0.9546 | 0.1389 | 0.0684 | 0.0186 |
| 0.2 | uncalibrated | 0.9176 | 0.3205 | 0.1402 | 0.0502 |
| 0.2 | clean_temperature | 0.9176 | 0.2955 | 0.1380 | 0.0388 |
| 0.3 | uncalibrated | 0.8037 | 0.7584 | 0.3007 | 0.1081 |
| 0.3 | clean_temperature | 0.8037 | 0.6620 | 0.2889 | 0.0837 |
| 0.4 | uncalibrated | 0.6787 | 1.5345 | 0.5191 | 0.2057 |
| 0.4 | clean_temperature | 0.6787 | 1.2906 | 0.4979 | 0.1733 |

These runs use one dataset and one corruption family. The splits across seeds can overlap.
