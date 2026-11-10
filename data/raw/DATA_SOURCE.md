# NASA C-MAPSS Dataset Source Record

- **Dataset Name:** NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set (`FD001`–`FD004`)
- **Dataset Nature:** Simulated data, public NASA dataset (run-to-failure turbofan degradation simulations, not real airline operational telemetry).
- **Source URL Used:** `https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip`
- **Download Date:** 2026-11-11 (`2026-11-10T23:47:46+00:00` UTC)

## Citations (`docs/SPEC.md` §17, Refs 1–2)

1. A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage propagation modeling for aircraft engine run-to-failure simulation," *Int. Conf. on Prognostics and Health Management (PHM)*, 2008.
2. A. Saxena, K. Goebel, "Turbofan Engine Degradation Simulation Data Set," NASA Ames Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA, 2008.

## Verified File List and Row Counts

| File | Subset | Rows | Engines | Columns |
|---|---|---|---|---|
| `train_FD001.txt` | FD001 | 20631 | 100 | 26 |
| `test_FD001.txt` | FD001 | 13096 | 100 | 26 |
| `RUL_FD001.txt` | FD001 | 100 | 100 | 1 |
| `train_FD002.txt` | FD002 | 53759 | 260 | 26 |
| `test_FD002.txt` | FD002 | 33991 | 259 | 26 |
| `RUL_FD002.txt` | FD002 | 259 | 259 | 1 |
| `train_FD003.txt` | FD003 | 24720 | 100 | 26 |
| `test_FD003.txt` | FD003 | 16596 | 100 | 26 |
| `RUL_FD003.txt` | FD003 | 100 | 100 | 1 |
| `train_FD004.txt` | FD004 | 61249 | 249 | 26 |
| `test_FD004.txt` | FD004 | 41214 | 248 | 26 |
| `RUL_FD004.txt` | FD004 | 248 | 248 | 1 |

Additional archive documentation extracted alongside the 12 dataset files: `readme.txt` (2,442 bytes). Note that the upstream `readme.txt` swaps the `FD004` train/test engine counts in its header text; the actual verified files contain 249 train engines and 248 test engines as specified in `docs/SPEC.md` §4.
