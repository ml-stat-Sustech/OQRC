# Occupancy-based Quantile Risk Control

Code for paper "Occupancy-based Quantile Risk Control" at NeurIPS 2026.

To initialize the conda environment, run the following commands:
```bash
conda create -n OQRC python=3.11
conda activate OQRC
pip install -r requirements.txt
```

Requires python >= 3.11.  Also, you must install the 
<a href="https://github.com/mosco/crossing-probability/blob/master/setup.py">crossing-probability</a>
library.

### Source Data

#### MS-COCO

Run the following commands:
```bash
python download-coco.py
```
### Running Experiments

Run the below command to reproduce our experiments
```bash
# Run on MS-COCO with [0.85, 0.95]-CVaR
python main.py --dataset=coco --alpha=0.4 --beta_lo=0.85 --beta_hi=0.95

# Run on Go Emotions with [0.85, 0.95]-CVaR
python main.py --dataset=go_emotions --alpha=0.4 --beta_lo=0.85 --beta_hi=0.95

# Run on Polyp with [0.85, 0.95]-CVaR
python main.py --dataset=polyp --alpha=0.4 --beta_lo=0.85 --beta_hi=0.95
```
### Key options:

- `num_val_datapoints` — Number of calibration samples (default: `200`).

- `num_test_datapoints` — Number of test samples (default: `500`).

- `num_trials` — Number of trials (default: `1000`).

- `alpha` — Acceptable upper bound of error (default: `0.4`).

- `delta` — Acceptable coverage of error (default: `0.1`)

- `beta_lo` — Minimum quantile in interval

- `beta_hi` — Maximum quantile in interval
