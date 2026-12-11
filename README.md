# Fan Condition Study

How often do two acoustic anomaly detectors flag normal industrial fans after
the operating or recording conditions change? This study fits a separate normal
profile for each fan section and compares a sound-level baseline with a model
that learns the normal shape of the frequency spectrum. It also checks whether
three known-normal samples from the new condition can improve the
sound-level baseline.

## Run

Use Python 3.9 or later. Download `dev_data_fan.zip` from the
[MIMII DUE dataset on Zenodo](https://zenodo.org/records/4740355). Keep the ZIP
intact and outside version control.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python study.py /path/to/dev_data_fan.zip --output results.json
```

Each section uses an 80/20 split of normal source training recordings for
fitting and calibration. Both approaches use the calibration score's 95th
percentile as their threshold. The sound-level and spectral baselines exclude
target training clips. The adjusted sound-level method subtracts the difference
between the median sound levels of the three target training clips and the
normal source training split. It retains the same source-calibrated threshold.
The offset and threshold are frozen before scoring the
published source and target test clips. The target domain can combine changes
in operating and recording conditions, so the comparison does not isolate a
causal effect of any single factor. This is a per-section comparison of anomaly
scores, not a forecast of failures or a test of transfer to unseen machines.

## Results

The test set contains 1,200 clips: 100 normal and 100 anomalous clips in
each combination of three fan sections and two conditions. The figures below
average the three target-condition results with equal weight.

| Method | False alarm rate | Anomaly detection rate | Mean ROC AUC |
| --- | ---: | ---: | ---: |
| Sound level | 90.3% | 97.3% | 0.7540 |
| Spectral profile | 4.3% | 4.7% | 0.5595 |
| Adjusted sound level | 29.0% | 84.7% | 0.8308 |

With three known-normal target training clips, level adjustment reduced false
alarms in all three sections. Its target false alarm rate still ranged from
2% to 55%. The spectral profile's low false alarm rate came at the expense of
detecting very few anomalies at the chosen threshold. See `results.json` for
section-level scores and thresholds.

Data: Tanabe et al. (2021), *MIMII DUE: Sound Dataset for Malfunctioning
Industrial Machine Investigation and Inspection with Domain Shifts due to
Changes in Operational and Environmental Conditions*, Hitachi, CC BY-NC-SA 4.0.
The [DCASE 2021 task description](https://dcase.community/challenge2021/task-unsupervised-detection-of-anomalous-sounds)
describes the source and target split.
