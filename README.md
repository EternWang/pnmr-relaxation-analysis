# Pulsed NMR relaxation in mineral oil

The magnetization recovered more slowly than the echoes decayed. Fitting 15 inversion
recovery measurements gave **T₁ = 52.1 ± 1.1 ms**. The 36 spin echoes gave **T₂ = 44.5 ± 1.1 ms**.

[Lab report](report/PNMR_report.pdf) · [Notebook](notebooks/01_pnmr_relaxation_analysis.ipynb) · [Results](data/processed/summary_results.json)

<img src="figures/t1_fit.svg" width="398" alt="Inversion recovery with the magnitude minimum near 36 ms and standardized fit residuals."> <img src="figures/t2_fit.svg" width="398" alt="Exponential fit to 36 echo maxima and the corresponding standardized residuals.">

The orange curves are weighted fits. The lower panels show the measured amplitude
minus the fit, divided by the amplitude uncertainty. At the longest delays, the
[recovery measurements](data/raw/t1_inversion_recovery.csv) sit above the fitted curve.

A second estimate from the [zero crossing](data/raw/t1_zero_crossing.json)
at 35.5 ± 2.5 ms gives **T₁ = 51.2 ± 3.6 ms** after division by ln 2.

## Picking the echoes

<img src="figures/t2_waveform_with_peaks.svg" width="800" alt="Baseline-subtracted scope trace with the 36 positive maxima marked in orange.">

The [oscilloscope trace](data/raw/DS0001A.CSV) contains 10,000 samples. Before −5 ms
the baseline averaged 118.1 mV with 0.89 mV noise. Starting at 0.5 ms, the
[detector](src/pnmr_showcase/t2.py) requires a height of 8 mV above baseline,
5 mV prominence and 150 samples between [peaks](data/processed/t2_echo_peaks.csv).

The fit errors come from the covariance matrix. The lab report quotes a wider
**T₂ = 45 ± 3 ms** to account for experimental limitations.

## Reproduce the analysis

In a fresh Python 3.10+ environment, run these commands from the repository root.

```bash
python -m pip install -e ".[dev]"
python scripts/run_full_analysis.py
python -m pytest -q
```

The archived peak times reproduce with NumPy 2.3.5 and SciPy 1.16.3 on Python 3.12.
Equal-height peaks can resolve to slightly different samples across versions.
Use `pnmr-run --processed-dir out/data --figures-dir out/figures` to keep the
[archived tables](data/processed/) intact.

Hongyu Wang and Miles Bondoc wrote the UCSB lab report. Hongyu Wang maintains the code.
