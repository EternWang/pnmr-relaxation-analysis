# Pulsed NMR relaxation in mineral oil

How quickly do spins recover after inversion, and how quickly does a train of spin echoes decay?
We measured both times in a UCSB upper-division physics lab. The two inversion-recovery
estimates agree within their uncertainties. We detected 36 echoes and fitted their decay to estimate T₂.

[Lab report](report/PNMR_report.pdf) · [Analysis notebook](notebooks/01_pnmr_relaxation_analysis.ipynb) · [Numerical results](data/processed/summary_results.json)

<img src="figures/results_dashboard.png" alt="Measured inversion recovery and echo amplitudes with weighted fits. T1 is about 52 ms and T2 about 45 ms." width="900">

## From signal to relaxation time

| Estimate | Input and calculation | Python result (ms) |
| --- | --- | ---: |
| T₁, primary | [Zero crossing](data/raw/t1_zero_crossing.json) at 35.5 ± 2.5 ms, divided by ln 2 | 51.216 ± 3.607 |
| T₁, cross-check | [15 measured amplitudes](data/raw/t1_inversion_recovery.csv) fitted to a magnitude recovery curve with an offset | 52.099 ± 1.079 |
| T₂ | [36 echo maxima](data/processed/t2_echo_peaks.csv) fitted to a single exponential after baseline subtraction | 44.545 ± 1.052 |

The displayed digits match the JSON output. Fit uncertainties come from the covariance matrix with
absolute amplitude errors. The [original report](report/PNMR_report.pdf) gives a T₂ fit of 44.7 ± 1.0 ms
and adopts 45 ± 3 ms to allow for experimental limitations. The automated fit above is within that range.

### Which samples count as echoes?

The [scope export](data/raw/DS0001A.CSV) contains 10,000 samples. Samples before −5 ms give a
baseline of 118.100 mV with 0.891 mV noise. After 0.5 ms, the [detector](src/pnmr_showcase/t2.py)
requires at least 8 mV above baseline, 5 mV prominence and 150 samples between peaks.
The fit combines the baseline noise and a 1 mV peak-picking uncertainty in quadrature.

<img src="figures/t2_waveform_with_peaks.png" alt="The baseline-subtracted waveform with the 36 positive echo maxima marked in orange." width="800">

## Reproduce the analysis

Use Python 3.10 or newer. From the repository root, create a virtual environment and
activate it with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in PowerShell.

```bash
python -m venv .venv
# Activate the environment before installing dependencies.
python -m pip install -e ".[dev]"
python scripts/run_full_analysis.py
python -m pytest -q
```

The script rebuilds [two data files](data/processed/) and [four figures](figures/).
To keep the checked-in outputs intact, use `pnmr-run --processed-dir out/data --figures-dir out/figures`.
The notebook can also be viewed on GitHub. For local execution, install Jupyter Notebook in the same environment.

## Attribution

Hongyu Wang and Miles Bondoc wrote the lab report.
Hongyu Wang maintains the analysis code.
