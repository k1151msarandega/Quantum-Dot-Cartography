# Exploratory analyses (not pre-registered)

These were run **after** the pre-registered experiments in `../reproduce/`, in response to reviewer-style questions. None of them was pre-registered or hash-frozen, none changes any
file under `../reproduce/` or `../act/`, and the paper should describe them as **exploratory / preliminary** evidence.

| question | script | result file |
|---|---|---|
| How does n≤5 success degrade when the lever-arm and cross-capacitance prior SDs are 2×, 3×, 5× wider (cold start)? What is the n=0 success of the prior mean? | `cold_start_sweep.py`, `analyze_cold_start.py` | `results/cold_start_tables.txt` |
| Are the reachable devices at 5× clustered in easy regions of parameter space? | `analyze_cold_start.py` (last section) | same file |
| What does one 5× seed look like step by step? | `trace_seed.py` | `results/trace_5x_filter_median_margin_seed.txt` |
| How sensitive is n≤5 success to an unmodelled static offset charge q₀? | `offset_charge_sweep.py`, `analyze_offset_charge.py` | `results/offset_charge_200seed.txt`, `results/offset_charge_first60seeds.txt` |

## Run
```bash
pip install -r ../requirements.txt
bash run_exploratory.sh smoke            # ~2 min, 2 seeds per configuration
bash run_exploratory.sh run              # all sweeps (~1-1.5 h on 2 cores, resumable) and the tables
bash run_exploratory.sh analyze          # tables only, from existing sweep output
```
Per-seed JSON output goes to `exploratory_out/` (not tracked). Numbers can differ in the last digit across CPUs/library builds, as with the main reproduction.

## Designs
* **Benchmark** (as in the paper's v2): 4 dots, target occupation (1,1,1,1), gate box [0, 25]⁴, N=40 particles, readings from the sampled channel (σ=0.05), no rejuvenation before n=10. Only the first five readings are run; n=0 scores the un-updated prior, n=1,2,3,5 are task-scored. A device is *reachable* if the (1,1,1,1) region intersects the box; success is the true ground state at the recommended v* equalling (1,1,1,1).
* **Cold start** (`cold_start_sweep.py m`): the lever-arm (α) and cross-capacitance prior SDs are multiplied by m; E_c SDs and all prior means are unchanged. *Arm A*: devices are drawn from the same widened prior (a calibrated, wider prior; seeds 2000–2199). *Arm B*: the paper's devices (m=1) with only the filter's prior widened, so the same devices are compared across widths (seeds 2000–2059; 48 reachable).
* **Offset charge** (`offset_charge_sweep.py`, env `Q0_HALF`=h): per seed q₀ ~ U(−h,h)⁴ electrons is added to the true device; the filter is unaware. In the constant-interaction model this is exactly a gate shift o = q₀/α, so readings are taken at v+o and recommendations are judged at v*+o. Agent commands stay clipped to [0, 25]; the effective voltage v+o is not clipped. Paired with the m=1 baseline on identical devices/seeds. We also report how often v+o, v*+o leave the box and a box-fair "attainable" subset.

## Limitations (please keep these with any quoted number)
* Same constant-interaction model generates the data and is used for inference (an "inverse crime"): no state-dependent capacitance, valley physics, drift, 1/f or telegraph noise. The offset-charge test is only a static gate shift, so it tests sensitivity to an unmodelled static shift under this offset distribution, not charge noise in general.
* Readout is idealised: per-dot occupation plus i.i.d. Gaussian noise (σ=0.05), no sensor nonlinearity or loss of sensitivity.
* Fixed [0, 25]⁴ box, prior means unshifted, E_c prior not widened, n ≤ 5 readings, a single prior family.
* Confidence intervals are percentile bootstraps over devices (4000 resamples); the 60-seed Arm B and first-60-seed offset analyses have only 48 reachable devices.
