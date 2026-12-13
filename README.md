# ACT: Active Cartography for Quantum Dot Charge Tuning

Code for the method in *Physics-Informed Active Cartography for Quantum Dot
Charge Tuning*. ACT chooses each gate-voltage measurement to learn a device's
capacitance parameters, then uses that belief to pick voltages for the target
charge state (1,1,1,1).

## Run it

Needs Python 3.12 (CPU only).

    pip install -r requirements.txt
    python run_act.py --compare

`--compare` also runs a space-filling (Sobol) baseline on the same simulated
device. Try other devices with `--seed`. A run takes a few minutes.

The device is simulated with [QArray](https://pypi.org/project/qarray/); this
repository does not drive hardware. A single seed illustrates the method and is
not a reproduction of the paper's statistics (see below for that).

## From Python

    from act import run
    result = run(seed=7, steps=120)
    print(result["estimate"], result["target_reached"])

## Reproduce the paper's experiments

`reproduce/` holds the experiment code as it was run, with its pre-registration
files. It needs Linux (or WSL on Windows), bash and Python 3.12.

    cd reproduce
    python3.12 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    bash reproduce.sh check      # verify file hashes (seconds)
    bash reproduce.sh repro20    # 20-seed statistical check (under an hour on 2 cores)
    bash reproduce.sh full       # every experiment (about 40 hours on 2 cores)
    bash reproduce.sh tables     # build the tables from the results of `full`

Agreement with the paper is statistical. Individual seeds can differ noticeably
between machines. `bash reproduce.sh smoke` is a quick pipeline test; its
per-seed FAIL lines are informational.

The pre-registration files keep their original hashes. Files that differ from a
recorded hash are listed, with the reason, in
`reproduce/src/gz_tuning/experiment/release_amendments.json`, and `check` reports
them. Run experiments through `reproduce.sh`.

`act/` is a cleaned-up copy of the same method for experimenting with. Use
`reproduce/` for anything you compare with the paper.

## Exploratory analyses

`exploratory/` holds later, **not pre-registered** analyses (cold-start prior widening, unmodelled offset charge). See `exploratory/README.md`; they do not touch the paper's pre-registered pipeline.

## Layout

| File in `act/` | Contents |
|---|---|
| `loop.py` | the measurement loop |
| `candidate_search.py`, `two_dial.py`, `bald.py`, `fim.py`, `batched_fim.py` | choosing the next measurement |
| `particle_filter.py`, `kalman.py`, `sigma_points.py`, `particle_init.py`, `local_candidates.py` | belief update |
| `rejuvenation.py`, `ref_sampler.py` | resample-move rejuvenation |
| `qarray_env.py`, `qarray_jax.py`, `noise_model.py` | device model |
| `task_success.py` | choosing and scoring the target voltages |
| `model_options.py` | filter settings |

## License

MIT, see `LICENSE`.
