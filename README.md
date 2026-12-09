# TVN-PINN

Time-varying normalization (TVN) for physics-informed reconstruction of unsteady incompressible flows from sparse observations.

TVN estimates the mean and scale of each flow variable from the available observations at each sampled time. The transformed Navier–Stokes residual includes the time derivatives of those statistics. Across the reported flow conditions, TVN reduces the time-averaged relative $L_2$ error for every evaluated field compared with the unnormalized Baseline and global normalization (GN).

This project accompanies *Improving physics-informed reconstruction of unsteady flows with time-varying normalization*. The commands below describe the reproduction workflow for the code release.

## Cases

| Case | Training observations per frame | Hidden layers × width | Epochs | TVN statistics |
| --- | --- | --- | ---: | --- |
| Beltrami flow | 5 × 5 × 5 grid | 6 × 64 | 1000 | Savitzky–Golay |
| Lamb–Oseen vortex | 10 × 10 grid | 6 × 64 | 1000 | Savitzky–Golay |
| Cylinder flow (decaying inlet) | 24 × 8 grid | 10 × 64 | 3000 | Cubic smoothing splines |
| Cylinder flow (growing inlet) | 24 × 8 grid | 6 × 64 | 3000 | Savitzky–Golay |

Both cylinder inlet profiles use the same `cylinder` interface. The inlet time scale `--tau` accepts 1, 0.5, 0.25, 0.125, and 0.0625 s.

## Run an experiment

From the repository root, install the dependencies and select a case. The `--method` options are `Baseline` for the unnormalized PINN, `GN` for global normalization, and `TVN` for time-varying normalization.

```sh
python -m pip install -r requirements.txt
python train_sweep.py beltrami --method TVN

python cases/lamb_oseen/generate_data.py --data-root data/lamb_oseen
python train_sweep.py lamb_oseen --method TVN

python train_sweep.py cylinder --inlet decay --tau 0.25 --method TVN --dry-run
python train_sweep.py cylinder --inlet growth --tau 0.25 --method TVN --dry-run
```

Use `--dry-run` to see the resolved command, `--device` to select the PyTorch device, and `--output` to set the run directory. At decay `--tau 0.125`, the launcher selects the archived implementation recorded for each method.

## Data

- **Beltrami flow** generates observations and reference fields from the analytical solution in memory.
- **Lamb–Oseen vortex** provides a generator for the training and validation HDF5 files. It evaluates the analytical solution at 1501 times on a 101 × 101 validation grid by default.
- **Cylinder flow** starts from prepared HDF5 inputs. Put `train.h5`, `validation.h5`, and `metadata.json` in a `case_0_3s/` directory and pass its parent through `--data-root`. The inputs use columns `x,y,t,u,v,p` and 1500 time frames from 0.002 to 3 s.

The default cylinder data directories follow the pattern `data/cylinder_<inlet>/tau_<value>/case_0_3s/`, for example `data/cylinder_growth/tau_0p25/case_0_3s/`.

## Code and reference results

- `cases/` contains the Beltrami, Lamb–Oseen, and cylinder implementations. The model, data processing, and validation routines are in `pinn_model.py`, `utilities.py`, and `validation_func.py`.
- `configs/paper_runs.json` records the arguments and input fingerprints for the 36 manuscript runs.
- `reference_results/` contains the archived per-time relative errors. Run `python check_reference_results.py` to recompute the 111 time-averaged entries in Tables 1 and 2.

The GN comparison follows the preprocessing method of Xu et al. (2025). [PINN-Preprocess](https://github.com/Shengfeng233/PINN-Preprocess) · [Journal article](https://doi.org/10.1016/j.jcp.2025.113837)
