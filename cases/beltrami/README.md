# Beltrami flow

This case reconstructs the 3D Beltrami flow on $[-1,1]^3$ over $t \in [0,2.5]$ at $Re=1$. The analytical solution in `exact.py` generates the observations and validation fields.

Run from the repository root.

```bash
python -m pip install numpy torch matplotlib
python cases/beltrami/train.py --method TVN
```

Choose `Baseline`, `GN`, or `TVN` with `--method`. The defaults in `config.py` match the paper's 1,000-epoch training setup. Add `--epochs 1` to check the training and validation pipeline.

Outputs are saved in `cases/beltrami/runs_lhs/`. After training all three methods, run `python cases/beltrami/plot.py` to compare the per-time relative $L_2$ errors. Use `--output` to select another directory for training and plotting.

The bundled SOAP optimizer is distributed with its [MIT license](../../third_party/SOAP_LICENSE.txt).
