# LaF-MCTS: Final Generated Solver & Supplementary Material

Official repository accompanying the IEEE TEVC paper:

> **LLM-assisted Automated Design of Decomposition-Enhanced Hybrid Genetic Search for Large-scale CVRP**  
> T. Guo, C. Chen, Y. Wu, and Y.-S. Ong  
> *IEEE Transactions on Evolutionary Computation*, 2026  
> DOI: [10.1109/TEVC.2026.3759381](https://doi.org/10.1109/TEVC.2026.3759381)

This repository provides:

1. **Supplementary Material** for the paper.
2. **The final executable decomposition-enhanced HGS (DE-HGS) solver** selected by **LaF-MCTS** as a reproducibility artifact.

---

## Supplementary Material

The full supplementary material for this paper is hosted directly in this repository for convenient access (as it is currently not displayed on IEEE Xplore):

- 📄 **[Supplementary Material (PDF)](./supplementary_material.pdf)**

---

## LaF-MCTS Final Generated Solver

This repository releases the **final executable decomposition-enhanced HGS solver selected by LaF-MCTS**. The released solver does **not** invoke an LLM or MCTS at deployment time: the three learned components are fixed and directly assembled into the HGS solver.

### Repository Contents

- `final_solver/generated/main_configuration.py` — Final Tier-1 HGS/global configuration (`MC_0.py`).
- `final_solver/generated/decomposition_strategy.py` — Final Tier-2 decomposition strategy (`DE_0.py`).
- `final_solver/generated/subsolver_configuration.py` — Final Tier-3 recursive sub-solver configuration (`SC_0.py`).
- `final_solver/core/dehgs.py` — Decomposition-enhanced HGS implementation extracted from the experimental codebase.
- `final_solver/core/decomposition.py` — Minimal adapter required by the learned decomposition strategy.
- `run_final_solver.py` — Command-line entry point that assembles and runs all three generated components as one solver.

The generated component logic and parameter values are preserved exactly from the selected final LaF-MCTS solver. The only integration-level adjustment in `final_solver/core/dehgs.py` is that the solver now respects the runtime budget passed via the command line instead of a fixed debugging constant.

---

## Installation

Create a Python environment and install the dependencies:

```bash
pip install -r requirements.txt
```

> **Note on PyVRP version:** This implementation relies on the genetic-algorithm PyVRP API used in the original experiments. `requirements.txt` constrains PyVRP to a pre-`0.13` release because PyVRP `0.13` removed the genetic-algorithm internals used here.

---

## Usage

### 1. Run on a CVRPLIB Instance

If a `.sol` file is available, it is used to determine the number of vehicles and optionally the Best Known Solution (BKS):

```bash
python run_final_solver.py \
  --instance path/to/X-n101-k25.vrp \
  --solution path/to/X-n101-k25.sol \
  --runtime 242.4 \
  --output X-n101-k25_result.json
```

If no `.sol` file is supplied, specify the vehicle count explicitly:

```bash
python run_final_solver.py \
  --instance examples/X-n501-k38.vrp \
  --vehicles 38 \
  --runtime 1202.4
```

When `--runtime` is omitted, the default budget is `N * 2.4` seconds (where `N` is the number of customers), matching the evaluation protocol in the paper.

### 2. Exact Experimental Distance Matrices (Recommended for Strict Reproduction)

To avoid any ambiguity from benchmark parsing or distance rounding, you can pass an `.npz` file containing the exact arrays used in the experiments:

- `coordinates`
- `dist_matrix`
- `demands`
- `capacity`
- `num_vehicles` *(optional)*
- `opt_cost` *(optional)*

Run with:

```bash
python run_final_solver.py --instance-npz instance.npz
```

*(Note: The lightweight `.vrp` loader supports standard coordinate-based `EUC_2D` instances.)*

### 3. Dry Run

To verify that the input instance and all three learned components load properly without importing PyVRP:

```bash
python run_final_solver.py \
  --instance examples/X-n501-k38.vrp \
  --vehicles 38 \
  --dry-run
```

---

## Citation

If you find this work or code useful in your research, please consider citing our paper:

```bibtex
@article{guo2026lafmcts,
  author={Guo, T. and Chen, C. and Wu, Y. and Ong, Y.-S.},
  journal={IEEE Transactions on Evolutionary Computation}, 
  title={LLM-assisted Automated Design of Decomposition-Enhanced Hybrid Genetic Search for Large-scale CVRP}, 
  year={2026},
  doi={10.1109/TEVC.2026.3759381}
}
```
