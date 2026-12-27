<a id="readme-top"></a>



<!-- PROJECT SHIELDS -->
[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![LinkedIn][linkedin-shield]][linkedin-url]



<!-- PROJECT LOGO -->
<br />
<div align="center">
  <a href="https://github.com/git-suwalkaaditya/federated-gbdt-rul">
    <img src="images/logo.png" alt="Logo" width="90" height="90">
  </a>

  <h3 align="center">Differentially Private Federated GBDT for Remaining Useful Life Prediction</h3>

  <p align="center">
    Several companies train one failure-prediction model together, without sharing their sensor data.
    <br />
    <a href="#code-guide"><strong>Explore the code guide »</strong></a>
    <br />
    <br />
    <a href="#results">View Results</a>
    ·
    <a href="https://github.com/git-suwalkaaditya/federated-gbdt-rul/issues">Report Bug</a>
    ·
    <a href="https://github.com/git-suwalkaaditya/federated-gbdt-rul/issues">Request Feature</a>
  </p>
</div>



<!-- TABLE OF CONTENTS -->
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#how-it-works">How It Works</a></li>
        <li><a href="#results">Results</a></li>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li>
      <a href="#usage">Usage</a>
      <ul>
        <li><a href="#reproduce-the-paper">Reproduce the Paper</a></li>
        <li><a href="#options">Options</a></li>
        <li><a href="#output-files">Output Files</a></li>
      </ul>
    </li>
    <li>
      <a href="#code-guide">Code Guide</a>
      <ul>
        <li><a href="#repository-layout">Repository Layout</a></li>
        <li><a href="#how-the-files-work-together">How the Files Work Together</a></li>
        <li><a href="#core-modules">Core Modules</a></li>
        <li><a href="#checks">Checks</a></li>
      </ul>
    </li>
    <li><a href="#privacy-guarantee">Privacy Guarantee</a></li>
    <li><a href="#roadmap">Roadmap</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#citation">Citation</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>


<!-- ABOUT THE PROJECT -->
## About The Project

[![Workflow of the framework][product-screenshot]](#how-it-works)

An airline sees only a few engine failures of its own, too few to train a good model, and it will not share its raw
sensor data. This project lets an engine manufacturer (OEM) and four airlines train a common model anyway:

- **Federated:** each participant uploads only sums of gradients, never raw records.
- **Private:** Gaussian noise on those sums gives a formal differential privacy (DP) guarantee.
- **Two-stage:** a classifier first decides whether a fault has started. Only then does a regressor estimate
  the remaining useful life (RUL).
- **Realistic in time:** failures appear gradually over six years, and the models are retrained every year.

The gradient boosting (GBDT), the federated protocol and the privacy accounting are written from scratch in NumPy.

<p align="right">(<a href="#readme-top">back to top</a>)</p>


<!-- HOW IT WORKS -->
### How It Works

**Why sums are enough.** Think of a class average. The teacher needs only the total marks and the number of students
from each section, not every student's marks. A boosted tree is similar: every split and leaf value depends on the
data only through sums of gradients `g` and hessians `h`. Adding the participants' sums gives the same tree as pooling
their data.

**Why noise is still needed.** If you know everyone's marks but one, the total reveals the last one. The noise is large
enough to hide the largest effect that any single record can have.

<p align="center"><img src="figures/fig03_two_stage.png" width="640" alt="Two-stage model: labels for the classifier, capped remaining life for the regressor, and the decision at prediction time"></p>

| Stage | Trained on | Used for |
|---|---|---|
| 1. Classifier `C` | first 20 cycles = healthy, last 50 cycles of failed engines = faulty | Has a fault started? |
| 2. Regressor `R` | all cycles of failed engines, target `min(RUL, 125)` | How many cycles are left? |

An engine that is not flagged by `C` gets RUL = 125. A flagged engine gets the value of `R`.

<p align="right">(<a href="#readme-top">back to top</a>)</p>


<!-- RESULTS -->
### Results

Official FD001 test set (100 engines), mean of six random assignments of engines to participants. Lower is better.

| RMSE (cycles) | Year 3 | Year 4 | Year 5 | Year 6 |
|---|---|---|---|---|
| Local (each airline alone) | 29.8 | 24.7 | 22.7 | 22.6 |
| OEM model (never replaced) | 23.0 | 23.0 | 23.0 | 23.0 |
| Centralized (data pooled) | 23.3 | 20.7 | 20.2 | 20.2 |
| **Federated** | 23.6 | 20.8 | 20.4 | **20.2** |
| **Federated + DP, ε = 10 per year** | 25.5 | 22.5 | 21.6 | **21.6** |
| Federated + DP, ε = 5 per year | 28.9 | 23.7 | 22.0 | 22.2 |
| Federated + DP, ε = 1 per year | 58.7 | 42.6 | 36.8 | 37.2 |

- Federated training matches centralized training.
- It beats the OEM model from year 4, once enough airline failures have been pooled. In year 3 it does not.
- Privacy at ε = 10 per year costs 1.4 cycles in year 6. ε = 1 is too strict for a fleet of 100 engines.

<p align="center"><img src="figures/fig12_regimes.png" width="720" alt="RMSE of the local, OEM, centralized and federated models by year"></p>
<p align="center"><sub>RMSE by year. Left (test A): airline engines still in service. Right (test B): official test set. Bars: one standard deviation over six runs.</sub></p>

All tables are in [RESULTS.md](RESULTS.md), and the raw numbers are in [`results/`](results).

<p align="right">(<a href="#readme-top">back to top</a>)</p>


<!-- BUILT WITH -->
### Built With

* [![Python][Python-shield]][Python-url]
* [![NumPy][NumPy-shield]][NumPy-url]
* [![pandas][pandas-shield]][pandas-url]
* [![Matplotlib][Matplotlib-shield]][Matplotlib-url]
* [![scikit-learn][sklearn-shield]][sklearn-url] (only for the comparison in `verify_section51.py`)

<p align="right">(<a href="#readme-top">back to top</a>)</p>


<!-- GETTING STARTED -->
## Getting Started

Follow these steps to get a local copy running. No GPU is needed.

### Prerequisites

* Python. The code was tested with Python 3.13, NumPy 2.5, pandas 3.0, Matplotlib 3.11 and scikit-learn 1.9.
* The NASA C-MAPSS data (*CMAPSS Jet Engine Simulated Data*), free from the
  [NASA open data portal](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data).

### Installation

1. Clone the repo
   ```sh
   git clone https://github.com/git-suwalkaaditya/federated-gbdt-rul.git
   cd federated-gbdt-rul
   ```
2. Install the packages
   ```sh
   pip install -r requirements.txt
   ```
3. Put three files of the NASA data in a folder named `CMAPSSData`
   ```
   CMAPSSData/
   ├── train_FD001.txt
   ├── test_FD001.txt
   └── RUL_FD001.txt
   ```
4. Check the installation (a few seconds, needs no data)
   ```sh
   python sanity_check.py
   ```

<p align="right">(<a href="#readme-top">back to top</a>)</p>


<!-- USAGE EXAMPLES -->
## Usage

Run one assignment of engines without DP (1 to 2 minutes):

```sh
python run_experiment.py --data CMAPSSData --out results/demo
```

Add private training with a yearly budget of ε = 10:

```sh
python run_experiment.py --data CMAPSSData --dp-eps 10 --out results/demo_dp
```

### Reproduce the Paper

Times are for two CPU cores.

| Paper | Command | Time |
|---|---|---|
| Section 5.1 | `python verify_section51.py --data CMAPSSData` | 15 s |
| Tables 3, 4, 6, 7 | `python run_experiment.py --data CMAPSSData --repeats 6 --jobs 2 --dp-eps 1 5 10 --out results/main` | 6 min |
| Table 5 | `python run_experiment.py --data CMAPSSData --repeats 6 --jobs 2 --n-faulty 15 --out results/nf15`<br>Repeat with `30`, `75` and `100` (`50` is the main run) | 3 to 6 min each |
| Section 5.4, repeated alarms | `python run_experiment.py --data CMAPSSData --repeats 6 --jobs 2 --consec 3 --out results/consec3`<br>Repeat with `5` | 5 min each |
| Section 5.5, histogram DP | `python run_experiment.py --data CMAPSSData --repeats 6 --jobs 2 --dp-split hist --dp-eps 5 20 --out results/hist` | 7 min |
| Figures 2, 3, 12, 13, 14 | `python make_figures.py --results results/main --out figures` | a few seconds |

### Options

Main options of `run_experiment.py`:

| Option | Default | Meaning |
|---|---|---|
| `--repeats` | `1` | Number of random assignments. With `1`, engines are assigned in fixed blocks |
| `--jobs` | `1` | Parallel processes |
| `--dp-eps` | none | One or more yearly privacy budgets ε |
| `--dp-split` | `random` | `random` or `hist` trees under DP |
| `--dp-unit` | `record` | Protect one cycle (`record`) or a whole engine (`engine`, much more noise) |
| `--n-faulty` | `50` | Length of the faulty window used as labels |
| `--consec` | `1` | Flagged cycles in a row before an alarm |
| `--window` | `5` | Moving-average length (`1` = raw sensors only) |
| `--seed` | `42` | Seed of the first assignment |

Run `python run_experiment.py --help` for the full list.

### Output Files

| File | Content |
|---|---|
| `summary_all_repeats.csv` | Every metric for each repeat, year and regime |
| `table_<metric>_mean.csv`, `_std.csv` | The same, averaged over the repeats |
| `per_engine_predictions.csv` | True and predicted RUL of every engine |
| `federated_communication.csv` | Exchanges and numbers uploaded |
| `*.png` | Quick plots |

Metrics: `test_RMSE` and `test_S1` use the official test set. `RMSE_all` and `S1_all` use all airline engines in service.
`S1_flagged` covers only flagged engines, so do not compare regimes with it.

<p align="right">(<a href="#readme-top">back to top</a>)</p>


<!-- CODE GUIDE -->
## Code Guide

### Repository Layout

```
├── cmapss.py               data, labels, metrics
├── dp.py                   privacy accounting
├── fl_client.py            what a participant does
├── fl_server.py            what the server does, and the training loop
├── run_experiment.py       the full six-year experiment
├── make_figures.py         paper figures 2, 3, 12, 13, 14
├── sanity_check.py         test on synthetic data
├── test_dp_guarantee.py    test of the privacy guarantee
├── verify_section51.py     checks against centralized training and scikit-learn
├── xgb_reference.py        optional check against XGBoost
├── figures/                figures drawn by make_figures.py
├── images/                 logo
├── results/                CSV output of all experiments in the paper
└── RESULTS.md              all result tables
```

### How the Files Work Together

```mermaid
flowchart LR
    A["cmapss.py<br/>data and labels"] --> B["run_experiment.py<br/>years and regimes"]
    D["dp.py<br/>noise level"] --> B
    B --> S["fl_server.py<br/>grows the trees"]
    S -- "splits, trees" --> C["fl_client.py<br/>one per participant"]
    C -- "noisy sums of g, h" --> S
    B --> R["results/*.csv"]
    R --> F["make_figures.py"]
```

### Core Modules

<details open>
<summary><b><code>cmapss.py</code></b>: data, labels and metrics</summary>

| Function | What it does |
|---|---|
| `load_fd` | Reads a C-MAPSS file and adds the lifetime of each engine |
| `assign_clients` | Splits the 100 engines: OEM 15, airlines 30 / 20 / 20 / 15 |
| `sensor_selection` | Drops constant sensors, using the OEM's data only (14 of 21 remain) |
| `add_features` | Adds a 5-cycle moving average of each sensor (28 features in total) |
| `snapshot` | Cuts a participant's data at cycle 50 *T* and hides the lifetime of running engines |
| `clf_dataset`, `reg_dataset` | Build the training sets of the two stages |
| `detect_fault` | First cycle that the classifier flags (prediction time only) |
| `s1_score`, `rmse` | PHM08 score *S* and RMSE |

</details>

<details open>
<summary><b><code>fl_client.py</code></b>: the participant</summary>

`FLClient` holds the raw rows and never returns them. For every tree it:

1. updates and clips its gradients (`begin_tree`);
2. uploads sums with its share of the noise: `node_sums` for leaves, or `histograms` for the exact protocol;
3. sends its rows down the splits chosen by the server (`apply_splits`);
4. adds the finished tree to its local predictions (`end_tree`).

</details>

<details open>
<summary><b><code>fl_server.py</code></b>: the server and the training loop</summary>

| Name | What it does |
|---|---|
| `GBDTParams` | All settings of one model |
| `train_federated_gbdt` | Main entry point. One data set in the list gives local or centralized training, several give federated training |
| `_build_tree` | Grows one tree level by level from the summed statistics |
| `_best_split` | Finds the split with the largest gain (exact protocol) |
| `merged_quantile_edges` | Common bin edges from the participants' local quantiles (non-private mode) |
| `FedGBDTModel`, `Tree` | The trained model; `predict` returns a fault probability or an RUL |
| `CommLog` | Counts how much is sent |

There are two ways to choose splits:

- `split_mode="hist"`: best split from full histograms. Exact without noise, but expensive under DP.
- `split_mode="random"`: splits drawn at random, so they cost no privacy. Only the leaf sums are released. Default for DP.

</details>

<details open>
<summary><b><code>dp.py</code></b>: privacy accounting</summary>

| Function | What it does |
|---|---|
| `rho_from_eps`, `eps_from_rho` | Convert between (ε, δ) and the zCDP cost ρ, which simply adds up over releases |
| `queries_per_model` | Counts the noisy releases that involve one record |
| `noise_multiplier` | Noise level κ that spends exactly the given budget |

</details>

<details open>
<summary><b><code>run_experiment.py</code></b>: the experiment</summary>

For every assignment of engines (`run_once`) and every year:

1. cut each participant's data at cycle 50 *T* (`cmapss.snapshot`);
2. train every regime (`train_pipeline`);
3. score the airline engines still in service (`evaluate`, `metrics`) and the official test set (`eval_test_set`);
4. write CSV tables and quick plots (`main`, `make_plots`).

| Regime | Meaning |
|---|---|
| `Local` | Each airline alone; it uses the OEM's model until its first failure |
| `OEM model` | Trained on the OEM's 15 engines, never replaced |
| `Centralized` | All raw data pooled (no privacy) |
| `Federated` | Exact federated protocol, no noise |
| `Fed-DP(eps=…)` | Federated with DP at that yearly budget |

</details>

### Checks

| Script | What it shows | Result |
|---|---|---|
| `sanity_check.py` | Federated = centralized on synthetic data | difference about 1e-15 |
| `test_dp_guarantee.py` | One record changes at most one row of each training set | true for all 20 479 records tried |
| `verify_section51.py` | Federated = centralized on FD001; comparison with scikit-learn | difference 5.7e-14; RMSE 19.37 and 19.66 |
| `xgb_reference.py` | Comparison with XGBoost (3.5.0) | RMSE 20.53 |

<p align="right">(<a href="#readme-top">back to top</a>)</p>


<!-- PRIVACY -->
## Privacy Guarantee

| Question | Answer |
|---|---|
| What is protected? | Each single record of the airlines: one cycle of one engine |
| How strongly? | (ε, δ) per year with δ = 1e-5. It adds up: ε = 10 per year is 30.0 after six years, ε = 5 is 13.8 |
| Against whom? | An honest-but-curious server or participant, including the OEM, which runs the server |
| What is assumed? | Secure aggregation, so the server sees only the sum of all uploads. It is simulated here, not implemented |
| What is not protected? | Whole engines (by default), engine lifetimes and failure status, colluding participants, and the OEM's published bin edges |

> [!IMPORTANT]
> One record must change at most one row of each training set. For this reason the regressor uses *all* cycles of failed
> engines, and not the cycles after the detected fault: there, one record could add up to 230 rows. If you change
> `clf_dataset` or `reg_dataset`, run `test_dp_guarantee.py` again.

> [!WARNING]
> This is research code. It uses fixed random seeds so that results can be repeated. A real deployment needs secret,
> cryptographically secure randomness and a real secure-aggregation protocol.

<p align="right">(<a href="#readme-top">back to top</a>)</p>


<!-- ROADMAP -->
## Roadmap

- [x] Exact federated GBDT, equal to centralized training
- [x] Differential privacy with yearly accounting
- [x] Automatic test of the privacy guarantee
- [ ] Subsets FD002 to FD004 (several operating conditions and fault modes) and field data
- [ ] Full evaluation of engine-level privacy
- [ ] Real secure aggregation and a network layer (all participants now run in one process)
- [ ] Choice of the labelling window from the OEM's own engines. It has a strong effect on the error: see Table 5 in [RESULTS.md](RESULTS.md)
- [ ] Defences against malicious participants

See the [open issues](https://github.com/git-suwalkaaditya/federated-gbdt-rul/issues) for proposed features and known issues.

<p align="right">(<a href="#readme-top">back to top</a>)</p>


<!-- CONTRIBUTING -->
## Contributing

Suggestions and corrections are welcome. Open an issue, or send a pull request:

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/YourFeature`)
3. Run the checks (`python sanity_check.py` and `python test_dp_guarantee.py --data CMAPSSData`)
4. Commit your Changes (`git commit -m 'Add YourFeature'`)
5. Push to the Branch (`git push origin feature/YourFeature`)
6. Open a Pull Request

<p align="right">(<a href="#readme-top">back to top</a>)</p>


<!-- LICENSE -->
## License

No license has been chosen yet, so all rights are reserved for now. Please contact the author before reusing the code.

<p align="right">(<a href="#readme-top">back to top</a>)</p>


<!-- CITATION -->
## Citation

The paper is in preparation. Until it is published, please cite this repository:

```bibtex
@software{suwalka_federated_gbdt_rul,
  author = {Suwalka, Aditya},
  title  = {Differentially Private Federated Gradient Boosting for Two-Stage Remaining Useful Life Prediction},
  year   = {2026},
  url    = {https://github.com/git-suwalkaaditya/federated-gbdt-rul}
}
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>


<!-- CONTACT -->
## Contact

Aditya Suwalka - [LinkedIn][linkedin-url] - [GitHub](https://github.com/git-suwalkaaditya)

Project Link: [https://github.com/git-suwalkaaditya/federated-gbdt-rul](https://github.com/git-suwalkaaditya/federated-gbdt-rul)

<p align="right">(<a href="#readme-top">back to top</a>)</p>


<!-- ACKNOWLEDGMENTS -->
## Acknowledgments

This project builds on:

- A. Saxena et al., *Damage propagation modeling for aircraft engine run-to-failure simulation*, PHM 2008. [doi](https://doi.org/10.1109/PHM.2008.4711414) (dataset and score)
- Z. Tian et al., *FederBoost*, IEEE TDSC 2024. [doi](https://doi.org/10.1109/TDSC.2023.3276365) (federated histogram protocol)
- S. Maddock et al., *Federated boosted decision trees with differential privacy*, ACM CCS 2022. [doi](https://doi.org/10.1145/3548606.3560687) (random-split private trees)
- M. Bun and T. Steinke, *Concentrated differential privacy*, TCC 2016. [doi](https://doi.org/10.1007/978-3-662-53641-4_24) (zCDP accounting)

README structure: [Best-README-Template](https://github.com/othneildrew/Best-README-Template).

<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- MARKDOWN LINKS & IMAGES -->
[contributors-shield]: https://img.shields.io/github/contributors/git-suwalkaaditya/federated-gbdt-rul.svg?style=for-the-badge
[contributors-url]: https://github.com/git-suwalkaaditya/federated-gbdt-rul/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/git-suwalkaaditya/federated-gbdt-rul.svg?style=for-the-badge
[forks-url]: https://github.com/git-suwalkaaditya/federated-gbdt-rul/network/members
[stars-shield]: https://img.shields.io/github/stars/git-suwalkaaditya/federated-gbdt-rul.svg?style=for-the-badge
[stars-url]: https://github.com/git-suwalkaaditya/federated-gbdt-rul/stargazers
[issues-shield]: https://img.shields.io/github/issues/git-suwalkaaditya/federated-gbdt-rul.svg?style=for-the-badge
[issues-url]: https://github.com/git-suwalkaaditya/federated-gbdt-rul/issues
[linkedin-shield]: https://img.shields.io/badge/-LinkedIn-black.svg?style=for-the-badge&logo=linkedin&colorB=555
[linkedin-url]: https://www.linkedin.com/in/aditya-suwalka/
[product-screenshot]: figures/fig02_workflow.png
[Python-shield]: https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white
[Python-url]: https://www.python.org/
[NumPy-shield]: https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white
[NumPy-url]: https://numpy.org/
[pandas-shield]: https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white
[pandas-url]: https://pandas.pydata.org/
[Matplotlib-shield]: https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge
[Matplotlib-url]: https://matplotlib.org/
[sklearn-shield]: https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white
[sklearn-url]: https://scikit-learn.org/
