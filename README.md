# Dead Reckoning

Code for the experiments, tables, and figures of

> M. Lee, "Mapping Wildfires by Inferring Why IoT Sensors Fall Silent," and its supplementary material.

Dead Reckoning maps a wildfire that is known to burn from the times at which IoT sensors fall silent. It alternates between a sum over all causes of the silences (fire, loss of the gateway, device fault) on the gateway trees of the network and a map model that is trained on simulated incidents.

## Environment

- Linux with `gcc`. `core.c` is compiled at the first import.
- Python 3.13 and the packages in `requirements.txt` (versions of the reported runs):

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

All computations run on CPUs. The networks use bfloat16 arithmetic, which is much faster on CPUs with AVX-512 or AMX instructions.

| Variable | Meaning | Default |
|---|---|---|
| `DR_CACHE` | folder for input data, test cases, and checkpoints | `./cache` |
| `DR_JOBS` | parallel processes during training and evaluation | 1 |
| `OMP_NUM_THREADS` | threads per process | 1 |

## Input data

The data are not part of this repository. The following command downloads them (1.5 GB) into `$DR_CACHE/raw` and compares the checksums:

```
DR_CACHE=$PWD/cache python download_data.py
```

The files can also be placed there by hand under their original names.

| File | Source | Licence | Use |
|---|---|---|---|
| `GOFER.zip` | GOFER v0.2, doi:10.5281/zenodo.14642378 | CC BY 4.0 | development fires, Glass fire |
| `ZENODO_PT-FireSprd_v2.0.zip` | PT-FireSprd v2, doi:10.5281/zenodo.16279793 | CC BY 4.0 | test fires, Portugal |
| `feds_western_us_<year>_af_postprocessed.parquet`, 2014 to 2018 | FEDS western US archive v1.0.0, doi:10.5281/zenodo.15261836 | CC BY-NC 4.0 | test fires, western US |
| `FireSpread_MedEU.zip` | FireSpread_MedEU v2, doi:10.5281/zenodo.18200075 | CC BY 4.0 | test fires, Mediterranean and Europe |
| `404_buchholz.zip` | PurpleAir record of Sonoma and Napa counties, doi:10.5065/xq6t-v944 | CC BY 4.0 | measured outages, Glass fire |

## Data split and aggregation

The split is fixed in the scripts and needs no manual step.

| Set in the code | Fires | Role |
|---|---|---|
| simulated fires (`synthetic.npz`) | 24,000 and 1,500 | training and validation |
| `gofer` | 28 fires of GOFER | development, that is, choice of the settings; without the Glass fire for the settings with measured outages |
| `pt`, `feds`, `medeu` | 70 fires of PT-FireSprd, 187 of FEDS (2016 to 2018), 22 of FireSpread_MedEU | test |
| `feds_new` | 93 fires of FEDS (2014 and 2015) | test, held out until all methods and settings were fixed |

`prepare_fires.py` applies the rules for the selection of the fires, and `repeats.py` lists the five repeated records that are left out of all results. The cases are built with fixed seeds:

| Test cases | Script | Conditions |
|---|---|---|
| `main`, `new` | `make_tests.py` | simulated outages; 60, 120, and 240 sensors; maps after 30, 60, and 100 % of the fire duration; two placements per fire for `pt`, four for `medeu`, one for `feds` and `feds_new` |
| `background` | `real_background.py` | measured outages (main test); one window of 48 h with ordinary operation and one with a power shutoff per fire; maps after 29 and 48 h |
| `natural`, `link` | `natural.py` | measured outages; fires at true size and duration, silences timed as in the Glass fire |
| `stress` | `make_tests.py` | simulated outages, one property changed at a time, for the comparison of estimated and true failure rates |
| `dev`, `background_dev`, `natural_dev` | `make_tests.py`, `real_background.py`, `natural.py` | development fires, choice of settings |
| built by the scripts | `conditions.py`, `assoc_eval.py` | simulated outages under other conditions and with unknown gateways; 120 sensors in the tables; maps after 60 and 100 %; 136 test fires drawn with a fixed seed |

Every metric is averaged first over the cases and trained models within each fire and then over the fires. Paired comparisons use the Wilcoxon signed-rank test with one value per fire, and the 95 % intervals come from a bootstrap over the fires. The average precision ranks the silent sensors of all cases together. `collect5.py` to `collect8.py` implement these rules.

All models are trained from scratch, and no external weights are needed. Training uses 1500 steps with 24 incidents each, except in the folders for which the table of checkpoints states another number. `proposed`, `convcnp`, `anp`, and `gridtnp` have three random initializations (seeds 0 to 2), `gnn`, `no_tree`, `one_pass`, `no_calibration`, `convcnp_cause`, and `convcnp_states` have two, and `no_gateway` and `no_supervision` have one.

## Running the experiments

Run all commands in the root folder of the repository.

```
export DR_CACHE=$PWD/cache
python run_all_deadreckoning_experiments.py          # all steps
python run_all_deadreckoning_experiments.py 4        # from step 4 on
python run_all_deadreckoning_experiments.py --dry    # print the commands only
```

| Step | Content | Output |
|---|---|---|
| 1 | arrival times of the observed fires, simulated fires, test cases | `$DR_CACHE` |
| 2 | training of all models | `$DR_CACHE/nets*` |
| 3 | evaluation, attribution of the silences, further tests | `results/*/` (one table per test and model) |
| 4 | summaries, tests, tables | `results/summary5.json`, `results/tables/` |
| 5 | figures | `figs/out/` |

A step skips the outputs that exist already, so that an interrupted run can be started again. Training takes about 16 hours in total on one CPU core. The input data and the intermediate files need about 3 GB of disk space. The simulated fires, the test cases, and the training batches have fixed seeds. Small numerical differences between machines remain, because `core.c` is compiled for the local processor and floating-point results depend on the version of PyTorch.

To run a single script, load the environment first, for example

```
. ./env.sh
python evaluate.py main nets3/proposed_s0.pt
```

`DR_SHARE=0.6`, which `env.sh` and the runner set for the evaluation, fixes the constants that the training scales to the elapsed share of the fire, because the final duration of a fire is unknown while it burns. Unset it before running `train.py`.

`python test_tree.py results/exactness.json` compares the gateway trees with full enumeration. It needs neither data nor trained models and shows whether the installation works.

### Checkpoints

| Folder below `$DR_CACHE` | Models |
|---|---|
| `nets3` | all methods and changes to the method, 1500 steps |
| `nets3_long`, `nets3_6k` | Dead Reckoning and ConvCNP, 3000 and 6000 steps |
| `nets3c` | ConvCNP with cause output, 3000 steps |
| `nets3d` | ConvCNP without packet times |
| `nets3e` | training without early and joint cuts, 1000 steps, one initialization for Dead Reckoning and two for ConvCNP |
| `nets3f` | map model that receives the causes as an input |

`proposed` is Dead Reckoning, `no_tree` learned causes, `no_gateway` no gateway groups, `no_calibration` fixed failure rates, `one_pass` one iteration, and `no_supervision` training without cause labels.

## Files

| File | Content |
|---|---|
| `sim.py`, `core.c`, `make_synthetic.py` | simulated fires and outages |
| `tree.py`, `test_tree.py` | sum over the causes on the gateway trees, updates of the failure rates, comparison with enumeration |
| `nets.py`, `train.py` | Dead Reckoning, learned baselines, training |
| `prepare_fires.py`, `repeats.py` | arrival times of the observed fires, repeated records |
| `make_tests.py` | test cases with simulated outages |
| `real_silence.py`, `real_background.py` | record of the real network, main test with measured outages |
| `natural.py`, `zoom.py`, `no_outages.py`, `glass_arrivals.py` | fires at true size and duration, timing of the Glass fire, network without outages |
| `evaluate.py`, `attribution.py`, `assoc_eval.py`, `regroup.py` | metrics, attribution of the silences, unknown gateways |
| `classical.py`, `tree_smoothing.py`, `floor_map.py` | methods without training |
| `conditions.py`, `field_conditions.py`, `map_check.py` | conditions of deployment, comparison of the gateway list with the silences |
| `corrupted2.py`, `perimeter.py`, `perimeter_growth.py` | maps from given causes, older perimeters |
| `delay_check.py`, `norm_check.py`, `share_dev.py` | recent hours without a report, normalized loss density, constants relative to the elapsed time |
| `glass5.py`, `glass_extra.py`, `windows.py` | Glass fire, mean of the simulated fires, days and shutoffs of the record |
| `collect5.py` to `collect8.py`, `tables.py` | summaries and tables |
| `figs/`, `prep_maps.py` | figures of the article |

| Result | Script | Output |
|---|---|---|
| Fig. 1 to Fig. 6 | `figs/fig1_method.py` to `figs/fig6_conditions.py` | `figs/out/` |
| Tables I and S5 | `prepare_fires.py`, `tables.py` | `results/tables/I_S5_fires.tex` |
| Table II | `tables.py` | `results/tables/II_accuracy.tex` |
| Table S1 | `tree.py` (`PRIOR`, `recalibrate`) | |
| Tables S3 and S4 | `sim.py` (`fire`, `NOMINAL`, `rates`) | |
| Tables S2 and S6 to S20 | `tables.py` | `results/tables/S*.tex` |
| Further values in the text | `tables.py`, `norm_check.py` | `results/tables/text_values.json`, `results/extra/normalization.csv` |

Three choices that were made with development fires or simulated fires are printed by `python zoom.py dev nets3/proposed_s0.pt nets3/convcnp_s0.pt` (size of the second window), `python share_dev.py nets3/proposed_s0.pt` (constants relative to the elapsed time), and `python map_check.py` (share of wrong gateway entries that the comparison corrects).

## Third-party material

The figures use the font Inter Tight (Copyright 2022 The Inter Project Authors), which is distributed in `figs/fonts` under the SIL Open Font License 1.1 (`figs/fonts/OFL.txt`). The input data remain under the licences of their providers listed above. The SVM and the outage clusters in `classical.py` follow the methods of Farguell et al. (2021) and of U.S. Patent 10 345 484, as cited in the article.
