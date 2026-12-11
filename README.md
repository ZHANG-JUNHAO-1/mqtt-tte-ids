# Lightweight MQTT Intrusion Detection: Logit Distillation vs. Teacher-Threshold Encoding

Code and result files for the paper
*"Does knowledge distillation help edge MQTT intrusion detection? A rigorous re-evaluation of lightweight models and teacher-threshold encoding"* (under review).

The repository contains:

- a leakage-aware evaluation protocol for **MQTTset** and **MQTT-IoT-IDS2020** (de-duplication and removal of label-conflicting feature vectors; encoders fitted on training data only);
- LightGBM / random-forest teachers, shallow edge trees, and MLP / 1D-CNN students;
- standard logit knowledge distillation (Hinton et al., 2015) with out-of-fold teacher probabilities;
- **teacher-threshold encoding (TTE)**: the split thresholds of the LightGBM teacher are given to the student as a binary thermometer encoding;
- end-to-end ONNX Runtime cost measurement (preprocessing and TTE inside the graph) plus device-independent cost (memory, MACs, comparisons);
- all raw per-seed results used in the paper (`results/main/*.jsonl`).

## Repository layout

```
src/
  data.py            MQTTset loading, encoding and protocols (official / dedup)
  data_ids2020.py    MQTT-IoT-IDS2020 bidirectional-flow loading and protocols (naive / dedup)
  models.py          MLP and 1D-CNN students, FT-Transformer (not used in the paper)
  train.py           tree teachers with out-of-fold soft labels, NN training (CE / KD)
  tte.py             teacher-threshold encoder
  run_main.py        main experiment (10 seeds, all models)
  deploy_cost2.py    end-to-end deployment cost
  summarize.py       mean +- std, per-class F1, paired tests
  make_figures.py    paper figures
  run_kd_sweep.py    distillation sensitivity to alpha and T (Appendix B)
  summarize_kd_sweep.py  summary table for the sweep (Table B1)
results/
  main/              per-seed results (JSON lines), summaries, deployment cost
  figures/           paper figures (PDF + PNG)
  kd_sweep/          per-seed results and summary of the alpha x T sweep
data/                put the datasets here (not redistributed, see data/README.md)
```

## Setup

Tested with Python 3.13.

```
pip install -r requirements.txt
```

## Data

The datasets are **not** included. Download them from the original sources and place them as described in [`data/README.md`](data/README.md).

## Reproducing the paper

Run from the `src` folder. `--n_jobs` sets the number of CPU threads (the paper results were produced with 1).

```
# Main experiment: 10 seeds, both protocols (Tables 4-6, Fig. 1)
python run_main.py mqttset ../data/MQTTset ../results/main/mqttset.jsonl --seeds 0-9
python run_main.py ids2020 ../data/MQTT-IoT-IDS2020 ../results/main/ids2020.jsonl --seeds 0-9

# tcp.time_delta ablation (Table 8, Fig. 3)
python run_main.py mqttset ../data/MQTTset ../results/main/mqttset_no_timedelta.jsonl --seeds 0-4 \
    --drop tcp.time_delta --models edge_dt_depth10,mlp_ce,mlp_tte32_ce

# Deployment cost (Table 7)
python deploy_cost2.py ../data/MQTTset ../results/main/deploy_cost_e2e.json

# Summaries and figures
python summarize.py ../results/main/summary_mqttset.md ../results/main/mqttset.jsonl
python summarize.py ../results/main/summary_ids2020.md ../results/main/ids2020.jsonl
python make_figures.py ../results/main ../results/figures
```

`run_main.py` appends to the output file, so delete an existing `.jsonl` before re-running.
Latency values depend on the machine; the device-independent columns of `deploy_cost_e2e.json` do not.

The paper results were produced with single-threaded LightGBM (`--n_jobs 1`). With more threads, the order of floating-point
summation changes, which can make the validation-based LightGBM configuration selection pick a different configuration for
an occasional seed. In a full re-run with `--n_jobs 8` on a second machine, all model means stayed within 0.003 Macro-F1 of the
reported values except the LightGBM teacher on the MQTT-IoT-IDS2020 de-duplicated protocol (0.0033, caused by one seed);
all conclusions were unchanged. The latency values in `results/main/deploy_cost_e2e.json` were measured on an
AMD Ryzen 7 7800X3D (ONNX Runtime, 1 thread, batch 1).

### Distillation hyperparameter sweep (Appendix B, Table B1)

For each setting, the teacher and the non-distilled MLP are trained once per seed, followed by the distilled MLP
for every alpha in {0.1, 0.3, 0.5, 0.7} and T in {1, 2, 4, 8} (alpha is the weight of the cross-entropy term).
Each command is single-threaded by default; the four commands can run in parallel (each took under 1.5 hours on
the machine above).

```
python run_kd_sweep.py mqttset ../data/MQTTset ../results/kd_sweep/sweep_mqttset_dedup.jsonl --protocols dedup
python run_kd_sweep.py mqttset ../data/MQTTset ../results/kd_sweep/sweep_mqttset_official.jsonl --protocols official
python run_kd_sweep.py ids2020 ../data/MQTT-IoT-IDS2020 ../results/kd_sweep/sweep_ids2020_dedup.jsonl --protocols dedup
python run_kd_sweep.py ids2020 ../data/MQTT-IoT-IDS2020 ../results/kd_sweep/sweep_ids2020_naive.jsonl --protocols naive

python summarize_kd_sweep.py ../results/kd_sweep/summary_kd_sweep.md ../results/kd_sweep/sweep_mqttset_dedup.jsonl \
    ../results/kd_sweep/sweep_mqttset_official.jsonl ../results/kd_sweep/sweep_ids2020_dedup.jsonl \
    ../results/kd_sweep/sweep_ids2020_naive.jsonl
```

## Note on the MQTTset example script

The example script shipped with MQTTset (`processingdata_ml.py`) category-encodes the training and test
files separately, so the same raw value can receive different integer codes in the two files.
All encoders in this repository are fitted on the training partition only and then applied unchanged
to validation and test data.

## Citation

If you use this code, please cite the paper (citation will be added after publication).

## License

Code: MIT (see `LICENSE`). The datasets keep their original licenses and terms of use.
