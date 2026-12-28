# Reproducing the revision experiments

## Check the archived results

Start at the repository root. These checks use the Python standard library and the saved records. They need no datasets or model fitting. Keep assertions enabled.

```sh
python -I -B RP1_20261228/verify.py
python -I -B verify_revision.py
```

The first check covers 400 time-unit and payload runs and 24 contrasts. The second covers those same runs and all 500 follow-ups, checks the two original checksum lists and prints Tables 10(a), 10(b) and 11. The lists share 204 entries, stored once under `RP1_20261228/`. The 500 follow-up evaluations comprise 80 encoder controls, 200 MQTT stream and row evaluations, 80 timing ablations, 40 IDS tree evaluations and 100 IDS neural-study evaluations. Reused reference scores do not count toward the 500.

To recalculate the encoder, stream, timing and neural-study summaries without training, use the main environment below in a **disposable checkout**. These commands rewrite CSVs. The first command covers only the encoder and MQTT stream studies.

```sh
python -I -B RP1_followup/analyze.py all
python -I -B RP1_followup/ablation/summarize.py
python -I -B RP1_followup/ablation/summarize.py --out RP1_followup/ablation/grouped
python -I -B RP1_followup/ids2020/summarize.py
```

## Prepare the inputs for independent runs

Use two isolated environments. The commands below use a POSIX shell with the main environment active as `python` and the other interpreter named by `$AUDIT`.

| Environment | Recorded versions |
| --- | --- |
| Main | Python 3.13.18 with [requirements.txt](requirements.txt). Training checks NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, scikit-learn 1.9.1, LightGBM 4.7.0 and PyTorch 2.15.0. |
| IDS packet audit, time support and fixed-depth trees | Python 3.13.7, NumPy 2.5.0, pandas 3.0.3 and scikit-learn 1.9.0. |

Obtain the unmodified datasets from the [original sources](data/README.md). For the revision scripts use the following paths under a single parent directory. There must be exactly one match for `*IDS2020*/biflow`.

| Path under the parent | Contents |
| --- | --- |
| `mqtt-tte-ids/` | This checkout, including `src/`, `results/main/`, `supplementary_experiments/original_src/` and the supplementary manifest, teachers and students in `supplementary_experiments/results/`. |
| `MQTTset/Data/FINAL_CSV/` | `train70_reduced.csv` and `test30_reduced.csv`. |
| `MQTTset/Data/CSV/` | Six capture CSVs named `legitimate_1w`, `malaria`, `bruteforce`, `malformed`, `slowite` and `flood`, each with the extension `.csv`. |
| `MQTT-IoT-IDS2020/biflow/` | The five `biflow_*.csv` files listed in the data guide. |
| `MQTT-IoT-IDS2020/packet_features.zip` | Original packet archive for the timing audit. Keep it zipped. |

Keep the original file bytes and row order. The runners check hashes and skip completed records. To force fresh fits, start from the repository root and copy **only the scripts** into a new working directory. Keep the two study directories together. The checkout supplies the historical references, including the validation-selected teachers used by the original-payload branch.

```sh
set -eu
REPO=$PWD
export RP1_DATA_ROOT=$(dirname "$REPO")
MQ="$RP1_DATA_ROOT/MQTTset"
IDS="$RP1_DATA_ROOT/MQTT-IoT-IDS2020"
AUDIT=/absolute/path/to/ids-audit-environment/bin/python
WORK=$(mktemp -d)
python -I -B - "$WORK" <<'PY'
from pathlib import Path
from shutil import copyfile
import sys
for study in ("RP1_20261228", "RP1_followup"):
    for src in Path(study).rglob("*.py"):
        dst = Path(sys.argv[1]) / src
        dst.parent.mkdir(parents=True, exist_ok=True)
        copyfile(src, dst)
PY
cd "$WORK/RP1_20261228"
```

## Run the studies in order

The protocol and capture checks supply the stream partitions and payload scores used later. Keep the same shell throughout.

```sh
python -I -B protocol/protocol_audit.py --src "$REPO/src" --mqtt "$MQ" --ids "$IDS"
python -I -B protocol/tree_stages.py --src "$REPO/src" --mqtt "$MQ" --ids "$IDS" --main "$REPO/results/main"
python -I -B group/stream_and_payload.py --root "$MQ" --repo "$REPO"
python -I -B scaling/run_scale.py --root "$RP1_DATA_ROOT" --workers 4
python -I -B scaling/analyze.py --repo "$REPO"
python -I -B normalized/run_normalized.py --root "$RP1_DATA_ROOT" --workers 4
python -I -B normalized/analyze.py --repo "$REPO"
python -I -B verify.py
```

For the MQTT studies, pass the parent directory explicitly to `prepare.py`. The training scripts also read `RP1_DATA_ROOT`. The ablations use the archived source modules for byte-identical inputs.

```sh
cd "$WORK/RP1_followup"
python -I -B encoding/test_encoders.py
python -I -B prepare.py --root "$RP1_DATA_ROOT"
python -I -B stream.py --preflight
python -I -B stream.py --workers 4
python -I -B controls.py --workers 4
python -I -B analyze.py all
python -I -B audit_splits.py
for arm in ablation ablation/grouped
do
  python -I -B "$arm/run_ablation.py" --root "$RP1_DATA_ROOT" --src "$REPO/supplementary_experiments/original_src"
  python -I -B ablation/summarize.py --out "$arm"
done
```

For IDS2020, keep the temporary packet arrays until the time audit finishes. The neural study uses the tree study's holdouts. Its shared input guard also checks the MQTTset files and normalized manifest.

```sh
cd "$WORK/RP1_followup/ids2020"
"$AUDIT" -I -B packet_audit.py "$IDS"
"$AUDIT" -I -B time_support.py "$IDS"
"$AUDIT" -I -B pattern_study.py "$IDS"
mkdir -p neural
python -I -B neural_split.py
python -I -B audit_splits.py
python -I -B run_neural.py --workers 2
python -I -B summarize.py
```

Compare the split counts, per-seed scores and paired contrasts under `$WORK` with the corresponding paths in the checkout. Check array and split fingerprints when compressed cache hashes differ across systems. Keep generated packet arrays and `local_cache/` private.
