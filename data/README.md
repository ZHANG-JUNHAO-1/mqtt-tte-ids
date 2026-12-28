# Datasets

The datasets are not redistributed in this repository. Download them from the original sources.

The paths below apply to the main experiments. For the additional capture CSVs, packet archive and parent-directory layout used by the revision studies, see the [reproduction guide](../REPRODUCTION.md).

## MQTTset

- Paper: I. Vaccari et al., MQTTset, a new dataset for machine learning techniques on MQTT, *Sensors* 20(22):6578, 2020. https://doi.org/10.3390/s20226578
- Download: Kaggle, dataset "MQTTset" uploaded by the authors' group (CNR-IEIIT).

Unzip so that the reduced split files are at:

```
data/MQTTset/Data/FINAL_CSV/train70_reduced.csv
data/MQTTset/Data/FINAL_CSV/test30_reduced.csv
```

## MQTT-IoT-IDS2020

- Dataset: H. Hindy et al., MQTT-IoT-IDS2020, IEEE Dataport, 2020. https://doi.org/10.21227/bhxy-ep04 (open access; free IEEE account required)

Download `biflow_features.zip` and unzip it so that the files are at:

```
data/MQTT-IoT-IDS2020/biflow/biflow_normal.csv
data/MQTT-IoT-IDS2020/biflow/biflow_mqtt_bruteforce.csv
data/MQTT-IoT-IDS2020/biflow/biflow_sparta.csv
data/MQTT-IoT-IDS2020/biflow/biflow_scan_A.csv
data/MQTT-IoT-IDS2020/biflow/biflow_scan_sU.csv
```
