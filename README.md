# SynStream: Synthetic Time-Series Analytics and Real-Time Monitoring

**Repository:** https://github.com/suu00k1459/OST-SynStream

**Report (Overleaf, LNCS):** https://www.overleaf.com/project/6b141d17138a1e6f4c6f7e4c/share#47e73cdf0c18306d2048c95d82092ba8718dc9822e2c7f18

Team EastWest · OST + SM joint project (topic T3) · Supervisor: Ahmed Fouad Lagha

SynStream is an open-source, containerised platform that replays real sensor data as a live
stream, cuts it into sliding windows, generates a synthetic twin of every window with TimeVAE,
and checks continuously whether the synthetic data keep the temporal patterns of the real data
and stay useful for forecasting and anomaly detection. Drift detected on the stream triggers
retraining of the generator.

## Contents

- [Team and duties](#team-and-duties)
- [Requirements coverage](#requirements-coverage)
- [Datasets](#datasets)
- [Architecture](#architecture)
- [Stream pipelines](#stream-pipelines)
- [Batch processing](#batch-processing)
- [Dashboards](#dashboards)
- [Results](#results)
- [How to run](#how-to-run)
- [Repository structure](#repository-structure)
- [Limitations](#limitations)
- [References](#references)

---

## Team and duties

| Member | Neptun | Stream stages | Batch / other | Dashboard |
|---|---|---|---|---|
| Inayat Muhammad Faisal | EJLU11 | **P1** replay producer; **P2** PyFlink imputation, Welford normalisation, windowing and features | Batch data splits, EDA | Ingestion & Windowing Health |
| Suyoung Kim | W3K59J | Online TimeVAE generator with drift-triggered retraining | **Batch 1** generator training (TimeVAE, TimeGAN, diffusion), **Batch 2** offline similarity | Time VAE with UCI |
| Hazem Hashlamoun (Hashlamon Hazem Wael Abdalmohsen) | RFTP59 | **P3** anomaly detection; **P4** drift detection; **P5** real vs synthetic comparison | **Batch 3** train-on-synthetic benchmark (reads from InfluxDB), retraining study | Detection and synthetic quality (P3–P5) |
| Sebastian Florez Rojas | G9X2XY | Kafka-to-InfluxDB sink with stream-health monitor; LTTB and min/max/mean downsampling | Docker Compose deployment | HAI reduction with LTTB; min/max/mean of CO |
| Attafi Hadil | CB1RLC | Online alert evaluation on HAI; t-digest feature bands | InfluxDB schema and write handlers, Streamlit results app | Live monitoring (v1, v2), HAI attack detection, Feature bands |

---

## Requirements coverage

| Requirement | Where it is met |
|---|---|
| 2 input datasets | UCI Air Quality and HAI 22.04, both public ([Datasets](#datasets)) |
| Streaming system | Apache Kafka 3.8 (7 topics) |
| Stream processing (2 stages per member) | See [Team and duties](#team-and-duties) and [Stream pipelines](#stream-pipelines) |
| Algorithms from research papers | Welford/online statistics, TimeVAE, TimeGAN, DDPM, Half-Space Trees, ADWIN, KSWIN, TSTR, t-digest, LTTB ([References](#references)) |
| Data storage | InfluxDB 2.7, one bucket, schema in [docs/influx_schema.md](docs/influx_schema.md) |
| Batch stage on stored data | Batch 3 reads the persisted stream back from InfluxDB (`--uci-from-influx`) |
| Visualisation, one dashboard per member | Grafana dashboards provisioned automatically, plus a Streamlit app ([Dashboards](#dashboards)) |
| Deployment on containers | `docker-compose.yaml`: 13 containers |
| T3 Pipelines 1–5 | All implemented, see [Stream pipelines](#stream-pipelines) |
| T3 Batch 1–3 | All implemented, see [Batch processing](#batch-processing) |
| Higher-grade ideas | Several generators compared, privacy (DCR) check, generator retrained after drift |
| Report | [Overleaf project](https://www.overleaf.com/project/6b141d17138a1e6f4c6f7e4c/share#47e73cdf0c18306d2048c95d82092ba8718dc9822e2c7f18) (LNCS template); LaTeX source also in [docs/report/](docs/report/) |
| Presentation | [presentation/SynStream Project Presentation.pptx](presentation/SynStream%20Project%20Presentation.pptx) |

---

## Datasets

| | UCI Air Quality | HAI 22.04 (`test1.csv`) |
|---|---|---|
| Source | De Vito et al. (2008), UCI repository | Shin et al. (2020), ICS security testbed |
| Records | 9,357 hourly records, Italy, March 2004 – April 2005 | 86,400 records at 1 s |
| Sensors used | 12 (CO, NOx, NO2, C6H6, temperature, humidity, …) | 15 from boiler, turbine and water treatment (P1–P3) |
| Labels | None; missing values coded as −200 | `Attack` label, 7 attack events |
| Window | 24 × 12, slide 4 | 24 × 15, slide 4 |
| Used for | Forecasting, drift, generator retraining | Anomaly detection, throughput |

Data sources: UCI Air Quality from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/360/air+quality);
HAI 22.04 from the public [HAI dataset repository](https://github.com/icsdataset/hai) (folder `hai-22.04`).

UCI is downloaded automatically by `common/datasets.py`. HAI is too large for this repository: download
`test1.csv` from [icsdataset/hai](https://github.com/icsdataset/hai) and place it in `data/hai-22.04/` locally. The HAI sensor list is fixed in
[stream_analytics/results/hai_sensors.json](stream_analytics/results/hai_sensors.json).

---

## Architecture

<img src="images/synstream-architecture.jpg" alt="SynStream architecture: replay producer, Flink processor and TimeVAE generator publish to Apache Kafka; the Influx sink, stream stages, comparator and River detectors consume from it; InfluxDB feeds Grafana; drift alerts send a retrain signal back to the generator" width="900">

Every hand-off between services is a Kafka topic, so each service can be restarted or replaced
on its own. Hadil's two stages write their results to InfluxDB directly; all other results reach
InfluxDB through the sink. On UCI, a drift alert carries `trigger_retrain = true` and the
generator retrains (dashed arrow). On HAI it does not, because there a sudden change may be the
attack itself.

### Kafka topics

| Topic | Producer | Consumers |
|---|---|---|
| `sensors.raw` | replay-producer | flink-processor, river-uci / river-hai, alert-eval, influx-sink |
| `sensors.windowed.real` | flink-processor | synthetic-generator, pipeline5, influx-sink |
| `sensors.features.real` | flink-processor | feature-summaries, influx-sink |
| `sensors.windowed.synthetic` | synthetic-generator | pipeline5, influx-sink |
| `analytics.scores` | river-uci / river-hai | influx-sink |
| `analytics.alerts` | river-uci / river-hai | synthetic-generator (retrain), alert-eval, influx-sink |
| `analytics.metrics` | pipeline5 | influx-sink |

Message fields are documented in [docs/influx_schema.md](docs/influx_schema.md).

### Containers (`docker-compose.yaml`)

| Container | Role | Port |
|---|---|---|
| `kafka`, `kafka-ui` | Broker (KRaft) and web UI | 9092, 8080 |
| `replay-producer` | Pipeline 1 | – |
| `flink-processor` | Pipeline 2 (PyFlink) | – |
| `synthetic-generator` | Online TimeVAE generator | – |
| `river-uci`, `river-hai` | Pipelines 3 and 4 | – |
| `pipeline5` | Pipeline 5 window comparator | – |
| `feature-summaries` | t-digest feature bands | – |
| `alert-eval` | Online HAI alert evaluation | – |
| `influx-sink` | Kafka → InfluxDB, stream health | – |
| `influxdb` | InfluxDB 2.7 | 8086 |
| `grafana` | Dashboards | 3000 |

The Streamlit app runs from its own compose file (see [How to run](#how-to-run)).

---

## Stream pipelines

| Stage | What it does | Method (paper) | Code |
|---|---|---|---|
| **P1** Replay | Publishes one observation at a time to `sensors.raw` (UCI 5 Hz, HAI 100 Hz), keeping source time and the HAI attack label | – | [ingestion_flink/replay_producer.py](ingestion_flink/replay_producer.py) |
| **P2** Preparation | Causal forward-fill imputation; running z-score per sensor with Welford's update, clipped to ±4; 24-step windows sliding by 4; per-sensor features (mean, std, min, max, slope, mean absolute change, FFT energy, lag-1 ACF) | Welford's online variance (Wang et al., 2024) | [ingestion_flink/flink_window_processor.py](ingestion_flink/flink_window_processor.py) |
| Generator | TimeVAE twin for every real window; retrains on recent real windows after a UCI drift alert | TimeVAE (Desai et al., 2021) | [synthetic_gen/online_generator_service.py](synthetic_gen/online_generator_service.py) (v2: `online_generator_service_V2.py`) |
| **P3** Anomalies | Adaptive per-sensor z-score plus Half-Space Trees with a running-quantile threshold; each record is scored before learning | Half-Space Trees (Tan et al., 2011), River (Montiel et al., 2021) | [stream_analytics/river_anomaly_drift.py](stream_analytics/river_anomaly_drift.py) |
| **P4** Drift | ADWIN (or KSWIN) on daily (UCI) / 10-minute (HAI) block means of each sensor and of an online forecaster's error; cooldown; emits retrain requests | ADWIN (Bifet & Gavaldà, 2007), KSWIN (Raab et al., 2020) | same file |
| **P5** Real vs synthetic | Pairs windows by ID; MMD, Wasserstein, ACF and cross-correlation difference over the last 10 pairs; online train-on-synthetic / test-on-real forecasting; DCR privacy ratio | TSTR (Esteban et al., 2017) | [stream_analytics/window_comparator.py](stream_analytics/window_comparator.py), [metrics.py](stream_analytics/metrics.py) |
| Alert evaluation | Joins HAI labels with alerts; event recall, detection delay, point precision | – | [alert_evaluation/online_alert_eval.py](alert_evaluation/online_alert_eval.py) |
| Feature bands | Merging t-digest per sensor and feature; flags values outside the running 5th–95th percentile band | t-digest (Dunning & Ertl, 2019) | [stream_summaries/feature_summaries.py](stream_summaries/feature_summaries.py) |
| Sink and health | Writes every topic to InfluxDB; tracks throughput, consumer lag, missing values and late timestamps; retries Kafka at start-up | – | [storage_influx/kafka_to_influx.py](storage_influx/kafka_to_influx.py), [health_monitor.py](storage_influx/health_monitor.py) |
| Reduction | LTTB downsampling for plotting; per-minute min/max/mean | LTTB (Steinarsson, 2013) | [storage_influx/downsampler.py](storage_influx/downsampler.py), [load_hai_lttb.py](storage_influx/load_hai_lttb.py) |

---

## Batch processing

| Batch | Task | Code | Output |
|---|---|---|---|
| **Batch 1** | Train TimeVAE, TimeGAN and a diffusion model (DDPM) on UCI windows; TimeVAE also on HAI | `synthetic_gen/train_timevae.py`, `train_timegan.py`, `train_timediffusion.py`, `train_HAI_timeVAE.py` | `synthetic_gen/models/*.pt` |
| **Batch 2** | Statistical and temporal similarity: MMD, discriminative score, predictive score, PCA / t-SNE | `synthetic_gen/evaluate_batch.py` | `synthetic_gen/outputs/evaluation_results.csv`, plots |
| **Batch 3** | Train forecasting (Ridge, gradient boosting) and anomaly (Isolation Forest) models on real vs synthetic data, test on real; UCI read back from InfluxDB | `stream_analytics/batch_tstr_benchmark.py` | `stream_analytics/results/batch3_*.csv` |
| Live-run analysis | Summaries of a live run; effect of retraining vs a no-retrain control | `stream_analytics/evaluate_live_run.py`, `retrain_effect.py` | `stream_analytics/results/live_*`, `retrain_effect*` |

---

## Dashboards

Grafana at http://localhost:3000 (user `admin`, password `synstream_password`, development
values only). Dashboards and the InfluxDB data source are provisioned automatically, in the
`SynStream` folder.

| Dashboard | Owner | Shows |
|---|---|---|
| Time VAE with UCI | Suyoung | Real vs synthetic density of CO(GT); per-minute mean and standard deviation of CO(GT), real vs synthetic; synthetic CO(GT), NOx(GT) and T series |
| Faisal: Ingestion & Windowing Health | Faisal | Raw vs imputed readings, running z-score and clipping, missing-value share, window and sequence IDs, sink throughput and lag per topic |
| Hazem: Detection and synthetic quality (Pipelines 3–5) | Hazem | Anomaly score and alerts, drift alerts, similarity and TSTR metrics over time |
| HAI Reduction with LTTB; LTTB – MAX/MIN/MEAN CO | Sebastian | Raw vs LTTB-reduced HAI series; per-minute min/max/mean |
| Live monitoring (v1, v2) | Hadil | Real vs synthetic series, alerts, metrics; v2 adds a generator selector and drift markers |
| HAI attack detection (online evaluation) | Hadil | Event recall, point precision, detection delay per attack |
| Feature bands (t-digest) | Hadil | Window features against their running p05–p95 band |

The LTTB dashboards stay empty until `storage_influx/load_hai_lttb.py` has been run (needs
`HAI_CSV_PATH`). Time VAE with UCI needs the UCI run (`run_uci.sh`) and a time range of the last
5 minutes or more. The Streamlit app shows the Batch 2 and Batch 3 results and PCA / t-SNE plots.
More detail: [visualization/README.md](visualization/README.md).

---

## Results

**Batch 2, UCI** (lower is better, except discriminator accuracy, where 0.5 is ideal):

| Generator | MMD | Discriminative score | Discriminator accuracy | Predictive MAE |
|---|---|---|---|---|
| TimeVAE | 0.011 | 0.375 | 0.875 | 0.362 |
| TimeGAN | 0.022 | 0.495 | 0.995 | 0.507 |
| Diffusion | 0.012 | 0.255 | 0.755 | 0.336 |

TimeVAE runs live: it has the lowest MMD and the best train-on-synthetic forecasting error.
TimeGAN did not converge.

**Live runs and Batch 3**

| Result | Value |
|---|---|
| HAI attacks detected live (P3) | 3 of 7; median delay 65 records; point precision 0.12 |
| UCI drift alerts (P4, ADWIN) | 12, of which 9 retrain requests; 2 drift alerts on HAI |
| Effect of retraining | MMD fell after 12 of 22 retrains; not significant against a no-retrain control (Mann–Whitney) |
| Window pairs compared live (P5) | 21,522 HAI and 2,296 UCI, all paired |
| Live UCI forecast MAE (median) | 0.335 trained on synthetic vs 0.343 on real |
| Batch 3 UCI, gradient boosting MAE (from InfluxDB) | TimeVAE 0.432, real 0.440, naive 0.496 |
| Batch 3 HAI, Isolation Forest | F1 0.053 synthetic vs 0.144 real; AUROC 0.700 vs 0.696 |
| DCR ratio (privacy) | 0.65 UCI, 0.88 HAI (means): no synthetic window copies a training window |

Synthetic data can replace real data for forecasting, but not yet for anomaly detection.
Result files are in [stream_analytics/results/](stream_analytics/results/) and
[synthetic_gen/outputs/](synthetic_gen/outputs/).

---

## How to run

**Prerequisites:** Docker with Docker Compose, Git Bash (on Windows) for the launchers, and
Python 3.11+ for the tests and batch scripts.

```bash
git clone https://github.com/suu00k1459/OST-SynStream.git
cd OST-SynStream
```

### Run the whole stack, one dataset at a time

```bash
bash run_uci.sh start --build   # UCI: replay 5 Hz, TimeVAE (UCI), river-uci, analytics, storage
bash run_hai.sh start --build   # HAI: replay 100 Hz, TimeVAE (HAI), river-hai, alert evaluation
```

After the first build, use `start` without `--build`. Both launchers support `build`, `start`,
`test`, `logs`, `status` and `stop`, and share `run_pipeline.sh`. Replay runs once
(`REPLAY_LOOP=false`). Change the rate with, for example, `REPLAY_HZ=200 bash run_hai.sh start`.

Starting one dataset stops the other dataset's River service; they do not run at the same time.
HAI needs `data/hai-22.04/test1.csv` and `synthetic_gen/models/timevae_hai.pt`. The launchers
wait for Kafka, give consumers 30 seconds to start, and then start replay. `stop` keeps Kafka
history and InfluxDB data.

| Service | URL |
|---|---|
| Grafana | http://localhost:3000 |
| Kafka UI | http://localhost:8080 |
| InfluxDB | http://localhost:8086 |
| Streamlit | http://localhost:8501 |

### Streamlit results app

```bash
docker compose -f visualization/streamlit_app/docker-compose.yml up --build -d
```

### Tests

```bash
python -m unittest discover -s tests -v
```

27 tests: replay modes and labels, HAI loading, Flink window shape and stride, Welford
normalisation against NumPy, launchers, sink start-up and t-digest accuracy.

### Batch scripts

```bash
python synthetic_gen/train_timevae.py          # Batch 1 (also train_timegan.py, train_timediffusion.py)
python synthetic_gen/evaluate_batch.py         # Batch 2
cd stream_analytics
python batch_tstr_benchmark.py --uci data/AirQualityUCI.csv     # Batch 3 from CSV
python batch_tstr_benchmark.py --uci-from-influx                 # Batch 3 from InfluxDB
python retrain_effect.py --alerts alerts.jsonl --metrics metrics.jsonl
```

### Operational notes

- The Flink job reads Kafka from the latest offset, so start consumers before replay (the
  launchers do this). Existing Kafka history and consumer offsets are kept between runs.
- The sink retries every five seconds if Kafka is not ready and resumes its consumer-group
  offsets, so a backlog may take time to drain. It does not give exactly-once delivery.
- One HAI pass of 86,400 rows takes at least 14.4 minutes at 100 Hz.
- In Grafana, the `Sensor` dropdown does not follow the `Dataset` dropdown: pick a sensor of
  the chosen dataset.

---

## Repository structure

```
common/              shared config, dataset loading, Kafka and InfluxDB helpers
ingestion_flink/     P1 replay producer, P2 PyFlink operator, batch splits, EDA
synthetic_gen/       Batch 1 training, Batch 2 evaluation, online generator, models/, outputs/
stream_analytics/    P3–P5 (River, comparator, metrics), Batch 3, live-run analysis, results/
alert_evaluation/    online HAI alert evaluation
stream_summaries/    t-digest feature bands
storage_influx/      Kafka-to-InfluxDB sink, handlers, health monitor, LTTB
visualization/       Grafana provisioning and dashboards, Streamlit app
tests/               unit tests
docs/                InfluxDB schema, figures, report (docs/report/)
images/              architecture diagram
presentation/        project presentation (.pptx)
run_uci.sh, run_hai.sh, run_pipeline.sh, docker-compose.yaml
```

---

## Limitations

- HAI alert precision is low, and the HAI thresholds were tuned on the same test file.
- TimeGAN did not converge; generators were compared on UCI only.
- Retraining after drift did not significantly improve similarity.
- At 100 Hz on HAI the shared sink falls behind (consumer lag grows); throughput, latency and
  checkpoint recovery were not benchmarked.
- Forward-fill flattens long gaps, and a Flink restart resets window IDs.

---

## References

- Bifet, A., & Gavaldà, R. (2007). Learning from time-changing data with adaptive windowing. *Proceedings of the 2007 SIAM International Conference on Data Mining*, 443–448.
- De Vito, S., Massera, E., Piga, M., Martinotto, L., & Di Francia, G. (2008). On field calibration of an electronic nose for benzene estimation in an urban pollution monitoring scenario. *Sensors and Actuators B: Chemical, 129*(2), 750–757.
- Desai, A., Freeman, C., Wang, Z., & Beaver, I. (2021). TimeVAE: A variational auto-encoder for multivariate time series generation. arXiv:2111.08095.
- Dunning, T., & Ertl, O. (2019). Computing extremely accurate quantiles using t-digests. arXiv:1902.04023.
- Esteban, C., Hyland, S. L., & Rätsch, G. (2017). Real-valued (medical) time series generation with recurrent conditional GANs. arXiv:1706.02633.
- Ho, J., Jain, A., & Abbeel, P. (2020). Denoising diffusion probabilistic models. *Advances in Neural Information Processing Systems, 33*.
- Lu, J., Liu, A., Dong, F., Gu, F., Gama, J., & Zhang, G. (2019). Learning under concept drift: A review. *IEEE Transactions on Knowledge and Data Engineering, 31*(12), 2346–2363.
- Montiel, J., et al. (2021). River: Machine learning for streaming data in Python. *Journal of Machine Learning Research, 22*(110), 1–8.
- Raab, C., Heusinger, M., & Schleif, F.-M. (2020). Reactive soft prototype computing for concept drift streams. *Neurocomputing, 416*, 340–351.
- Shin, H.-K., Lee, W., Yun, J.-H., & Kim, H. (2020). HAI 1.0: HIL-based augmented ICS security dataset. *13th USENIX Workshop on Cyber Security Experimentation and Test (CSET 20)*.
- Steinarsson, S. (2013). *Downsampling time series for visual representation* (MSc thesis). University of Iceland.
- Tan, S. C., Ting, K. M., & Liu, T. F. (2011). Fast anomaly detection for streaming data. *Proceedings of the 22nd International Joint Conference on Artificial Intelligence*, 1511–1516.
- Wang, Z., Pailoor, S., Prakash, A., Wang, Y., & Dillig, I. (2024). From batch to stream: Automatic generation of online algorithms. *Proceedings of the ACM on Programming Languages, 8*(PLDI), Article 188. https://doi.org/10.1145/3656418
- Yoon, J., Jarrett, D., & van der Schaar, M. (2019). Time-series generative adversarial networks. *Advances in Neural Information Processing Systems, 32*.
- Zenisek, J., Wolfartsberger, J., Sievi, C., & Affenzeller, M. (2018). Streaming synthetic time series for simulated condition monitoring. *IFAC-PapersOnLine, 51*(11), 643–648. https://doi.org/10.1016/j.ifacol.2018.08.391
