# Dataset columns

Written by datakit 1.0.0 at 2026-01-01 12:00:00 UTC; schema 1.2.0. Generated: do not edit. Describe it with `mesokit describe <this folder>`.

Rows (2): sub-SYN01_ses-01_task-align, sub-SYN01_ses-02_task-align

| Source | Feature | Rows | dtype | Shape (first row) | Unit | NWB path |
| --- | --- | --- | --- | --- | --- | --- |
| dataqueue_latency | data | 2/2 | float64 | 5721 | s | processing/timing/dataqueue_latency/data |
| dataqueue_latency | time_elapsed_s | 2/2 | float64 | 5721 | s | processing/timing/dataqueue_latency/timestamps |
| meso | external_file | 2/2 | str | scalar |  | acquisition/meso/external_file |
| meso | time_elapsed_s | 2/2 | float64 | 1200 | s | acquisition/meso/timestamps |
| meso_clock_delta | data | 2/2 | float64 | 1200 | s | processing/timing/meso_clock_delta/data |
| meso_clock_delta | time_elapsed_s | 2/2 | float64 | 1200 | s | processing/timing/meso_clock_delta/timestamps |
| meso_receipt_latency | data | 2/2 | float64 | 1200 | s | processing/timing/meso_receipt_latency/data |
| meso_receipt_latency | time_elapsed_s | 2/2 | float64 | 1200 | s | processing/timing/meso_receipt_latency/timestamps |
| mesomap | L_MOp | 2/2 | float64 | 1199 | a.u. | processing/ophys/mesomap_fluorescence/traces/data[:, 0] |
| mesomap | L_VISp | 2/2 | float64 | 1199 | a.u. | processing/ophys/mesomap_fluorescence/traces/data[:, 1] |
| mesomap | time_elapsed_s | 2/2 | float64 | 1199 | s | processing/ophys/mesomap_fluorescence/traces/timestamps |
| nwb | advisories | 2/2 | str | scalar |  | scratch/provenance |
| nwb | file | 2/2 | str | scalar |  |  |
| nwb | identifier | 2/2 | str | scalar |  | scratch/provenance |
| nwb | provenance | 2/2 | str | scalar |  | scratch/provenance |
| nwb | session_start_time | 2/2 | str | scalar |  | scratch/provenance |
| nwb | t0_tier | 2/2 | str | scalar |  | scratch/provenance |
| nwb | t0_unix_s | 2/2 | float | scalar |  | scratch/provenance |
| session_config | DOB | 2/2 | str | scalar |  | scratch/experiment_configuration/value |
| session_config | duration | 2/2 | str | scalar |  | scratch/experiment_configuration/value |
| session_config | experimenter | 2/2 | str | scalar |  | scratch/experiment_configuration/value |
| session_config | genotype | 2/2 | str | scalar |  | scratch/experiment_configuration/value |
| session_config | protocol | 2/2 | str | scalar |  | scratch/experiment_configuration/value |
| session_config | session | 2/2 | str | scalar |  | scratch/experiment_configuration/value |
| session_config | sex | 2/2 | str | scalar |  | scratch/experiment_configuration/value |
| session_config | species | 2/2 | str | scalar |  | scratch/experiment_configuration/value |
| session_config | start_on_trigger | 2/2 | str | scalar |  | scratch/experiment_configuration/value |
| session_config | subject | 2/2 | str | scalar |  | scratch/experiment_configuration/value |
| session_config | synth_seed | 2/2 | str | scalar |  | scratch/experiment_configuration/value |
| session_config | task | 2/2 | str | scalar |  | scratch/experiment_configuration/value |
| treadmill | distance_mm | 2/2 | float64 | 1508 | m (x0.001 from stored values) | acquisition/treadmill_distance/data |
| treadmill | speed_mm | 2/2 | float64 | 1508 | m/s (x0.001 from stored values) | acquisition/treadmill_speed/data |
| treadmill | time_elapsed_s | 2/2 | float64 | 1508 | s | acquisition/treadmill_distance/timestamps |
| treadmill_clock_delta | data | 2/2 | float64 | 1508 | s | processing/timing/treadmill_clock_delta/data |
| treadmill_clock_delta | time_elapsed_s | 2/2 | float64 | 1508 | s | processing/timing/treadmill_clock_delta/timestamps |
| ttl_edge_count | data | 2/2 | int64 | 3013 | edges | acquisition/ttl_edge_count/data |
| ttl_edge_count | time_elapsed_s | 2/2 | float64 | 3013 | s | acquisition/ttl_edge_count/timestamps |
| ttl_read_duration | data | 2/2 | float64 | 3013 | s | processing/timing/ttl_read_duration/data |
| ttl_read_duration | time_elapsed_s | 2/2 | float64 | 3013 | s | processing/timing/ttl_read_duration/timestamps |
| ttl_start_trigger | data | 2/2 | object | 1 | n/a | acquisition/ttl_start_trigger/data |
| ttl_start_trigger | time_elapsed_s | 2/2 | float64 | 1 | s | acquisition/ttl_start_trigger/timestamps |
