# Jetson full run

- TensorRT tracker A/B matrix: [jetson_trt/summary.md](jetson_trt/summary.md), [jetson_trt/sysmon_summary.md](jetson_trt/sysmon_summary.md), [direct comparison](jetson_trt/tracker_proc_compare.md)
- PyTorch tracker A/B matrix: [jetson_pt/summary.md](jetson_pt/summary.md), [jetson_pt/sysmon_summary.md](jetson_pt/sysmon_summary.md), [direct comparison](jetson_pt/tracker_proc_compare.md)
- Offline sysmon overhead A/B: [jetson_full_overhead/sysmon_summary.md](jetson_full_overhead/sysmon_summary.md) and [direct comparison](jetson_full_overhead/sysmon_compare.md)
- Continuous 1800s system run: [jetson_full_long/ORIN_B3_k3_tracker1_1800s/sysmon.json](jetson_full_long/ORIN_B3_k3_tracker1_1800s/sysmon.json)
- tegrastats session log: /home/orin/emo/EmoOcSortJetson/outputs/jetson_full_fixed/tegrastats_20261130_215424.log

Repeats: 3; tracker modes in the matrix: both; system sample interval: 0.5s; long-window size: 60s.
