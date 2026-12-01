# Đề xuất tách OC-SORT sang process riêng

## Kết luận

**NO-GO cho bật tracker process mặc định ở bản triển khai hiện tại; GO cho một lượt đo A/B sạch trên Orin.** Báo cáo lần 1 chỉ có một lần chạy mỗi cấu hình và chưa đo được thread CPU. Các output A/B hiện tại trong workspace đã bị người giao việc đánh giá là không ổn và sẽ bị xóa, nên tài liệu này không dùng chúng làm bằng chứng. Không có kết quả A/B mới được chấp nhận để xác nhận mục tiêu B3 k=2, HOTA 70+.

## Căn cứ từ lần chạy ngày 20/11/2026

Các số dưới đây được chép từ báo cáo “Nhận xét kết quả chạy trên Jetson Orin AGX — lần 1”, chạy một lần/cấu hình trên Jetson Orin AGX MAXN + `jetson_clocks`, TensorRT FP16, bốn bản sao VNTraffic 1080p 30 FPS. Đây là đường cơ sở có giá trị tham khảo, không phải đo kiểm độ tin cậy thống kê.

| Cấu hình TensorRT, real-time | Rơi frame | Độ trễ TB / p95 | HOTA | CPU tracker, ms/frame đã xử lý |
|---|---:|---:|---:|---:|
| B3 k=2 | 8.0% | 28 / 73 ms | 64.85 | est 1.71 + track 3.03 |
| B3 k=3 | 0.6% | 16 / 53 ms | 68.63 | est 2.18 + track 2.50 |
| B3 k=4 | 5.5% | 23 / 70 ms | 61.03 | est 3.26 + track 2.93 |
| B3 k=6 | 27.7% | 34 / 105 ms | 43.12 | est 4.84 + track 3.45; advance 1.83 |

Ở k=2, 293/334 lượt detect là batch 2, thời gian detect trọn gói khoảng 29 ms/lượt nhưng forward 14.3 ms. Tổng forward khoảng 4.5 giây trên 17.7 giây, tức GPU bận khoảng 26%. Với một ảnh, detect trọn gói là 16–17 ms, trong đó forward khoảng 8.5 ms. Vì letterbox, NMS và rescale vẫn chạy CPU ở tiến trình chính, tách tracker không loại bỏ nút thắt CPU của detect.

Ở B3 k=3, tracking 2.50 ms cộng estimation 2.18 ms trên mỗi frame đã xử lý × khoảng 114 frame/s tương đương khoảng 0.53 CPU-core. Chỉ phần này có thể được chuyển khỏi vòng điều phối; đây không phải dự báo mức tăng thông lượng.

### Kiểm chứng giả thuyết GIL và tăng số track

Kết luận “một nhân bận 96–100%, trung bình 12 nhân 8%, vì vậy GIL là nút thắt” trong báo cáo lần 1 chưa đứng vững. Log tegrastats dài khoảng 58 phút, không phải hai giờ; khoảng 43 phút là build TensorRT. Thống kê gộp cả build không thể đại diện cho lượt real-time. Cắt xấp xỉ theo cửa sổ cấu hình cho tổng tải khoảng 2.5–2.8 core và ở k=3, ba core bận nhất có trung vị 100%. Cửa sổ đó vẫn lẫn predecode và TrackEval, và tegrastats không phân biệt main thread với thread detect.

Giả thuyết k lớn làm tăng số track sống vẫn chưa có số track sống theo k để xác nhận. Báo cáo lần 1 chỉ đo thấy estimation tăng từ 2.6 ms ở k=3 lên 5.6 ms ở k=6. `tools/bench_tracker.py` đã báo cáo số track mean/max; phải lưu kết quả cho mỗi k và đối chiếu với CPU thread/process khi đo lại.

## Kiểm toán thiết kế và thay đổi trong nhánh này

`MultiStreamRunner.run_async()` chạy detect trong một worker thread. Ở chế độ tracker process, mỗi stream có một process và một pipe song công; pipe giữ thứ tự command của chính stream đó. NCC và `async_gpu=0` không được hỗ trợ. `tracker_procs=0` vẫn là mặc định.

Hai điểm gây chờ không cần thiết đã được sửa:

- Worker trước đây hỏi parent cấp ID cho mỗi track mới. Parent phục vụ theo thứ tự stream, khiến worker sau có thể chờ worker trước dù hai stream độc lập. ID giờ bắt đầu cục bộ trong từng worker. Mỗi stream được ghi vào file MOT riêng và TrackEval đánh giá riêng từng stream, nên chỉ cần ID ổn định trong stream. Kiểm tra tương đương chuẩn hóa nhãn ID trước khi so file MOT.
- Vòng lặp trước đây không chọn tick mới cho bất kỳ stream nào khi còn tracker update pending. Giờ chỉ stream đang chờ worker của chính nó bị đánh dấu busy. Những stream khác có thể tiếp tục; từng pipe vẫn giữ thứ tự lệnh và mỗi stream chỉ có một command đang tác động tới policy/tracker.

Spawn worker gọi target trong `emo_ocsort.tracker_proc`; module này không import PyTorch. `tools/run_multi.py` import NumPy và OpenCV ở cấp module nhưng chỉ import Torch trong hàm chạy detector của tiến trình chính. Thời gian startup, PSS/RSS từng process, số thread CPU và thời gian IPC cần được ghi lại; chưa có số đo được chấp nhận cho các chi phí này. `perf_counter()` trên Linux dùng đồng hồ monotonic dùng chung giữa process; bài đo phải xác nhận sai lệch bằng so sánh timestamp gửi/hoàn tất.

`--pin_trackers` hiện ghim tracker vào các CPU khả dụng đầu tiên, không ghim main hoặc detector và có thể chọn core 0. Không bật pinning làm mặc định. Khi đo, so sánh không ghim với phân vùng core được xác nhận trên chính thiết bị; ghi cả core affinity của main, detector và tracker.

## So sánh phương án

| Phương án | Độ phức tạp | Lợi ích có thể có | Rủi ro | RAM / IPC |
|---|---|---|---|---|
| A. Một process, Kalman vector hóa | Thấp–vừa; code opt-in đã có | Tập trung vào chi phí predict/skip tăng theo k; chưa có số Orin hợp lệ được chấp nhận | sai khác số học; có thể không giảm association/NMS | Ít RAM thêm, không IPC |
| B. Một tracker process mỗi stream | Vừa; đã có code, vừa bỏ cấp ID toàn cục và cổng chờ batch | Tận dụng core khác, các worker chạy độc lập; lợi ích real-time chưa được xác nhận bằng lượt đo sạch | thêm startup, lỗi worker, áp lực bộ nhớ và tranh CPU | Một process/stream, pipe cho lệnh/kết quả; IPC phải đo |
| C. Một process tracker chung | Vừa | Tách tracker khỏi GIL của detector/main | tracker vẫn tuần tự trên một core; queue có thể thành nút thắt | Ít RAM hơn B, nhưng vẫn IPC |
| D. B + đưa preprocess/NMS lên GPU | Cao; cần sửa đường detector | Xử lý phần CPU detect vẫn còn sau khi tách tracker | thay đổi detector/độ chính xác; phụ thuộc backend | RAM GPU thêm, IPC tracker như B |
| E. A + B | Vừa–cao | Giảm predict/skip và song song hóa tracker nếu cả hai là phần đáng kể | nhiều biến thể cần cô lập; lợi ích có thể chồng lấn | RAM/process như B, không tăng IPC vì A |

**Khuyến nghị:** đo riêng A và B trước; chỉ chọn E nếu phép đo thread/process cho thấy prediction còn đáng kể sau vector hóa và B cải thiện real-time. Không chọn C vì tracker chung vẫn là hàng đợi tuần tự. Nếu detect CPU vẫn chi phối, thử D sau khi có baseline mới. Trong các lựa chọn này, E hoặc D có đường mở rộng tới luồng thứ năm; nhưng baseline offline k=3 chỉ 144.1 FPS so với nhu cầu 150 FPS, nên chưa có dư địa chứng minh cho 5 luồng.

## Tiêu chí kết luận

- **Tương đương offline:** dùng detection cache, so file MOT mỗi stream sau ánh xạ ID ổn định; đồng thời so HOTA, IDSW, FP và FN. Test cache cục bộ kiểm tra đúng định dạng và thứ tự stream.
- **Real-time trên Orin, 4 luồng:** rơi frame ≤1–2%, p95 ≤100 ms. B3 k=3 là mốc không thoái lui: lần 1 đạt 0.6%, 53 ms, HOTA 68.63.
- **Mục tiêu k=2:** chỉ ghi đạt nếu ba lần chạy trở lên và khoảng tin cậy/độ phân tán hỗ trợ HOTA khoảng 70 trở lên; báo cáo lần 1 cho biết nhiễu HOTA khoảng ±1–2 điểm.
- **Chi phí:** startup, RSS/PSS, CPU main/detector/tracker, IPC trung bình/p99, nhiệt và ổn định queue trong lượt dài.
- Không suy diễn tốc độ Jetson từ máy phát triển. Không dùng detection cache để đo tốc độ real-time.

## Kế hoạch đo lại

Chạy `bash tools/jetson_tracker_process_rerun.sh` trên Orin sau khi cấu hình TensorRT theo `docs/JETSON.md`. Script tạo phase có timestamp mới, không ghi đè output cũ; mặc định chạy ba lượt xen kẽ proc0/proc1 cho B1 và B3 k=2..6, đo sysmon, thử B3 k=2/3 với năm luồng, sau đó chạy ổn định 10 phút cho k=2/3 ở cả hai chế độ. Có thể đổi `PHASE`, `REPEAT`, `LONG_DURATION_S`, `EMO_OUTPUT_ROOT` và `PY` qua biến môi trường.

Mỗi lượt cần giữ `config.json`, `summary.json`, `metrics.json`, `sysmon.json`, `sysmon.csv`, log tegrastats và output raw. Sysmon mới ghi CPU từng thread trên Linux `/proc/<pid>/task/*/stat`, process CPU/PSS, core load, GPU, nhiệt và điện năng. Dùng `tools/summarize_tracker_process.py --phase <phase>` để tạo bảng Markdown mean ± độ lệch chuẩn mẫu giữa các lượt. `tools/bench_tracker.py` cần chạy với cùng cache cho mỗi k để ghi số track sống mean/max.

Sau khi có số liệu sạch:

1. So proc0/proc1 cho bốn luồng B3 k=2,3,4,6 và B1; đối chiếu cả drop, p95, HOTA và CPU từng thread.
2. Chạy vectorized Kalman độc lập với cùng k/cấu hình; sau đó mới thử kết hợp A+B nếu cả hai đóng góp.
3. Thử pinning theo phân vùng main/detect và tracker, so với không ghim; không mặc định ghim core 0.
4. Kiểm tra process không mồ côi sau Ctrl+C, lỗi worker và dừng giữa lượt.
5. Xác nhận 10 phút k=2/3 không tăng queue, không giảm xung do nhiệt; xác nhận lại kết quả 5 luồng trước khi khuyến nghị mở rộng.

## Việc chưa được kiểm chứng

Chưa có phép đo A/B mới được chấp nhận sau khi loại các output hiện tại khỏi căn cứ. Chưa có phép đo CPU theo thread trong khoảng real-time sạch, startup/RAM worker được chấp nhận, p99 IPC, track count theo k, kiểm chứng đồng hồ giữa process, pinning, ma trận năm luồng hay lượt ổn định 10 phút k=2 và k=3. Vì vậy tài liệu này không khẳng định tách process đã đạt mục tiêu HOTA 70 hoặc đã loại bỏ GIL khỏi nút thắt tổng thể.
