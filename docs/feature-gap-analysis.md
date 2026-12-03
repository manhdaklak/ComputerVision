# Đánh giá tính năng và đề xuất mở rộng engine nhận dạng

> Ngày: 2026-12-03. Phạm vi: engine `MVisionAIPlatform.VisionProcessing`, đã xong M0–M6 và T1–T3. Tài liệu so sánh engine với các sản phẩm thị giác máy công nghiệp, rồi đề xuất các chức năng nên xây thêm. Thông tin về sản phẩm khác lấy từ trang của hãng (phần lớn là tài liệu marketing), chưa được kiểm chứng độc lập.

## 1. Engine đang có gì

| Nhóm | Tính năng | Ghi chú |
|---|---|---|
| Đầu vào, API | `POST /v1/process` nhận ảnh upload; validate, giới hạn pixel; pipeline catalog có version; override params theo từng request; lỗi theo RFC 7807; contract OpenAPI 3.0.3 sinh được client C# bằng NSwag | Engine không lưu trạng thái: không lưu ảnh, không thống kê |
| Tiền xử lý | crop, resize, rotate, nắn phối cảnh, đổi không gian màu, blur, khử nhiễu, sharpen, CLAHE, làm phẳng nền, threshold (có ngưỡng tương phản tối thiểu), morphology | |
| Đếm truyền thống | `count.contours`, `count.distance_peaks` (tách vật chạm nhau), `count.area_estimate` | Vật chồng lên nhau nhiều vẫn đếm thiếu |
| Khay | `quality.check` (chặn ảnh xấu), `tray.locate` (tìm và nắn khay, cắt vành), `tray.pockets` (trạng thái từng ô) | Đã thử trên ảnh tổng hợp: 260/260 ảnh đếm đúng, 160/160 ảnh đúng trạng thái mọi ô |
| Model AI | `detect.onnx` đọc output kiểu YOLO hoặc DETR (letterbox, NMS, map toạ độ về ảnh gốc), `objects.filter` | **Chưa có model thật nào**; chưa có YOLO OBB (hộp xoay), chưa chia ô ảnh |
| Phát hiện lỗi | `defect.rules` (tỉ lệ lấp đầy theo vùng), `defect.template_diff` (so với ảnh mẫu) | Chưa có anomaly detection học từ ảnh tốt |
| Đánh giá | `vision-benchmark` (MAE, P/R/F1, độ đúng theo ô, kết luận PASS/FAIL nghiệm thu, quét params `--grid`), `vision-prelabel` (nhãn nháp) | Chưa chạy trên ảnh thật |

## 2. Sản phẩm tham khảo

| Sản phẩm | Tính năng đáng chú ý |
|---|---|
| **Cognex In-Sight** | Bộ công cụ: Blob, Edge, Histogram, Pattern Match (PatMax RedLine), đọc mã ID, OCR/OCV, Flaw Detection. In-Sight Vision Suite 26.1 gộp công cụ theo luật (đo, có/không, đếm pixel, tìm mẫu, đọc mã 1D/2D, dẫn hướng robot) với công cụ AI học từ ảnh mẫu, chạy ngay trên camera. |
| **Keyence CV-X / IV4** | AI Count; Auto-Teach học từ sản phẩm tốt để bắt sản phẩm khác thường. Có lưu ảnh để truy xuất. Kết nối PLC qua EtherNet/IP, PROFINET, RS-232C. |
| **Omron FH** | Lưu ảnh theo điều kiện (không lưu / chỉ NG / tất cả / khi số đo nằm trong một khoảng). Thống kê số lần đo, số NG, tỉ lệ NG. Trend monitor theo dõi xu hướng số đo. Tối đa 128 "scene" (công thức theo mã hàng). Hãng cảnh báo lưu ảnh làm chậm thời gian đo. |
| **MVTec HALCON / MERLIC** | Deep Counting (từ HALCON 23.05): đếm và định vị số lượng lớn vật, cần ít nhãn. Anomaly detection chỉ cần ảnh tốt, không cần gắn nhãn. Blob analysis truyền thống. |
| **Zebra Aurora Vision** | Hàng trăm công cụ kéo-thả (blob, calibration, đọc mã). Gói Deep Learning có OCR và anomaly detection; hãng nói 20–30 ảnh mẫu có thể đủ cho bài toán detection. |
| **LandingLens (Landing AI)** | Nền tảng làm trọn vòng đời model: gắn nhãn (phân loại, hộp, pixel), review nhãn, huấn luyện không cần chuyên gia AI, triển khai xuống thiết bị biên (LandingEdge). |
| **Roboflow** | Workflows ghép model, tracking và luật. Line Counter đếm vật đi qua vạch trên băng chuyền (video RTSP/GigE). Active Learning tự lấy mẫu ảnh trong sản xuất (độ tin cậy thấp, theo lớp) để người gắn nhãn rồi train lại. |
| **Ultralytics YOLO** | Đếm vật theo vùng, hộp xoay (OBB), export ONNX/OpenVINO để chạy CPU. **Giấy phép AGPL-3.0 hoặc bản thương mại trả phí**: phải xem xét trước khi đưa vào sản phẩm đóng (chưa kiểm tra điều khoản hiện hành, cần xác minh). |
| **Anomalib (Intel)** | PatchCore, EfficientAD…; export ONNX/OpenVINO; train chỉ với ảnh tốt. |

## 3. So sánh và khoảng trống

Mức ưu tiên tính theo việc đếm và kiểm tra hàng trong khay. "Engine" là phần Python; "Backend" là hệ thống C# gọi engine.

| # | Tính năng | Sản phẩm khác | Engine hiện tại | Ai nên làm | Ưu tiên |
|---|---|---|---|---|---|
| 1 | **Ảnh kết quả có vẽ đè** (khung vật, trạng thái ô, OK/NG) cho người vận hành | Tất cả các hãng | Chỉ trả ảnh trung gian của pipeline | Engine | **Cao** |
| 2 | **Số đo chất lượng ảnh mỗi lần chụp**, để theo dõi đèn/camera xuống cấp | Omron (trend monitor) | Chỉ có khi ảnh bị từ chối | Engine trả số, Backend vẽ xu hướng | **Cao** |
| 3 | **Cờ "cần người xem"** cho kết quả không chắc (ô `fragments`, fill sát ngưỡng, số đo sát ngưỡng chất lượng) | Roboflow Active Learning, Omron lưu ảnh theo điều kiện | Chưa có | Engine gắn cờ, Backend lưu ảnh | **Cao** |
| 4 | Lưu ảnh NG có điều kiện, thống kê tỉ lệ NG | Omron, Keyence | Không (engine không lưu) | **Backend** | Cao (phía backend) |
| 5 | Công thức theo mã hàng (scene/recipe) | Omron 128 scene | Có: pipeline catalog có version và override | Backend ánh xạ mã hàng sang pipeline | Đã đủ |
| 6 | **Đọc mã vạch/QR trên khay** để gán kết quả cho đúng lô | Cognex ID, Aurora | Chưa có | Engine (OpenCV có sẵn bộ đọc QR và barcode) | Trung bình |
| 7 | **Phân loại từng ô bằng model** (có hàng / trống / sai hàng), cho hàng phản quang mà phân ngưỡng không tách được | Keyence AI, Cognex Edge AI | Chưa có | Engine: `classify.onnx`, chạy trên từng ô của `tray.pockets` | Trung bình, **cần ảnh thật** |
| 8 | **AI đếm học từ ít ảnh** (Deep Counting, AI Count) | Cognex, Keyence, MVTec | Có `detect.onnx` nhưng chưa có model; chưa chia ô ảnh, chưa có OBB | Engine + train trên Kaggle (T4) | Trung bình, **cần ảnh thật** |
| 9 | Anomaly detection học từ ảnh tốt (kiểm tra ngoại quan) | MVTec, Zebra, Keyence Auto-Teach | Chỉ có so với một ảnh mẫu | Engine: `anomaly.onnx` (Anomalib) | Trung bình (khi có yêu cầu ngoại quan) |
| 10 | Tìm theo mẫu (pattern matching) để định vị khi khay không có viền rõ | Cognex PatMax | Chưa có; có chế độ `fixed` thay thế | Engine | Thấp |
| 11 | Đếm trên băng chuyền (tracking, đếm qua vạch, video) | Roboflow | Chưa có | Engine + nguồn video | Thấp (chưa có use case) |
| 12 | Đo kích thước bằng mm (calibration) | Cognex, Aurora | Chưa có | Engine | Thấp |
| 13 | Giao diện gắn nhãn, review | LandingLens, Roboflow | Có CLI `vision-prelabel` | Dùng công cụ có sẵn (ví dụ Label Studio, CVAT; cần kiểm tra giấy phép) thay vì tự viết | Thấp |
| 14 | Kết nối PLC (EtherNet/IP, PROFINET) | Keyence, Omron | Không | Backend hoặc gateway | Ngoài engine |

**Về YOLO:** engine sẵn sàng chạy model kiểu YOLO qua ONNX nhưng chưa có model, và các pipeline khay hiện không dùng YOLO. Nên train khi có ảnh thật và kết quả T3 cho thấy cách truyền thống không đủ (hàng phản quang, hàng chồng, nền phức tạp). Cần chốt giấy phép trước: Ultralytics là AGPL-3.0 hoặc trả phí. Kiến trúc đã tính đến lựa chọn giấy phép mở hơn như RF-DETR (Apache-2.0), mà `detect.onnx` đọc được vì output kiểu DETR.

## 4. Đề xuất lộ trình

| Bước | Nội dung | Cần ảnh thật? | Thay đổi contract |
|---|---|---|---|
| **F1** | **Kết quả cho vận hành:** (a) ảnh kết quả vẽ đè, trả khi request yêu cầu; (b) số đo chất lượng trong mọi response; (c) cờ `review` kèm lý do (ô `fragments`, fill sát `min_fill`, số đo sát ngưỡng chất lượng). | Không | Additive (thêm trường), client C# cũ không hỏng |
| **F2** | `code.read@1`: đọc QR/barcode trên khay, trả nội dung trong response. | Không (test bằng mã tự sinh) | Additive |
| **F3** | `classify.onnx@1` chạy trên từng ô, kết hợp với `tray.pockets`. | Có (để train) | Additive |
| **F4** (= T4) | Train detector trên Kaggle, export ONNX; chia ô ảnh; decoder OBB. | Có | Additive |
| **F5** | `anomaly.onnx@1` dùng model Anomalib. | Có (ảnh tốt) | Additive (`kind="anomaly"` đã có trong mô tả contract) |
| Backend | Lưu ảnh NG theo cờ `review`/NG; thống kê tỉ lệ NG và xu hướng số đo chất lượng; ánh xạ mã hàng → pipeline; PLC. | — | — |

Chưa làm: tracking băng chuyền, calibration mm, giao diện gắn nhãn riêng. Chỉ làm khi có use case cụ thể.

**Khuyến nghị:** làm F1 trước. F1 không cần ảnh thật, dùng được cho mọi mã hàng, và sinh ra dữ liệu (ảnh nghi ngờ, xu hướng chất lượng) mà F3–F5 cần để train. F2 nhỏ, làm ngay sau nếu khay có mã.

## Nguồn

- [Cognex In-Sight Vision Tools](https://docs.cognex.com/is_573/web/EN/ise/Content/Reference/VisionTools.htm), [Cognex Pattern Match](https://docs.cognex.com/is_573/web/EN/ise/Content/Reference/Pattern_Match.htm), [In-Sight Vision Suite trên UR marketplace](https://www.universal-robots.com/it/marketplace/products/01tTt00000EVnE9IAL/)
- [Keyence vision systems](https://www.keyence.com/products/vision/vision-sys/), [CV-X100 Auto-Teaching](https://photonics.com/Products/CV-X100_Auto-Teaching_Machine_Vision_System/pr52749), [Keyence vision và mạng PLC](https://www.keyence.com/ss/products/controls/network/case/vision.jsp)
- [Omron: lưu ảnh trên FH/FHV](https://omron.helpjuice.com/inspection-systems/how-to-log-images-in-fhfhv7), [Omron FH/FHV User's Manual](https://assets.omron.com/m/4dfcbe175c0518cd/original/FH-FHV-Series-Vision-System-User-s-Manual.pdf), [Omron FH series](https://automation.omron.com/en/ca/products/family/FH)
- [MVTec anomaly detection](https://www.mvtec.com/knowledge-base/technologies/deep-learning/methods/anomaly-detection), [MVTec object recognition / Deep Counting](https://mvtec.com/application-areas/applications/object-recognition)
- [Zebra Aurora Deep Learning](https://www.zebra.com/us/en/products/oem/software/aurora-deep-learning.html), [Aurora Vision Studio](https://zebra.com/us/en/products/oem/software/aurora-vision-studio.html), [Zebra thêm công cụ deep learning (2024)](https://www.zebra.com/us/en/about-zebra/newsroom/press-releases/2024/zebra-technologies-adds-new-deep-learning-tools-to-aurora-machine-vision-software.html)
- [LandingAI VI Platform Feature Guide](https://landing.ai/wp-content/uploads/2020/10/LandingAI_VI_Platform_Feature_Guide.10-20.pdf), [LandingEdge](https://www.automation.com/article/landing-ai-edge-landinglens-deep-learning-factory)
- [Roboflow: đếm vật trên băng chuyền](https://blog.roboflow.com/counting-objects-conveyor-belt/), [Roboflow Active Learning](https://docs.roboflow.com/deploy/active-learning), [Roboflow Workflows](https://blog.roboflow.com/workflows/amp)
- [Ultralytics OBB](https://docs.ultralytics.com/tasks/obb?h=bounding+box), [Ultralytics ONNX export](https://www.ultralytics.com/blog/using-the-onnx-integration-to-export-ultralytics-yolo-models), [YOLO11 + OpenVINO](https://docs.openvino.ai/2025/notebooks/yolov11-object-detection-with-output.html)
- [Anomalib export](https://anomalib.readthedocs.io/en/v1/markdown/guides/reference/deploy/index.html)
- Nghiên cứu trước đó (Cognex AI Count, Keyence IV4, Zebra 3D, đèn nền, SAHI, PatchCore): mục 2 của [tray-inspection-design.md](tray-inspection-design.md)
