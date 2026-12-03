# Kiểm tra và đếm hàng trong khay: thiết kế

> Trạng thái: **T1 đã làm xong** (2026-12-02): `quality.check@1`, `tray.locate@1`, pipeline `count-tray`. **T2 đã làm xong** (2026-12-03): `tray.pockets@1`, pipeline `count-pockets`. **Công cụ cho T3 đã có** (2026-12-03): `vision-prelabel`, nhãn `pockets`, kết luận nghiệm thu và `--grid` trong `vision-benchmark`. Còn thiếu ảnh thật để chạy. T4 chưa làm. Thiết kế này mở rộng engine `MVisionAIPlatform.VisionProcessing` hiện có (M0–M6). Kiến trúc chung xem ở [vision-processing-architecture.md](vision-processing-architecture.md).

## 1. Mục tiêu

Mỗi khay hàng trên dây chuyền được chụp một ảnh. Engine phải trả về:

1. **Số lượng hàng trong khay.** Với khay có ô định vị (pocket), trả thêm trạng thái từng ô: đủ, trống hoặc thừa.
2. **Vị trí từng con hàng** trên ảnh gốc, để UI khoanh vùng và người vận hành kiểm tra lại.
3. **Mức tin cậy của ảnh.** Nếu ảnh mờ, thiếu sáng hoặc không tìm thấy khay, engine **từ chối** ảnh thay vì trả về một con số sai.

Quyết định đạt hay không (so với số lượng kỳ vọng của mã hàng hoặc lệnh sản xuất) thuộc về backend C#, đúng như ranh giới đã chốt: engine chỉ xử lý ảnh.

## 2. Tham khảo: camera AI công nghiệp làm gì

| Sản phẩm / công nghệ | Cách làm | Điều ta học được |
|---|---|---|
| Cognex In-Sight SnAPP, công cụ AI Count (2024) | Huấn luyện bằng vài ảnh mẫu, gắn nhãn tốt/xấu qua giao diện web. Đếm được vật giống nhau, vật phản quang hoặc méo, độ tương phản thay đổi. Ví dụ dùng: đếm module trong khay pin EV. | Người vận hành chỉ cần cung cấp ít ảnh mẫu. Vật phản quang và độ tương phản thay đổi là các trường hợp phải chịu được. |
| Keyence IV4, công cụ AI Count | Đếm tối đa 999 vật mỗi ảnh. Vật không cần cố định vị trí. Cài đặt bằng ảnh OK/NG. Kiểm tra có/không ở nhiều vị trí bằng một thiết bị. | Cần cả 2 chế độ: đếm vật nằm tự do, và kiểm tra theo từng vị trí (pocket). |
| Zebra 3D profiler | Dựng bản đồ chiều cao của khay để bắt hàng bị thiếu hoặc chồng lên nhau, những lỗi mà ảnh 2D không thấy. | Hàng xếp chồng nhiều lớp thì ảnh 2D không đủ. Đây là giới hạn phải ghi rõ, không hứa trước. |
| Đèn nền (backlight) / silhouette | Vật đục nằm trên tấm đèn LED đều sáng, camera thấy bóng đen trên nền trắng, cho độ tương phản tối đa. Cần che ánh sáng môi trường. | Nhiều bài toán đếm được giải bằng **ánh sáng** chứ không phải bằng thuật toán. Đây là khuyến nghị số 1 về phần cứng. |
| YOLO + chia ô ảnh (SAHI, `supervision.InferenceSlicer`) | Chia ảnh lớn thành nhiều ô nhỏ rồi chạy detector, giúp phát hiện vật nhỏ. | Dùng khi hàng nhỏ so với khung hình hoặc xếp dày. |
| Anomalib / PatchCore | Chỉ cần học từ ảnh hàng tốt, rồi khoanh vùng những chỗ khác thường. | Dùng cho kiểm tra ngoại quan sau này, không cần thiết cho việc đếm. |

Nguồn: [Cognex AI counting tool](https://www.vision-systems.com/boards-software/article/55139074/cognex-launches-ai-powered-counting-tool), [Keyence IV4 applications](https://www.keyence.com/products/vision/vision-sensor/iv4/applications/), [Keyence presence inspection](https://keyence.com/ss/products/vision/visionbasics/use/inspection01), [Zebra detecting missing products](https://www.zebra.com/ap/en/resource-library/use-case-library/detecting-missing-products.html), [Edmund Optics silhouetting](https://www.edmundoptics.com/knowledge-center/application-notes/illumination/silhouetting-illumination-in-machine-vision/), [supervision InferenceSlicer](https://supervision.roboflow.com/latest/notebooks/small-object-detection-with-sahi/), [PatchCore](https://arxiv.org/pdf/2106.08265). Các con số của Cognex và Keyence là số liệu quảng cáo, chưa được kiểm chứng độc lập.

## 3. Engine hiện tại đếm hàng trong khay tốt đến đâu

Phép đo ngày 2026-12-02 dùng pipeline `count-parts@1` trên ảnh khay **tổng hợp** kích thước 1200×900, mỗi khay 40 con hàng hình elip, nhiễu σ=6, mỗi kịch bản chạy 5 ảnh. Số trong bảng là sai số so với 40.

| Kịch bản | Cả ảnh | Chỉ trong lòng khay |
|---|---|---|
| Tương phản cao, hàng tách rời | 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0 |
| Ánh sáng lệch mạnh từ trái sang phải | 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0 |
| Thấy vành khay | +1 ở cả 5 ảnh | 0, 0, 0, 0, 0 |
| Tương phản thấp (chênh 30 mức xám) | +9 … +19 | 0, 0, 0, 0, 0 |
| Hàng chồng lên nhau khoảng 30–40% | −5 … 0 | −5 … 0 |

**Kết luận:**

- Phần đếm hiện có đã đáp ứng được hàng có độ tương phản, kể cả khi tương phản thấp và ánh sáng không đều, **với điều kiện chỉ đếm bên trong lòng khay**.
- Thứ còn thiếu là bước **định vị khay**: tìm khay, nắn thẳng, rồi bỏ phần vành. Nếu không có bước này, vành khay và chênh lệch sáng giữa mặt khay với nền bàn sẽ bị đếm thành hàng.
- Hàng chồng lên nhau nhiều là giới hạn của phương pháp truyền thống. Có 3 cách xử lý: dùng gá hoặc rung để hàng tách nhau ra, dùng `count.area_estimate`, hoặc dùng model YOLO.
- Ảnh tổng hợp chưa thay thế được ảnh thật. Các con số trên chỉ chứng minh hướng đi đúng, **chưa phải cam kết độ chính xác**.

## 4. Thiết kế

```mermaid
flowchart LR
    CAM[Camera + đèn<br/>trigger theo khay] --> CS[Backend C#<br/>POST /v1/process<br/>pipeline_id theo mã hàng]
    CS --> Q[quality.check<br/>sáng, nét, tương phản]
    Q -- ảnh kém --> REJ[422 IMAGE_QUALITY<br/>chụp lại / báo vận hành]
    Q --> T[tray.locate<br/>tìm khay, nắn thẳng,<br/>bỏ vành]
    T --> M{Loại khay}
    M -- hàng nằm tự do --> A[count.distance_peaks<br/>hoặc count.area_estimate]
    M -- khay có ô --> P[tray.pockets<br/>trạng thái từng ô]
    M -- hàng phức tạp /<br/>chồng lấn --> D[detect.onnx<br/>YOLO + chia ô ảnh]
    A --> R[counts + objects<br/>toạ độ ảnh gốc]
    P --> R
    D --> R
    R --> CS2[C#: so với số lượng kỳ vọng,<br/>lưu ảnh và kết quả, báo OK/NG]
```

Mỗi mã hàng hoặc loại khay là **một file pipeline YAML** trong catalog, được ghim version. Kiến trúc không cần thay đổi; chỉ thêm 3 operation mới và một tuỳ chọn cho `detect.onnx`.

### 4.1. `quality.check@1`: chặn ảnh xấu

- **Đo:** độ sáng trung bình, tỉ lệ điểm ảnh cháy sáng hoặc quá tối, độ tương phản (độ lệch chuẩn hoặc khoảng phân vị p5–p95), độ nét (phương sai Laplacian).
- **Ngưỡng:** đặt trong params của pipeline, mỗi mã hàng một bộ.
- **Khi vượt ngưỡng:** trả 422 với mã lỗi **mới** `IMAGE_QUALITY` và `details` chứa các số đo, để C# hiển thị lý do và cho chụp lại.
- **Khi đạt:** trả các số đo trong response, phục vụ theo dõi xu hướng (ví dụ đèn yếu dần).
- **Lý do cần bước này:** đếm sai mà không ai biết nguy hiểm hơn nhiều so với một ảnh bị từ chối.

### 4.2. `tray.locate@1`: định vị và nắn thẳng khay

- `mode: auto`: tìm contour lớn nhất có dạng tứ giác (`approxPolyDP`, hoặc `minAreaRect` khi góc bị bo), sau đó warp phối cảnh về một hình chữ nhật đứng.
- `mode: fixed`: dùng 4 điểm cố định khi khay đã được gá chắc chắn. Chế độ này ổn định nhất và nên ưu tiên.
- Thêm `inset`: thu vào một khoảng tính bằng pixel hoặc phần trăm để bỏ vành khay.
- **Kiểm tra hợp lệ:** diện tích và tỉ lệ cạnh của khay phải nằm trong khoảng cho phép. Nếu không tìm thấy khay đạt yêu cầu thì trả 422 `TRAY_NOT_FOUND`, không đoán.
- **Toạ độ:** ma trận warp được ghi vào frame giống `image.perspective`, nên các object vẫn trả về theo toạ độ ảnh gốc mà không cần sửa gì thêm.

### 4.3. `tray.pockets@1`: khay có ô định vị

- **Lưới ô:** khai báo `rows`, `cols` và `area` (mép ngoài các ô ngoài cùng, tính bằng tỉ lệ trên ảnh khay đã nắn thẳng). `pocket_size` là phần lõi của mỗi ô được đo. Lưới đều là đủ cho các khay đã gặp; ô không đều (danh sách ô tường minh) để lại tới khi có khay thật cần đến.
- **Đánh giá từng ô:** dựa trên tỉ lệ foreground của mask và số đốm đủ lớn (`min_part_area`). `min_fill`, `max_fill`, `max_parts` cho ra các trạng thái `filled`, `empty`, `overfilled` (ví dụ hai con hàng trong một ô), cùng trạng thái `fragments` khi ô chỉ có mảnh vụn (hàng vỡ, hàng ô bên lấn sang). Cách làm giống `defect.rules`, chỉ áp theo lưới.
- **Kết quả:** mỗi ô là một object có `kind="pocket"`, `label` là trạng thái, `attributes.row`, `attributes.col`, `attributes.fill` và `attributes.parts`, xếp theo thứ tự từng hàng. `count` là số ô có hàng.
- **Contract:** chỉ là thay đổi additive. `kind` và `label` vốn là string mở, nên client C# cũ không bị hỏng.

### 4.4. `detect.onnx`: thêm tuỳ chọn chia ô ảnh

- **Tham số mới:** `tile: {size, overlap}`. Engine chạy model trên từng ô, ghép kết quả lại rồi chạy NMS toàn ảnh. Có thể tự cài bằng OpenCV hoặc dùng `supervision.InferenceSlicer`; quyết định khi benchmark.
- **Khi nào dùng:** hàng nhỏ (dưới khoảng 20 px trên ảnh đưa vào model), xếp dày hoặc chồng lấn, hình dạng phức tạp, hoặc nhiều loại hàng trong cùng một khay.
- **Mô hình:** YOLO được fine-tune trên ảnh thật của từng nhóm sản phẩm, huấn luyện **ngoài engine** (Kaggle hoặc GPU riêng), sau đó export sang ONNX và đặt vào `config/models` theo cách M5 đang làm.

### 4.5. Chọn chế độ cho từng loại hàng

| Tình huống | Chế độ | Ghi chú |
|---|---|---|
| Hàng tách rời, nổi rõ trên nền khay | `count.distance_peaks` | Không cần huấn luyện. Đã đo: đúng 100% trên ảnh tổng hợp. |
| Hàng giống nhau, dính nhau thành cụm | `count.area_estimate` | Ước lượng theo diện tích; chấp nhận sai số ±1. |
| Khay có ô cố định | `tray.pockets` | Nhanh nhất và ổn định nhất. Báo được ô nào thiếu. |
| Hàng chồng lấn, nhiều loại, nền phức tạp | `detect.onnx` (+ chia ô) | Cần 100–300 ảnh có nhãn cho mỗi nhóm hàng. |
| Hàng xếp nhiều lớp | Ngoài phạm vi 2D | Cần camera 3D hoặc thay đổi quy trình xếp hàng. |

## 5. Khuyến nghị phần cứng và môi trường

Các khuyến nghị này quyết định độ chính xác nhiều hơn thuật toán:

1. **Ánh sáng:** khay trong suốt hoặc có lỗ thì dùng **đèn nền LED** để tạo bóng hàng. Khay đục thì dùng đèn vòm hoặc đèn tán xạ để giảm phản quang. Che ánh sáng môi trường và không để đèn xưởng rọi thẳng vào vùng chụp.
2. **Gá khay và trigger:** cố định vị trí khay (chặn cơ khí). Chụp bằng cảm biến báo khay đến, không chụp liên tục.
3. **Độ phân giải:** con hàng nhỏ nhất nên chiếm tối thiểu khoảng 20–30 px chiều ngang trên ảnh. Đây là ngưỡng kinh nghiệm, cần thử thực tế.
4. **Màu nền và khay:** chọn khay có màu tương phản với hàng, ví dụ hàng sáng thì dùng khay tối.
5. **Camera:** cố định phơi sáng và gain, không để camera tự động chỉnh. Nếu không cố định, độ tương phản sẽ trôi theo thời gian.

## 6. Tiêu chí nghiệm thu (đề xuất, cần chốt với sản xuất)

- **Bộ ảnh thật:** tối thiểu 200 ảnh cho mỗi loại khay hoặc mã hàng. Bộ ảnh phải gồm cả khay đủ, thiếu 1, thừa 1 và trống, ở nhiều ca làm việc và điều kiện ánh sáng.
- **Độ chính xác:** tỉ lệ khay đếm đúng tuyệt đối ≥ 99.5%. Ảnh bị `quality.check` từ chối được tính riêng (gọi là tỉ lệ từ chối) và phải ≤ 1%.
- **Thời gian xử lý:** p95 ≤ 300 ms trên CPU cho phương pháp truyền thống. Với YOLO, đo trên phần cứng thật.
- **Cách đo:** dùng `vision-benchmark` (M4) với `labels.json` có số lượng hoặc trạng thái từng ô. Báo cáo gồm MAE, bias, tỉ lệ đúng tuyệt đối, độ trễ và phần `acceptance` kết luận PASS/FAIL theo các tiêu chí trên.

## 7. Roadmap

| Giai đoạn | Nội dung | Kiểm chứng |
|---|---|---|
| **T1** ✅ | `tray.locate@1` (auto + fixed), `quality.check@1`, mã lỗi `TRAY_NOT_FOUND` và `IMAGE_QUALITY`, pipeline mẫu `count-tray.yaml`. Kết quả trên ảnh tổng hợp: 260/260 ảnh đếm đúng tuyệt đối trên 13 kịch bản, kể cả khay rỗng, khay xếp dày, khay góc bo và vật dính ngoài vành; khoảng 150–270 ms trên CPU khi máy rảnh. Chưa làm: trả số đo chất lượng ảnh trong response khi ảnh đạt. | Test tổng hợp: khay xoay, nghiêng phối cảnh, thấy vành, tương phản thấp, ảnh mờ, ảnh tối, không có khay. Cập nhật contract và client NSwag. |
| **T2** ✅ | `tray.pockets@1` + pipeline mẫu `count-pockets.yaml`. Kết quả trên ảnh tổng hợp khay 4×6: 160/160 ảnh đúng trạng thái mọi ô trên 8 kịch bản (xoay, nghiêng, tương phản thấp, nhiễu, khay tối, ô sâu); trung vị khoảng 205 ms trên CPU. | Test: khay 4×6 thiếu ô, thừa ô, khay xoay, khay trống, khay đầy, qua API. |
| **T3** (công cụ ✅, chờ ảnh thật) | Thu ảnh thật, gắn nhãn, chạy benchmark, tinh chỉnh params cho từng mã hàng. Đã có công cụ: `vision-prelabel` ghi nhãn nháp để người sửa; `vision-benchmark` nhận nhãn theo ô, đưa ra kết luận PASS/FAIL theo mục 6 và quét params bằng `--grid`. Quy trình xem README, phần "Nghiệm thu trên ảnh thật (T3)". | Báo cáo theo mục 6, do `vision-benchmark` sinh ra. |
| **T4** (khi T3 cho thấy cần) | `detect.onnx` chia ô ảnh + fine-tune detector trên Kaggle. Đã có (2026-12-03): chọn RF-DETR (Apache-2.0) thay cho Ultralytics YOLO (AGPL-3.0); có `vision-dataset-coco` và `training/train_rfdetr.py` (train → ONNX → spec), đã kiểm chứng engine khớp `rfdetr.predict`. Còn thiếu: ảnh thật và chia ô ảnh. | Benchmark so với cách truyền thống trên cùng bộ ảnh. |

## 8. Rủi ro

| Rủi ro | Cách giảm |
|---|---|
| Chưa có ảnh thật; mọi số đo đều là ảnh tổng hợp | T3 là điều kiện bắt buộc trước khi chạy thật. Bắt đầu bằng một mã hàng pilot. |
| Hàng phản quang hoặc trong suốt | Ánh sáng phù hợp (mục 5), hoặc chuyển sang YOLO. |
| Hàng chồng lấn hoặc nhiều lớp | Thay đổi quy trình xếp, dùng YOLO, hoặc camera 3D. Ghi rõ là ngoài phạm vi 2D. |
| Mỗi mã hàng cần tinh chỉnh riêng | Dùng request overrides để thử, rồi lưu thành version YAML mới. |
