# MVisionAIPlatform.VisionProcessing

Computer Vision engine (Python) của MVisionAIPlatform. Kiến trúc và roadmap: [../docs/vision-processing-architecture.md](../docs/vision-processing-architecture.md).

## Môi trường

Toàn bộ toolchain nằm trong project, không cài vào hệ thống:

| Thư mục | Nội dung |
|---|---|
| `.tools/uv-env` | `uv` (cài từ PyPI bằng Python có sẵn trên máy) |
| `.tools/python` | Python theo `.python-version` (3.13), do uv quản lý |
| `.tools/uv-cache` | Cache tải gói (khai báo trong `uv.toml`) |
| `.venv` | Virtualenv của project |

```powershell
./scripts/bootstrap.ps1
```

Sau đó luôn gọi uv qua `scripts/uv.ps1` để giữ đúng các thư mục trên:

```powershell
./scripts/uv.ps1 run pytest
```

```powershell
./scripts/uv.ps1 run ruff check
```

```powershell
./scripts/uv.ps1 run vision-processing
```

API docs: `http://127.0.0.1:8000/docs`. Health: `GET /health/live`, `GET /health/ready`.

## API xử lý (M2)

| Endpoint | Mục đích |
|---|---|
| `POST /v1/process` | Multipart: `image` (file) + `request` (chuỗi JSON `ProcessRequest`) |
| `GET /v1/operations` | Operation, port vào/ra và JSON Schema của params |
| `GET /v1/pipelines`, `GET /v1/pipelines/{id}` | Pipeline trong catalog |

```powershell
curl.exe -F "image=@parts.png" -F 'request={"pipeline_id":"binarize-otsu","options":{"return_images":["mask"]}}' http://127.0.0.1:8000/v1/process
```

`request` gồm đúng một trong hai: `pipeline_id` (pipeline trong `config/pipelines/*.yaml`) hoặc `pipeline` (định nghĩa inline để thử nghiệm). Ngoài ra có `overrides` để ghi đè params theo id step, và `options.return_images` để nhận lại các slot ảnh dưới dạng PNG base64. Response ghi version đã ghim của từng operation (ví dụ `image.crop@1`) cùng thời gian xử lý. Toàn bộ contract, kể cả `ProcessRequest` và `ProblemDetails`, có trong `/openapi.json` để phía C# sinh client.

Bản contract được commit ở [contracts/openapi.json](contracts/openapi.json), nên phía C# sinh client mà không cần chạy engine. Mỗi lần đổi API hoặc version package, chạy lại lệnh sau (test `test_contract_export` sẽ fail nếu file đã cũ):

```powershell
.\.venv\Scripts\vision-openapi.exe
```

Contract được xuất theo OpenAPI 3.0.3 thay vì 3.1, vì NSwag 14 sinh class rỗng cho các trường nullable của 3.1. Đã kiểm chứng ngày 2026-12-02 với NSwag 14.8 trên .NET 10: client sinh ra build sạch, upload ảnh và đếm đúng khi gọi engine thật, lỗi trả về thành `ApiException<ProblemDetails>`. Lệnh sinh client đã dùng:

```powershell
nswag openapi2csclient /input:contracts/openapi.json /output:VisionClient.cs /namespace:MVisionAIPlatform.VisionProcessing.Client /className:VisionProcessingClient /generateClientInterfaces:true /jsonLibrary:SystemTextJson /operationGenerationMode:SingleClientFromOperationId
```

Client do NSwag sinh gửi `null` cho mọi property chưa gán. Engine coi `null` ở trường không bắt buộc là "không truyền". Trường bắt buộc và key lạ thì vẫn bị từ chối. `ObjectResult.attributes` đến phía C# dưới dạng `IDictionary<string, object>`, với giá trị là `JsonElement`.

Pipeline là chuỗi step tuyến tính dùng chung các slot có tên. Mỗi port mặc định đọc và ghi vào slot cùng tên (`image`); khai báo `inputs`/`outputs` để giữ ảnh trung gian, ví dụ lưu mask vào slot `mask` mà vẫn giữ ảnh gốc. Engine kiểm tra cách nối các step và params trước khi decode ảnh. File YAML trong catalog phải ghim version (`op: image.crop@1`); file nào sai thì server không khởi động.

## Detection bằng model ONNX (M5)

Model được train bên ngoài engine (ví dụ RF-DETR, license Apache-2.0), export sang ONNX rồi đặt vào `config/models/` cùng một file mô tả:

```yaml
# config/models/parts.yaml
id: parts
version: 1
path: parts-v1.onnx            # tính từ thư mục chứa file YAML này
sha256: <sha256 của file .onnx> # kiểm tra khi load, khuyến nghị có
input: { width: 640, height: 640, color: rgb, letterbox: true }
output_format: yolo             # yolo: [1, 4+C, N], có NMS | detr: boxes [1,N,4] + logits [1,N,C]
labels: [part, screw]
```

```yaml
# bước trong pipeline
- id: detect
  op: detect.onnx@1
  params: { model_id: parts, confidence: 0.35, iou: 0.45 }
- id: parts
  op: objects.filter@1
  params: { labels: [part] }
  inputs: { objects: objects }
  outputs: { objects: parts }
```

- Model được load lazy ở lần dùng đầu tiên. Lỗi cấu hình (file thiếu, sai sha256, sai kích thước hoặc kiểu input, output không đúng định dạng) trả 500 `CONFIGURATION_INVALID`. Client không nên retry lỗi này; phải sửa cấu hình rồi restart engine, vì lỗi load được ghi nhớ. Chỉ lỗi khi đang chạy inference mới trả 503 `MODEL_UNAVAILABLE`.
- DETR: nếu không phân biệt được tensor boxes và logits qua shape (ví dụ đúng 4 nhãn), khai báo tên output: `outputs: { boxes: dets, logits: labels }`. Model kiểu RF-DETR có thể có thêm một kênh "no-object", và kênh đó cũng cần một nhãn trong `labels`. RF-DETR thường resize kiểu stretch và chuẩn hoá theo mean/std ImageNet, nên cần đặt `letterbox: false` cùng `mean`/`std` tương ứng.
- YOLO: chỉ hỗ trợ output mặc định của exporter YOLOv8/YOLO11 (`[1, 4+C, N]`, không gồm NMS). Các biến thể export kèm NMS/end-to-end, YOLOv5 (có objectness) và model segmentation sẽ bị từ chối với lỗi cấu hình.
- `classes` lọc theo nhãn trước NMS/top-k; nhãn không tồn tại trả 422. Box nằm hoàn toàn trong vùng padding của letterbox bị bỏ.
- `model_id` sai bị phát hiện ngay lúc compile pipeline; với pipeline trong catalog thì phát hiện lúc khởi động.
- Box được map ngược qua letterbox và mọi bước crop/resize trước đó, nên toạ độ trả về là toạ độ ảnh gốc.
- GPU: đặt `VP_ONNX_PROVIDERS='["CUDAExecutionProvider", "CPUExecutionProvider"]'` và cài `onnxruntime-gpu` thay cho `onnxruntime`. Provider nào không có trên máy sẽ được bỏ qua và lùi về CPU.
- **Chưa kiểm chứng với model thật.** Định dạng output `detr` dựa trên cách các exporter kiểu RF-DETR thường xuất; cần đối chiếu với file `.onnx` thật trước khi dùng. Hiện test chỉ dùng model ONNX sinh ra có output cố định.
- File `*.onnx` không được commit (đã nằm trong `.gitignore`).

### Train model RF-DETR (Apache-2.0)

Engine chạy model qua ONNX. Phần train nằm ngoài engine, trong một môi trường Python riêng có PyTorch (Kaggle hoặc máy có GPU):

1. **Chuyển nhãn sang COCO:** `labels.json` phải có `objects` kèm `bbox`. Ảnh chỉ có `count` hoặc `pockets` thì không dùng được để train và sẽ bị bỏ qua.

   ```powershell
   ./scripts/uv.ps1 run vision-dataset-coco --dataset data/parts --output data/parts-coco --valid 0.2
   ```

2. **Train và export:** cài PyTorch cho phần cứng đang dùng, sau đó chạy `pip install -r training/requirements.txt` rồi:

   ```powershell
   python training/train_rfdetr.py --data data/parts-coco --model-id parts --size small --epochs 50 --output runs/parts
   ```

   Script sinh `runs/parts/parts.onnx` và `runs/parts/parts.yaml`. File spec có sẵn checksum, kích thước đầu vào, cách chuẩn hoá ảnh và danh sách nhãn. Kênh "không có vật" của RF-DETR được đặt nhãn `__background__`, và engine không bao giờ trả kênh này.
3. **Triển khai:** chép cả hai file vào `config/models`, rồi dùng `detect.onnx` với `model_id: parts`.

- **Kích cỡ model:** script chỉ cho chọn `nano`, `small`, `medium`, `large`, là các bản có weights Apache-2.0. Những cỡ khác dùng giấy phép riêng của Roboflow.
- **Đã kiểm chứng ngày 2026-12-03 (CPU):**
  - Với model COCO pretrained (Nano), engine ra cùng vật như `rfdetr.predict`: khung lệch dưới 1 px, điểm lệch tối đa 0.011. Độ lệch nhỏ này do engine resize ảnh 8-bit còn rfdetr resize ảnh số thực.
  - Với model fine-tune 2 epoch trên dữ liệu tổng hợp, kết quả trùng khớp hoàn toàn.
  - Chưa train trên ảnh hàng thật.

## Phát hiện lỗi cơ bản (M6)

| Operation | Dùng khi | Đầu ra |
|---|---|---|
| `defect.rules@1` | Kiểm tra có/thiếu chi tiết theo vùng cố định trên mask: `min_fill` (phải có) hoặc `max_fill` (phải trống) | Slot `objects`, mỗi vùng vi phạm là một object, kèm `attributes.reason` = `missing` hoặc `excess` |
| `defect.template_diff@1` | So với ảnh chuẩn trong `config/references/` (`VP_REFERENCES_DIR`): căn chỉnh ECC (xoay + dịch), chuẩn hoá độ sáng, lấy hiệu ảnh, threshold | Slot `defects`, mỗi vùng khác biệt là một object |

```yaml
- id: inspect
  op: defect.template_diff@1
  params: { reference: golden-part.png, threshold: 40, min_area: 30 }
```

- Mọi lỗi tìm được là object có `kind: "defect"`, toạ độ theo ảnh gốc.
- Engine không kết luận đạt/không đạt; phía C# quyết định dựa trên số lượng và vị trí lỗi.
- `template_diff` cần chi tiết được đặt ở vị trí lặp lại được và ánh sáng ổn định.
  - Ảnh không căn chỉnh được, hoặc căn chỉnh xong vẫn khác ảnh chuẩn quá nhiều (`min_alignment`, mặc định hệ số tương quan 0.7), trả 422 `IMAGE_INVALID` thay vì báo lỗi giả.
  - Chỉ so sánh vùng mà ảnh thật sự phủ tới sau căn chỉnh, nên viền ảnh không sinh lỗi giả.
  - `max_defects` (mặc định 100) giới hạn số object trả về; `count` vẫn là tổng số vùng khác biệt.
  - `open_size` (mặc định 3) xoá các khác biệt mảnh hơn 3 px. Đặt 1 để giữ vết xước mảnh, nhưng khi chi tiết bị xoay thì vết 1–2 px bị nội suy làm mờ và không còn phân biệt được.
  - `min_area` và `area_px` tính theo pixel của ảnh chuẩn; `area` của object tính theo pixel ảnh gốc.
- Nếu chi tiết thay đổi nhiều giữa các mẫu, nên dùng anomaly detection (sau MVP).

## Đếm hàng trong khay (T1)

Thiết kế xem ở [docs/tray-inspection-design.md](../docs/tray-inspection-design.md). Pipeline mẫu là `count-tray`. Nó lần lượt: kiểm tra chất lượng ảnh, tìm khay, nắn thẳng khay, cắt bỏ vành, rồi đếm hàng sáng nằm bên trong.

| Operation | Làm gì | Khi không đạt |
|---|---|---|
| `quality.check@1` | Đo các chỉ số: độ sáng trung bình, độ tương phản (khoảng p1–p99), tỉ lệ điểm ảnh đen kịt (`clipped_dark`) và cháy sáng (`clipped_bright`) tính riêng, độ nét (phương sai Laplacian). Ngưỡng mặc định chỉ loại ảnh hỏng rõ ràng (ảnh phẳng, quá tối, quá chói). Nên siết lại cho từng sản phẩm dựa trên ảnh tốt. Băng tải đen thì nâng `max_clipped_dark`, đèn nền thì nâng `max_clipped_bright`. Kiểm tra độ nét mặc định tắt; muốn bật thì đặt `min_sharpness`. Ảnh đạt thì đi tiếp nguyên vẹn. | 422 `IMAGE_QUALITY`; `details.failed` cho biết tiêu chí nào trượt, `details.metrics` chứa số đo |
| `tray.locate@1` | `auto`: tìm viền khay bằng edge, nên khay sáng hơn hay tối hơn mặt bàn đều được. Mỗi cạnh khay được fit thành một đường thẳng, bỏ qua phần góc và các điểm lệch, nên khay góc bo hay có vật dính sát ngoài vành không làm sai khung. Phần nằm ngoài viền khay (kể cả cung vành ở góc bo) được phủ bằng màu đáy khay. Mặc định engine chỉ xét viền lớn nhất. Nếu đặt `aspect_ratio`, engine thử thêm các viền nhỏ hơn có đúng tỉ lệ đó, để một tờ giấy cạnh khay bị cắt không bị nhận nhầm là khay. Ảnh ra luôn nằm ngang (cạnh dài nằm ngang); với khay gần vuông (các cạnh chênh dưới 5%), cạnh nằm cao nhất trong ảnh được giữ làm cạnh trên. `fixed`: dùng 4 góc cho trước (`points`, phải nằm trong ảnh), ổn định nhất khi khay có gá. Sau khi nắn thẳng, `inset` (mặc định 3% mỗi cạnh) cắt bỏ vành. Toạ độ object vẫn trả theo ảnh gốc. | 422 `TRAY_NOT_FOUND`; `details.reason` là một trong `no_outline`, `too_small` (thử hạ `edge_threshold`), `border` (viền chạm mép ảnh: khay bị cắt, hoặc có vật nối khay với mép), `too_large`, `not_rectangular`, `aspect_ratio`, `degenerate` |

`segment.threshold@1` có thêm tham số không bắt buộc `min_contrast`. Với Otsu/triangle, ngưỡng phải cách mức nền tối thiểu bằng giá trị này. Mức nền là trung bình của lớp phía nền mà Otsu tách ra, không phải trung vị, vì hàng có thể phủ quá nửa khay. Nhờ vậy khay rỗng không bị Otsu cắt đôi đám nhiễu và đếm nhiễu thành hàng. `count-tray` đặt giá trị này là 10.

Kết quả đo ngày 2026-12-02 trên ảnh khay **tổng hợp** 1200×900, 20 ảnh cho mỗi kịch bản, tổng cộng 11 kịch bản:
- **Các kịch bản:** khay xoay 10° kèm ánh sáng lệch; khay nghiêng phối cảnh; hàng chỉ sáng hơn khay 20–30 mức xám; khay chỉ chênh mặt bàn 15 mức; khay tối trên nền sáng; 60 con hàng; khay rỗng; khay chỉ có 2 con; khay góc bo bán kính 60 px; khay góc bo bán kính 120 px (rỗng và 30 con).
- **Độ chính xác:** 260/260 ảnh đếm đúng tuyệt đối. Test riêng cho khay xếp dày (hàng phủ quá 50% đáy khay) cũng đếm đúng.
- **Thời gian:** khi máy rảnh, cả pipeline mất khoảng 150–270 ms trên CPU, trong đó `quality.check` khoảng 17 ms và `tray.locate` khoảng 20–50 ms. Khi máy đang chạy nhiều việc khác, p95 dao động 210–620 ms. Cần đo lại trên phần cứng thật.
- Ảnh tổng hợp chưa thay được ảnh thật; xem bước T3 trong tài liệu thiết kế.

Giới hạn:
- Hàng chồng lên nhau nhiều vẫn bị đếm thiếu (xem phần counting ở trên).
- Hàng tối hơn khay cần override `flatten.objects: dark` và `threshold.invert: true`.
- Khay vuông xoay đúng 45° không xác định được cạnh nào là cạnh trên.

## Khay có ô định vị (T2)

Pipeline mẫu `count-pockets` dùng cùng các bước với `count-tray` (kiểm tra chất lượng, tìm và nắn khay, tách hàng sáng), nhưng bước cuối là `tray.pockets@1`. Bước này không đếm từng con hàng mà báo trạng thái của từng ô.

- **Khai báo lưới:** `rows`, `cols` và `area` = `[x0, y0, x1, y1]`, là mép ngoài của các ô ngoài cùng, tính bằng tỉ lệ trên ảnh khay **đã nắn thẳng**. Ảnh đó luôn nằm ngang, nên khai báo hàng/cột theo khay nhìn nằm ngang. Muốn xem ảnh này để đo `area`, gửi `return_images: ["image"]` với pipeline chỉ gồm các bước đến `tray`.
- **Vùng đo của ô:** `pocket_size` (mặc định 0.8) là phần lõi của mỗi ô được đo, để vách ngăn và hàng ở ô bên cạnh không lọt vào.
- **Trạng thái ô:** `fill` là tỉ lệ điểm foreground trong ô; `parts` là số đốm có diện tích ít nhất `min_part_area` của ô.
  - `empty`: `fill < min_fill` (mặc định 0.1).
  - `overfilled`: `parts > max_parts` (mặc định 1), hoặc `fill > max_fill` nếu có đặt.
  - `fragments`: có foreground nhưng không đốm nào đủ lớn, tức là hàng bị vỡ hoặc mảnh hàng của ô bên cạnh lấn qua vách. Không tính vào `count`; backend nên coi là cần kiểm tra lại.
  - `filled`: các trường hợp còn lại.
  - `min_fill` và `min_part_area` phải lớn hơn 0.
- **Kết quả:** mỗi ô là một object `kind="pocket"`, `label` là trạng thái, kèm `attributes.row`, `col`, `fill`, `parts`. Các ô xếp theo thứ tự từng hàng, toạ độ trả theo ảnh gốc. `count` là số ô `filled` cộng `overfilled`, tức là số ô có hàng chứ không phải số con hàng. Contract không đổi, vì `kind`, `label` và `attributes` vốn là kiểu mở.
- **Ngưỡng tách hàng:** `count-pockets` đặt `min_contrast` = 25, vì khi khay trống, vách giữa các ô sáng hơn đáy ô một chút và Otsu sẽ tách vách thành hàng.

Kết quả đo ngày 2026-12-03 trên ảnh khay 4×6 **tổng hợp**, trạng thái các ô ngẫu nhiên (trống, có hàng, hai con một ô):
- **Kịch bản:** 8 kịch bản, mỗi kịch bản 20 ảnh. Gồm: xoay ±10–14°, nghiêng phối cảnh đến 15%, hàng chỉ sáng hơn đáy 30 mức xám, nhiễu cao, khay tối trên nền sáng, ô sâu.
- **Độ chính xác:** 160/160 ảnh đúng trạng thái mọi ô.
- **Thời gian:** trung vị khoảng 205 ms, p95 khoảng 270 ms trên CPU.

Giới hạn:
- Lưới bám theo khung khay do `tray.locate` tìm. Nếu vành khay gần cùng màu với mặt bàn, engine bắt nhầm mép trong của vành và lưới lệch vài pixel. Với khay 4×6 trong test, phần lề của ô (`pocket_size` 0.8) vẫn đủ bù độ lệch này. Ô nhỏ hoặc vành rộng thì nên dùng `mode: fixed`, hoặc tăng tương phản giữa khay và nền.
- Khay phải đặt cùng một chiều so với camera. Xoay khay 180° thì hàng và cột bị đảo; khay gần vuông xoay 90° thì hàng và cột đổi chỗ.
- Con hàng nằm vắt qua vách được tính cho cả hai ô, mỗi ô một phần.

## Đếm linh kiện rời trên mặt bàn (`count-loose`)

Dùng cho đai ốc, vòng đệm, bu lông, ốc vít nằm rời trên mặt bàn trơn hoặc có vân nhẹ (gỗ, thép tấm), không có khay. Pipeline này chạy được cả khi vật sáng hơn nền, tối hơn nền, hay vừa có chỗ bóng vừa có bóng đổ như kim loại.

- **Thu nhỏ ảnh:** `image.resize@1` có tham số mới `max_side`, đưa cạnh dài về tối đa 800 px. Ảnh nhỏ hơn thì giữ nguyên, không phóng to. Nhờ vậy thời gian xử lý không phụ thuộc độ phân giải camera. Các ngưỡng diện tích (`min_area`) tính theo ảnh đã thu nhỏ.
- **Trừ nền:** `enhance.flatten_background@1` có giá trị mới `objects: any`. Nền được ước lượng bằng lọc trung vị, nên xoá được vật ở cả hai chiều sáng tối. Đầu ra là độ lệch của từng pixel so với nền, nên vật luôn hiện sáng. Lọc trung vị chỉ cần vật **mảnh hơn** kernel chứ không cần ngắn hơn, nên bu lông dài vẫn được giữ.
- **Đếm vùng liền:** dùng `count.contours@1`, không dùng `count.distance_peaks@1`. Tách theo đỉnh khoảng cách cắt một bu lông dài thành nhiều mảnh.

Giới hạn: hai vật chạm hoặc chồng lên nhau được đếm là một. Cần trải vật ra, hoặc dùng khay có ô (`count-pockets`).

Kết quả:
- **Ảnh tổng hợp** (mặt gỗ có vân, ánh sáng lệch, vật sáng, tối hoặc bóng lẫn lộn): đếm đúng 6/6 cảnh. `count-parts` trên cùng các cảnh đếm ra 8–34 vật thay vì 6.
- **7 ảnh chụp tự do lấy từ Wikimedia Commons:** số đếm khớp 4/7 ảnh, sai trung bình 1,1 vật, p95 69 ms. Tuy nhiên, khi vẽ khung kiểm tra từng vật thì chỉ 2/7 ảnh nhận đúng từng vật. Hai ảnh còn lại khớp tổng số do may: hai vật bị gộp làm một, rồi lại có mảnh nền bị đếm dư. Chấm theo từng vật (nhãn có `bbox`, IoU ≥ 0,5) cũng ra cùng kết luận: tìm đúng 21/34 vật, precision 0,66, recall 0,62, F1 0,64. `count-parts` khớp 0/7 ảnh, F1 0,02, p95 839 ms. Params được chỉnh trên chính 7 ảnh này nên con số vẫn còn lạc quan. Phải đo lại trên ảnh thật của nhà máy, với nhãn có `bbox` để benchmark chấm từng vật chứ không chỉ tổng số.

### Chụp ảnh để pipeline truyền thống đếm đúng

Thuật toán chỉ đếm đúng khi ảnh tách được vật khỏi nền. Ánh sáng và nền ảnh hưởng tới độ chính xác nhiều hơn params.

| Yếu tố | Nên làm | Vì sao |
|---|---|---|
| Camera | Cố định, chụp thẳng từ trên xuống, không zoom tự động | Kích thước vật ổn định thì `min_area` mới dùng được |
| Nền | Một màu, không vân, tương phản với vật (kim loại sáng → nền đen nhám) | Vân gỗ hoặc vết bẩn bị đếm thành vật |
| Đèn đếm số lượng | **Đèn nền (backlight)**: vật thành bóng đen trên nền trắng | Tương phản cao nhất, không bị phản chiếu kim loại |
| Đèn khi cần thấy bề mặt | **Đèn vòm tản sáng (dome)** | Kim loại cong, bóng không bị loá |
| Xếp vật | Không chồng, không chạm nhau; nhiều vật thì dùng khay có ô | Vật dính nhau bị đếm là một |
| Ánh sáng môi trường | Che chắn, không để nắng chiếu vào | Ánh sáng đổi theo giờ làm ngưỡng lệch |

Nếu không kiểm soát được những điều trên (ảnh chụp tay, nền thay đổi, vật chồng chất), cần dùng detector đã train (RF-DETR), xem mục [Train model RF-DETR](#train-model-rf-detr-apache-20).

## Đánh giá pipeline (M4)

So sánh các pipeline trên bộ ảnh có nhãn, đi qua cùng `ProcessingService` mà API dùng:

```powershell
./scripts/uv.ps1 run vision-benchmark --dataset data/trays --pipeline count-parts --pipeline binarize-otsu --output reports/trays.json
```

Thư mục dataset gồm các ảnh và một file `labels.json`:

```json
{"images": [
  {"file": "tray_001.png", "count": 12},
  {"file": "tray_002.png", "objects": [{"label": "part", "bbox": [10, 20, 30, 30]}]}
]}
```

- `count`: số vật thật trong ảnh. Nếu bỏ trống thì lấy số phần tử của `objects`.
- `bbox`: `[x, y, w, h]`, toạ độ pixel ảnh gốc. Có `bbox` thì báo cáo tính thêm precision/recall/F1 theo ngưỡng IoU (`--iou`, mặc định 0.5).
- Báo cáo gồm MAE, bias (âm là đếm thiếu), tỉ lệ đếm đúng chính xác, MAPE, latency p50/p95 và kết quả từng ảnh. Lần chạy đầu được làm nóng và không tính giờ.
- Ảnh lỗi được ghi lại kèm mã lỗi thay vì làm dừng cả lượt chạy. Pipeline không có bước đếm được ghi mã `NO_COUNT`.
- Có `--overrides '{"count": {"min_area": 300}}'` để thử nhanh params mà không phải sửa YAML.

### Nghiệm thu trên ảnh thật (T3)

Quy trình cho mỗi loại khay hoặc mã hàng:

1. **Thu ảnh:** chụp ít nhất 200 ảnh bằng camera và đèn thật. Bộ ảnh cần có khay đủ, thiếu 1, thừa 1, khay trống, qua nhiều ca và điều kiện sáng. Đặt tất cả vào một thư mục.
2. **Gắn nhãn nháp:** chạy lệnh dưới. Lệnh ghi `labels.draft.json` từ kết quả pipeline. Ảnh pipeline không xử lý được (ví dụ bị `IMAGE_QUALITY` từ chối) sẽ không có trong bản nháp và được liệt kê ra màn hình. Mặc định lệnh không ghi đè file đã có; muốn ghi đè thì thêm `--force`.

   ```powershell
   ./scripts/uv.ps1 run vision-prelabel --images data/trays --pipeline count-pockets
   ```

3. **Sửa nhãn:** người kiểm tra **đối chiếu từng dòng với ảnh** và sửa số đếm hoặc trạng thái ô. Ảnh bị bỏ qua thì tự thêm nhãn. Xong thì đổi tên file thành `labels.json`. Nếu bỏ qua bước này, benchmark chỉ đo pipeline với chính nó.
4. **Đo và chỉnh params:** `--grid` thử mọi tổ hợp giá trị (tối đa 256), chạy trên nền `--overrides`, rồi in dòng `best:` là tổ hợp tốt nhất. Lưu giá trị đã chốt thành một version mới của pipeline YAML.

   ```powershell
   ./scripts/uv.ps1 run vision-benchmark --dataset data/trays --pipeline count-pockets --grid '{"threshold": {"min_contrast": [15, 25, 35]}, "pockets": {"min_fill": [0.05, 0.1]}}' --output reports/trays.json
   ```

Nhãn cho khay có ô dùng `pockets`, ghi trạng thái từng ô theo từng hàng. Số đếm đúng được suy ra bằng số ô `filled` cộng `overfilled`. Không dùng `pockets` cùng lúc với `objects`.

```json
{"file": "tray_003.png", "pockets": [["filled", "empty", "filled"], ["overfilled", "filled", "fragments"]]}
```

Báo cáo có thêm hai phần:
- `pockets`: tỉ lệ ô đúng, tỉ lệ khay đúng mọi ô, và bảng nhầm lẫn (trạng thái thật → trạng thái engine báo). Lưới ô engine trả khác kích thước lưới trong nhãn thì ảnh đó bị ghi `POCKET_GRID_MISMATCH`.
- `acceptance`: kết luận PASS hoặc FAIL theo mục 6 của tài liệu thiết kế.
  - Ảnh bị `IMAGE_QUALITY` từ chối tính riêng thành tỉ lệ từ chối.
  - Mọi lỗi khác tính là sai, vì backend không nhận được kết quả dùng được.
  - Một ảnh chỉ tính là đúng khi số đếm đúng và mọi ô đúng.
  - Ngưỡng mặc định: ≥ 200 ảnh, ≥ 99.5% đúng tuyệt đối, ≤ 1% bị từ chối, p95 ≤ 300 ms. Đổi bằng `--min-images`, `--min-exact`, `--max-reject`, `--max-p95-ms`.
  - Cột `accept` trong bảng tóm tắt là tỉ lệ đúng dùng cho nghiệm thu. Số này khác `count.exact_accuracy` trong JSON: `exact_accuracy` chỉ xét số đếm trên các ảnh xử lý được.
  - `--strict` trả exit code 1 nếu không có lượt nào PASS, để dùng làm cổng kiểm tra trong CI. Tên step hoặc param sai trong `--overrides`/`--grid` bị báo lỗi ngay từ đầu (exit code 2), không đợi chạy từng ảnh.

## Thư viện xử lý (M1)

Lõi dùng được trực tiếp từ Python, không cần HTTP:

```python
from vision_processing.imaging import decode_image
from vision_processing.operations import default_registry

registry = default_registry()
frame = decode_image(open("tray.png", "rb").read()).frame
for name, params in [
    ("image.crop", {"x": 40, "y": 30, "width": 1200, "height": 800}),
    ("enhance.clahe", {}),
    ("segment.threshold", {"method": "otsu", "invert": True}),
]:
    frame = registry.get(name).execute({"image": frame}, params)["image"]

# Toạ độ trên frame cuối được đổi ngược về ảnh gốc:
frame.to_source_points([(10, 20)])
```

| Nhóm | Operation |
|---|---|
| transform | `image.crop`, `image.resize`, `image.rotate`, `image.perspective` |
| preprocess | `color.convert`, `filter.blur`, `filter.denoise`, `filter.sharpen`, `enhance.clahe`, `enhance.flatten_background` |
| segmentation | `segment.threshold`, `morph.apply` |
| counting (M3) | `count.contours`, `count.distance_peaks`, `count.area_estimate` (đọc slot `mask`, ghi slot `objects`) |

Chọn phương pháp đếm (đã kiểm chứng bằng ảnh tổng hợp trong `tests/algorithms/test_counting.py`):

| Tình huống | Phương pháp |
|---|---|
| Vật tách rời | `count.contours` |
| Vật tròn/lồi chạm nhau, chồng lấn ≤ ~7% đường kính | `count.distance_peaks` (`min_distance` ≈ bán kính vật / 2) |
| Cụm dính, chồng lấn nhiều, kích thước đều | `count.area_estimate` (nên đặt `unit_area`) |
| Ánh sáng không đều | thêm `enhance.flatten_background` trước threshold |

Kết quả (`counts`, `objects`) dùng toạ độ ảnh gốc; tham số diện tích/khoảng cách tính theo pixel của mask (sau crop/resize).

Mỗi operation khai báo params bằng Pydantic (`spec.params_model.model_json_schema()`), từ chối key lạ. Ảnh đầu vào: PNG/JPEG/BMP/TIFF, mặc định tối đa 50 MB và 50 MP (kiểm tra từ header trước khi decode); alpha bị bỏ, ảnh 16-bit chuyển về 8-bit (dữ liệu camera 12-bit lưu trong 16-bit sẽ tối), EXIF orientation được áp dụng nên toạ độ gốc là toạ độ của ảnh đã xoay đúng chiều. Kích thước ảnh đầu ra của resize/rotate/perspective cũng bị giới hạn 50 MP.

## Cấu hình

Đọc từ biến môi trường tiền tố `VP_` hoặc file `.env` ở thư mục project (không commit).

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `VP_HOST` | `127.0.0.1` | Địa chỉ lắng nghe |
| `VP_PORT` | `8000` | Cổng |
| `VP_LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` / `CRITICAL` |
| `VP_PIPELINES_DIR` | `config/pipelines` | Thư mục pipeline YAML (tính từ thư mục chạy) |
| `VP_MAX_IMAGE_BYTES` | `52428800` | Kích thước file ảnh tối đa |
| `VP_MAX_IMAGE_PIXELS` | `50000000` | Số pixel tối đa của ảnh đầu vào |
| `VP_MAX_CONCURRENT_JOBS` | `2` | Số request xử lý đồng thời; vượt quá trả 503 `BUSY` |
| `VP_PROCESSING_TIMEOUT_SECONDS` | `30` | Thời gian tối đa, kiểm tra giữa các step (504 `TIMEOUT`) |
| `VP_ALLOW_INLINE_PIPELINES` | `true` | Cho phép gửi pipeline inline; nên tắt khi chạy production |
| `VP_MODELS_DIR` | `config/models` | Thư mục chứa model spec YAML và file `.onnx` |
| `VP_ONNX_PROVIDERS` | `["CPUExecutionProvider"]` | Thứ tự ưu tiên provider của ONNX Runtime (JSON) |
| `VP_LOG_FORMAT` | `json` | `json` (thu thập log) hoặc `text` (đọc trên terminal) |

## Lỗi

Mọi lỗi trả về `application/problem+json` (RFC 7807) có `code` ổn định và `request_id`. Lỗi 5xx chỉ trả thông điệp chung; nội dung chi tiết nằm trong log, tra theo `request_id`. Header `X-Request-ID` có trên mọi response; `X-Correlation-ID` được giữ nguyên nếu hợp lệ (`[A-Za-z0-9._:-]{1,128}`), nếu không sẽ thay bằng request id.

| code | HTTP |
|---|---|
| `REQUEST_INVALID`, `IMAGE_INVALID`, `IMAGE_QUALITY`, `TRAY_NOT_FOUND` | 422 |
| `IMAGE_TOO_LARGE` | 413 |
| `NOT_FOUND` | 404 |
| `OPERATION_FAILED`, `CONFIGURATION_INVALID`, `INTERNAL_ERROR` | 500 |
| `MODEL_UNAVAILABLE`, `BUSY` | 503 |
| `TIMEOUT` | 504 |
| `HTTP_<status>` | lỗi routing (404, 405…) |
