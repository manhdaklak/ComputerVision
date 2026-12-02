# MVisionAIPlatform.VisionProcessing — Audit, Kiến trúc, Quyết định, Roadmap

> Trạng thái: **M0–M6 đã implement** (2026-12-02). Phần Audit/Kiến trúc/Quyết định bên dưới giữ nguyên như lúc lập kế hoạch (2026-11-30); trạng thái thực tế và các điểm khác kế hoạch ghi ở từng milestone trong Roadmap.

---

## PHASE 1 — AUDIT

### 1.1. Trạng thái source code

| Hạng mục | Thực tế đã kiểm tra |
|---|---|
| Source Python | **Không có.** Thư mục `ComputerVision` trống, không phải git repo. Dự án là greenfield. |
| Python trên máy dev | 3.14.7 (mặc định), CPython 3.11.16 (Astral), 3.8 32-bit. **Chưa có 3.13.** |
| Package manager | Không có `uv`. Chỉ có `pip` đi kèm Python. |
| GPU | `nvidia-smi` không có → **không có GPU NVIDIA**. Inference trên máy dev sẽ chạy CPU. |

Vì không có code nên các mục "giữ lại / cần điều chỉnh" không áp dụng. Phần còn lại của Phase 1 là đánh giá tiền đề kỹ thuật.

### 1.2. Tương thích Python 3.13 (kiểm tra trên PyPI ngày 2026-11-30, wheel Windows x64)

| Thư viện | Bản mới nhất | 3.13 | Ghi chú |
|---|---|---|---|
| numpy | 2.5.5 | ✅ | |
| opencv-python-headless | 5.1.0.95 | ✅ | Wheel `cp37-abi3` dùng được mọi Python ≥ 3.7. **Đây là major 5.x**: chưa xác minh khác biệt API so với 4.x → pin version và để test suite bắt lỗi. |
| onnxruntime / -gpu / -directml | 1.32.0 / 1.32.0 / 1.24.4 | ✅ | |
| openvino | 2026.5.0 | ✅ | |
| torch | 2.15.0 | ✅ | Chỉ cần cho training, không cần trong engine. |
| ultralytics | 8.4.223 | ✅ | **License AGPL-3.0**, xem rủi ro R3. |
| scikit-image, scikit-learn, scipy | 0.26 / 1.9.1 / 1.18.1 | ✅ | |
| fastapi, pydantic, uvicorn, pillow | | ✅ | |
| anomalib | 2.7.1 | ✅ | Giai đoạn mở rộng. |
| rapidocr-onnxruntime | 1.4.4 | ❌ | `requires_python <3.13`. Thay bằng `rapidocr` 3.10 (py3-none-any). OCR chưa thuộc MVP. |

**Kết luận:** Python 3.13 dùng được cho toàn bộ stack MVP. Không cần đổi version. Chỉ cần cài thêm 3.13 trên máy dev.

---

## PHASE 2 — KIẾN TRÚC ĐỀ XUẤT

### 2.1. Nguyên tắc

1. **Modular monolith, một process.** Một package Python, một service FastAPI. Không queue, không worker phân tán ở MVP.
2. **Thư viện trước, API sau.** Lõi xử lý (`operations`, `pipeline`, `runtime`) chạy được không cần HTTP. API chỉ là lớp mỏng. Nhờ vậy test thuật toán không cần server, và CLI benchmark dùng chung lõi.
3. **Một abstraction xử lý duy nhất: `Operation`.** Xem phản biện ở 2.3.
4. **Engine chỉ trả kết quả kỹ thuật.** Pass/fail nghiệp vụ thuộc C#.
5. **Runtime không phụ thuộc framework training.** Engine chỉ chạy ONNX. Training (PyTorch/Ultralytics/anomalib) nằm ngoài engine và export ONNX.

### 2.2. Module và phụ thuộc

```mermaid
graph TD
    API["api/ (FastAPI, schemas, error mapping)"] --> PIPE["pipeline/ (definition, runner, context)"]
    API --> RES["results.py (contract)"]
    EVAL["evaluation/ (metrics, benchmark CLI)"] --> PIPE
    PIPE --> OPS["operations/ (preprocess, segment, count, detect, defect)"]
    OPS --> IMG["imaging/ (ImageFrame, decode, geometry)"]
    OPS --> RT["runtime/ (ModelSpec, OnnxModel, ModelStore)"]
    OPS --> RES
    PIPE --> RES
    RT --> CORE["errors.py, settings.py, logging.py"]
    IMG --> CORE
```

Quy tắc phụ thuộc: chỉ đi xuống. `operations` không import `api` hay `pipeline`. Các operation không import lẫn nhau, chỉ dùng chung `imaging` và `runtime`.

### 2.3. Capability và Algorithm: phản biện

Prompt đề xuất hai tầng: **Capability** (Counting) → **Algorithm** (contour, blob, AI…). Nếu làm thành hai cây class, mỗi algorithm phải implement interface của capability, còn capability phải có lớp chọn algorithm. Đây là hai abstraction cho cùng một việc: nhận dữ liệu, trả dữ liệu.

**Đề xuất:** chỉ có `Operation`. Capability chỉ là **metadata** (`category="counting"`).

```python
class Operation(Protocol):
    name: ClassVar[str]          # "count.contour"
    version: ClassVar[str]       # "1"
    category: ClassVar[str]      # "counting"
    Params: ClassVar[type[BaseModel]]   # pydantic, có validate và JSON Schema
    inputs: ClassVar[tuple[str, ...]]   # tên slot cần đọc, ví dụ ("image",)
    outputs: ClassVar[tuple[str, ...]]  # tên slot sẽ ghi, ví dụ ("objects", "count")

    def run(self, ctx: StepContext, params: BaseModel) -> dict[str, Any]: ...
```

- **Registry:** một dict `{"count.contour@1": CountContour}` được đăng ký bằng decorator. Không dùng entry-point hay plugin loader.
- **Chọn algorithm:** pipeline ghi rõ tên operation. Không tự động chọn. Tự động chọn chỉ có ý nghĩa khi đã có dữ liệu benchmark.
- **Params bằng Pydantic** cho cùng lúc validation, giá trị mặc định và JSON Schema (`GET /v1/operations`). Phía C# hoặc UI sau này đọc schema để render form.
- Preprocessing cũng là `Operation`, cùng cơ chế, nên không cần tầng riêng.

### 2.4. Pipeline

- **Tuyến tính, có slot đặt tên** (blackboard). Mỗi step đọc và ghi slot theo tên, ví dụ `image`, `mask`, `objects`. Cách này đủ cho các luồng trong prompt mà không cần DAG.
- Pipeline định nghĩa bằng YAML (lưu trong `pipelines/`) hoặc gửi inline trong request.
- **Validate lúc load:** operation tồn tại, params hợp lệ, slot đầu vào đã được step trước ghi.
- Runner ghi thời gian từng step, bắt lỗi rồi gói lại kèm tên step.
- **Chưa làm:** DAG, rẽ nhánh có điều kiện, chạy song song step, visual builder.

```yaml
id: tray-count-contour
version: 1
steps:
  - op: image.crop        { x: 40, y: 30, width: 1200, height: 800 }
  - op: image.clahe       { clip_limit: 2.0 }
  - op: segment.threshold { method: otsu, invert: true }
  - op: morph.open        { kernel: 5 }
  - op: count.watershed   { min_area: 150, max_area: 5000 }
```

### 2.5. Hệ tọa độ: điểm dễ sai

Mọi tọa độ (bbox, polygon, measurement) trong response đều ở **hệ tọa độ ảnh gốc**. Mỗi operation hình học (crop, resize, rotate, perspective) ghi ma trận 3×3 vào context. Khi trả kết quả, runner nhân ngược để đưa tọa độ về ảnh gốc (`cv2.perspectiveTransform`). Phía C# không phải biết pipeline đã crop hay resize.

### 2.6. AI / Model runtime

- `ModelSpec` (YAML) gồm: `id`, `version`, `path`, `sha256`, `task` (detect/classify/segment/anomaly), `input_size`, `labels`, `preprocess` (normalize, letterbox), `providers`.
- `OnnxModel`: load session, chọn provider theo cấu hình (CPU → DirectML/CUDA/OpenVINO nếu có), kiểm tra sha256 và shape I/O khi load.
- `ModelStore`: cache session theo `id@version`, load lazy. Store thuộc app state, không phải biến global.
- Phần decode output (ví dụ YOLO → boxes + NMS) nằm trong operation tương ứng, test được với tensor giả.
- **Chưa làm:** model registry service, upload model qua API, A/B, TensorRT, hot-reload.

### 2.7. Execution

- **Sync request/response.** CPU-bound work chạy trong threadpool (OpenCV và ONNX Runtime nhả GIL).
- Giới hạn đồng thời bằng semaphore (`MAX_CONCURRENT_JOBS`). Vượt giới hạn thì trả 503 kèm `Retry-After`.
- Timeout: kiểm tra deadline giữa các step. Không kill được thread đang chạy, đây là giới hạn được chấp nhận.
- Job async, queue, cancellation: chỉ làm khi có batch hoặc video (giai đoạn mở rộng).

### 2.8. API và contract (sẵn sàng cho C# .NET 10)

| Endpoint | Mục đích |
|---|---|
| `GET /health/live`, `GET /health/ready` | Liveness; readiness (đã load config, model bắt buộc). |
| `GET /v1/operations` | Danh sách operation kèm JSON Schema params. |
| `GET /v1/pipelines`, `GET /v1/pipelines/{id}` | Pipeline có sẵn. |
| `POST /v1/process` | Multipart: `image` (file) + `request` (JSON). |

Lý do chọn **multipart** thay vì base64: base64 tốn thêm khoảng 33% dung lượng, còn .NET có sẵn `MultipartFormDataContent`.

**Request**

```json
{
  "pipeline_id": "tray-count-contour",
  "pipeline": null,
  "overrides": { "4": { "min_area": 200 } },
  "options": { "include_masks": false, "include_debug_images": false }
}
```

**Response**: các collection có kiểu rõ ràng, không dùng `data: any`.

```json
{
  "request_id": "…", "correlation_id": "…",
  "status": "succeeded",
  "image": { "width": 1920, "height": 1080, "channels": 3 },
  "pipeline": { "id": "tray-count-contour", "version": 1 },
  "objects": [
    { "id": 1, "kind": "object", "label": "screw", "confidence": 0.93,
      "bbox": { "x": 10, "y": 20, "width": 30, "height": 30 },
      "polygon": null, "mask_rle": null, "area_px": 640.0, "attributes": {} }
  ],
  "counts": [ { "label": "screw", "value": 42, "method": "count.watershed@1" } ],
  "classifications": [],
  "measurements": [ { "name": "diameter", "value": 12.1, "unit": "mm", "object_id": 1 } ],
  "metrics": { "anomaly_score": null },
  "steps": [ { "index": 0, "op": "image.crop@1", "duration_ms": 0.4, "model": null } ],
  "timing": { "total_ms": 35.2 },
  "warnings": []
}
```

- Defect và anomaly region đều là `objects` với `kind: "defect" | "anomaly"`, nên chỉ cần một kiểu region.
- **Lỗi:** RFC 7807 `application/problem+json` (ASP.NET Core có sẵn `ProblemDetails`), kèm `code` ổn định, ví dụ `IMAGE_DECODE_FAILED` hay `PIPELINE_INVALID`, và `request_id`.
- Phiên bản API nằm trong path `/v1`.

| Loại lỗi | HTTP | code ví dụ |
|---|---|---|
| Input validation | 422 | `REQUEST_INVALID` |
| Ảnh không đọc được / quá lớn | 422 / 413 | `IMAGE_DECODE_FAILED`, `IMAGE_TOO_LARGE` |
| Pipeline/params sai | 422 | `PIPELINE_INVALID` |
| Lỗi thuật toán khi chạy | 500 | `OPERATION_FAILED` (kèm tên step) |
| Model không load được | 503 | `MODEL_UNAVAILABLE` |
| Quá tải / timeout | 503 / 504 | `BUSY`, `TIMEOUT` |
| Cấu hình app sai | fail lúc startup | — |
| Không lường trước | 500 | `INTERNAL_ERROR` (không lộ stack trace) |

### 2.9. Cross-cutting

- **Config:** `pydantic-settings` (env + `.env` cho dev). Pipeline và model là file YAML trong thư mục cấu hình. Không hard-code đường dẫn.
- **Logging:** stdlib `logging` + JSON formatter. `request_id` và `correlation_id` (header `X-Correlation-ID`) truyền qua `contextvars`. Mỗi step log op, version, model, duration. **Không log dữ liệu ảnh.**
- **Bảo mật input:** giới hạn kích thước file và số pixel (chống decompression bomb), whitelist định dạng, không nhận đường dẫn file từ request. Engine chạy trong mạng nội bộ sau C# API.

### 2.10. Cấu trúc thư mục (mục tiêu cuối MVP, khoảng 30 file code)

```
MVisionAIPlatform.VisionProcessing/
├─ pyproject.toml · uv.lock · .python-version
├─ config/  pipelines/*.yaml · models/*.yaml
├─ src/vision_processing/
│  ├─ settings.py · logging.py · errors.py · results.py
│  ├─ imaging/     frame.py · decode.py · geometry.py
│  ├─ operations/  registry.py · preprocess.py · segment.py · counting.py · detection.py · defect.py
│  ├─ pipeline/    definition.py · runner.py · context.py
│  ├─ runtime/     model_spec.py · onnx_model.py · store.py
│  ├─ evaluation/  metrics.py · benchmark.py (CLI)
│  └─ api/         app.py · routes.py · schemas.py · errors.py · middleware.py
└─ tests/  unit/ · algorithms/ · integration/ · api/ · data/ · synthetic.py
```

---

## Phân tích bài toán Counting (MVP 2)

| Phương pháp | Hợp khi | Hỏng khi | Chi phí |
|---|---|---|---|
| Threshold + contour / connected components | Nền đồng nhất, backlight, vật tách rời | Vật chạm nhau, ánh sáng không đều, màu giống nền | Rất thấp, không cần dữ liệu |
| Distance transform + watershed | Vật lồi, tròn, chạm nhau | Chồng lấp nhiều, hình dạng phức tạp; nhạy tham số | Thấp |
| Ước lượng theo diện tích (tổng diện tích / diện tích đơn vị) | Vật đồng kích thước, cụm dính nhau | Chồng lớp theo chiều sâu, kích thước biến thiên | Rất thấp; tốt để **kiểm tra chéo** |
| Template matching (NCC) | Vật giống hệt, cùng hướng | Xoay, đổi tỉ lệ, đổi ánh sáng | Thấp |
| **Slot occupancy trong khay** | Khay có ô cố định | Khay không định vị được | Thấp; thường **chính xác nhất** cho khay |
| Hough circles | Vật tròn | Vật không tròn | Thấp |
| DL detection (YOLO-family → ONNX) | Nền phức tạp, ánh sáng thay đổi, nhiều loại | Vật nhỏ, dày đặc, chồng lấp (NMS nuốt bớt); cần vài trăm ảnh gán nhãn | Trung bình; CPU vài chục đến vài trăm ms |
| Instance segmentation | Chồng lấp, cần mask | Như trên, dữ liệu gán nhãn đắt hơn | Cao |
| Density / point counting | Hàng trăm vật nhỏ chồng chéo | Cần dữ liệu và kỹ năng training riêng | Cao, **hoãn** |

**Nhận định thực tế:** trong công nghiệp, thiết kế chiếu sáng và gá đặt (backlight, dome light, khay định vị) thường tăng độ chính xác nhiều hơn đổi thuật toán. Engine cần cho phép thử nhiều phương pháp trên cùng bộ ảnh (evaluation CLI) để chọn dựa trên số liệu.

**MVP chọn:** contour/CC, watershed, area estimate, slot occupancy (nếu có khay), detection-based counting với model ONNX. Bổ sung tiling cho vật nhỏ khi có dữ liệu chứng minh cần.

## Phân tích Defect Detection (MVP 3)

| Hướng | Dữ liệu cần | MVP? |
|---|---|---|
| Rule-based trên ROI (diện tích blob, màu, có/không có chi tiết) | Không | ✅ |
| Golden template: căn chỉnh (ECC hoặc feature + homography) → absdiff → threshold → blob | 1 ảnh chuẩn | ✅ |
| Anomaly detection (PatchCore/PaDiM qua anomalib → ONNX) | Chỉ ảnh **tốt** | Mở rộng (rất đáng làm) |
| Supervised DL defect (detect/segment) | Ảnh lỗi đã gán nhãn | Khi có dữ liệu |

---

## Phân loại phạm vi

| MVP | Giai đoạn mở rộng | Chưa cần |
|---|---|---|
| Image input (upload), validate, metadata | Batch images, video file | Visual workflow builder |
| Preprocessing: crop/ROI, resize, rotate, perspective, color, blur/denoise, CLAHE, threshold, morphology | USB camera, RTSP, job async + cancellation | DAG, conditional branching |
| Counting traditional + area estimate | Anomaly detection (ONNX) | Distributed queue, worker cluster |
| Detection + counting qua ONNX | Classification, segmentation model | Plugin system, model registry service |
| Defect: rule-based + golden template | Measurement có calibration (mm) | Tracking, auto algorithm selection |
| Pipeline YAML tuyến tính | OCR (`rapidocr`) | Training trong engine |
| Contract, ProblemDetails, logging | Docker image | Lưu ảnh/kết quả, auth, multi-tenant |
| Evaluation CLI (count MAE, P/R, IoU) | Debug visualization images | TensorRT, tối ưu GPU chuyên biệt |

---

## Rủi ro kỹ thuật

| # | Rủi ro | Mức | Giảm thiểu |
|---|---|---|---|
| R1 | **Chưa có ảnh thật của bài toán cụ thể.** Thiếu ảnh thì không chọn được thuật toán hay đánh giá độ chính xác. | Cao | Chọn một use case pilot, thu 50–200 ảnh có ground truth trước M3. Trong lúc đó dùng ảnh tổng hợp. |
| R2 | Phần cứng thu ảnh (camera, ánh sáng, gá) chưa xác định | Cao | Ghi điều kiện thu ảnh vào dataset. Ưu tiên kiểm soát ánh sáng. |
| R3 | **Ultralytics YOLO là AGPL-3.0** (cả code lẫn weights). Dùng trong sản phẩm thương mại đóng cần Enterprise License. | Cao (pháp lý) | Quyết định sớm: mua license, hoặc dùng model Apache-2.0/MIT (ví dụ YOLOX, RT-DETR bản Apache). Engine chỉ phụ thuộc ONNX nên đổi model không ảnh hưởng kiến trúc. **Cần xác minh lại điều khoản license ở thời điểm quyết định.** |
| R4 | Máy dev không có GPU NVIDIA | Trung bình | Thiết kế CPU-first. Đo latency thật. Hỗ trợ DirectML/OpenVINO qua provider config. |
| R5 | OpenCV 5.x mới đổi major | Trung bình | Pin version. Test thuật toán bắt regression. Có thể pin 4.x nếu gặp lỗi. |
| R6 | Ảnh lớn gây tốn RAM, CPU-bound gây nghẽn | Trung bình | Giới hạn pixel, semaphore, threadpool. |
| R7 | Timeout không ngắt được thread đang chạy | Thấp | Check deadline giữa các step. Chuyển sang process pool khi cần. |
| R8 | Contract đổi khi C# bắt đầu tích hợp | Trung bình | Version `/v1`, chỉ thêm field (additive), có test snapshot cho schema. |

---

## PHASE 3 — QUYẾT ĐỊNH CẦN CHỐT

| # | Quyết định | Đề xuất |
|---|---|---|
| D1 | Python | **3.13** (`>=3.13,<3.14`). Cài thêm 3.13 trên máy dev. |
| D2 | Quản lý môi trường | **uv** (lockfile, nhanh, cài được Python 3.13). Đây là tool mới trên máy. |
| D3 | Thư viện ảnh | **OpenCV headless + NumPy**. Không thêm scikit-image cho đến khi cần. |
| D4 | API | **FastAPI + Pydantic v2**, multipart, ProblemDetails, `/v1`. |
| D5 | Abstraction | **Chỉ `Operation` + registry dict**. Capability là metadata, không có tầng Capability riêng. |
| D6 | Workflow | **Pipeline tuyến tính, slot đặt tên, định nghĩa YAML.** |
| D7 | AI runtime | **Chỉ ONNX Runtime** trong engine. Training ở repo hoặc thư mục riêng. |
| D8 | Model detection | Cần quyết định license (R3): Ultralytics + license, hay model Apache. |
| D9 | Execution | **Sync + threadpool + semaphore.** Không queue ở MVP. |
| D10 | Tọa độ | **Luôn ở hệ ảnh gốc.** |
| D11 | Test | pytest. Ảnh tổng hợp sinh bằng code (ground truth chính xác) + bộ ảnh thật nhỏ. Assert theo kết quả (count đúng, IoU ≥ ngưỡng), không chỉ "chạy không lỗi". |
| D12 | Vị trí và tên | Thư mục `MVisionAIPlatform.VisionProcessing/` trong repo này, package `vision_processing`, src layout. Khởi tạo git. |
| D13 | Use case pilot | Cần bạn chọn: vật gì, có khay không, ảnh mẫu ở đâu. |

### Quyết định đã chốt (2026-11-30)

- **CPU-first.** Máy dev không có GPU: phát triển và test trên CPU (`onnxruntime` CPU). GPU sẽ test sau trên môi trường khác, bằng cách đổi provider trong config hoặc cài extra `onnxruntime-gpu`/`openvino`, không đổi code.
- **Môi trường nằm trong project.** `uv`, Python 3.13, cache và `.venv` đều nằm trong thư mục project (`.tools/`, `.venv/`). Cấu hình qua `uv.toml` và `.env`, không cài vào hệ thống. Script `scripts/bootstrap.ps1` dựng lại môi trường từ đầu.
- **Tận dụng open-source** (license đã kiểm tra trên PyPI ngày 2026-11-30). Mỗi thư viện chỉ thêm vào ở milestone thực sự cần:

| Nhu cầu | Thư viện | License | Milestone |
|---|---|---|---|
| Xử lý ảnh truyền thống | `opencv-python-headless` | Apache-2.0 | M1 |
| API, validation, config | `fastapi`, `pydantic`, `pydantic-settings`, `python-multipart` | MIT / Apache-2.0 | M0–M2 |
| Detections, NMS, tiling (`InferenceSlicer`), metrics (mAP), zone counting, vẽ kết quả | `supervision` | MIT | M4–M5 |
| Inference | `onnxruntime` | MIT | M5 |
| Train detection model (ngoài engine) | **`rfdetr`** (mặc định) | Apache-2.0 | M5 |
| | `ultralytics` (chỉ khi mua license) | AGPL-3.0 | — |
| Anomaly detection (train ngoài engine, export ONNX) | `anomalib` | Apache-2.0 | Sau MVP |
| Tracking | `trackers` / ByteTrack trong `supervision` | Apache-2.0 / MIT | Sau MVP |
| OCR | `rapidocr` | Apache-2.0 | Sau MVP |

Không dùng `sahi` vì `supervision.InferenceSlicer` đã có tiling. Không dùng `structlog` vì stdlib `logging` + JSON formatter là đủ. `supervision` kéo theo `matplotlib`, `scipy`, `av`; chấp nhận được, nhưng chỉ thêm từ M4. Tốc độ CPU của RF-DETR so với YOLO **chưa đo**, sẽ benchmark ở M5.

---

## PHASE 4 — ROADMAP

Mỗi milestone kết thúc khi test pass và có báo cáo. Làm tuần tự từng milestone.

### M0 — Project foundation
- **Scope:** `pyproject.toml` (uv), src layout, ruff, pytest, `settings.py`, `logging.py` (JSON + request id), `errors.py`, FastAPI app với `/health/*`.
- **Deps:** fastapi, uvicorn, pydantic, pydantic-settings, numpy, opencv-python-headless. Dev: pytest, httpx, ruff.
- **Tests:** settings load từ env; health trả 200; error handler trả ProblemDetails đúng format.
- **Acceptance:** `uv run pytest` xanh, `uv run ruff check` sạch, server chạy được.

### M1 — Image foundation (MVP 1)
- **Scope:** `imaging/` (decode từ bytes, giới hạn size/pixel, `ImageFrame` + metadata, ma trận transform). Operations: crop/ROI, resize, rotate, perspective, color convert, blur, denoise, sharpen, CLAHE, threshold (global/Otsu/adaptive), morphology. Registry + Params pydantic.
- **Tests:** decode ảnh hợp lệ/hỏng/quá lớn; mỗi op kiểm tra kích thước output và giá trị pixel trên ảnh tổng hợp; round-trip ma trận tọa độ (crop + resize + rotate → map ngược sai số < 1px).
- **Acceptance:** dùng các op từ Python được, không cần API.
- **Trạng thái (2026-11-30):** đã làm xong, 119 test pass. Có các điểm khác so với kế hoạch:
  - Thêm `pillow`, chỉ dùng để đọc header (định dạng, kích thước) và chặn ảnh quá lớn trước khi decode. Phần decode vẫn do OpenCV làm.
  - ROI hiện chính là `image.crop`. Kiểu "xử lý trong ROI nhưng giữ nguyên ảnh đầy đủ" thuộc phạm vi pipeline (M2).
  - `background removal` và `flat-field` (khử chiếu sáng không đều) chuyển sang M3, làm cùng counting. `image calibration` (pixel → mm) để dành cho measurement, sau MVP.
  - Mỗi ImageFrame mang theo ma trận 3×3 từ ảnh gốc, nên M2 không cần context riêng để theo dõi toạ độ.
  - Sau review: giới hạn kích thước ảnh đầu ra (resize/rotate/perspective, mặc định 50 MP); params từ chối NaN/inf; nearest resize dùng `INTER_NEAREST_EXACT` để khớp toạ độ; transform của frame được copy và đặt read-only; blur/sharpen/morph chỉ nhận gray/BGR.
- **Việc M2 phải làm (từ review M1):**
  - Pipeline lưu **version cố định** của operation (`registry.get()` mặc định lấy bản mới nhất, nên không tái lập được kết quả).
  - Thêm **kiểu port** tối thiểu (`image`, `mask`…) để validate cách nối các step trước khi chạy; `execute` kiểm tra output trả đúng key đã khai báo.
  - Truyền giới hạn pixel từ `Settings` vào context, thay cho hằng `MAX_OUTPUT_PIXELS`.
  - Contract ghi rõ: toạ độ gốc là toạ độ **sau khi áp EXIF orientation**.

### M2 — Pipeline + API contract (MVP 4, 5, 6 phần nền)
- **Scope:** `pipeline/` (load YAML/inline, validate slot, runner, timing, deadline), `results.py`, `POST /v1/process`, `GET /v1/operations`, `GET /v1/pipelines`, middleware correlation id, semaphore.
- **Tests:** pipeline thiếu slot bị từ chối lúc load; lỗi giữa chừng trả đúng code và tên step; API test end-to-end với ảnh tổng hợp; snapshot JSON Schema của response.
- **Acceptance:** gọi được bằng curl/Swagger với pipeline preprocessing. Có file OpenAPI để C# dùng sinh client.
- **Trạng thái (2026-12-01):** đã làm xong, 195 test pass. Có các điểm khác so với kế hoạch:
  - Contract nằm ở `contracts.py` (thay cho `results.py`), dùng chung cho service và API. Response hiện chỉ gồm những gì M2 tạo ra (thông tin ảnh, các step, timing, ảnh trả về). Các mục `objects`, `counts`, `measurements` sẽ được thêm dần theo kiểu additive từ M3.
  - Port có kiểu (`PortKind.IMAGE`). Pipeline được compile và validate trước khi decode ảnh. Catalog YAML bắt buộc ghim version operation; file sai thì server không khởi động.
  - Upload bị giới hạn theo `Content-Length` (413/411) trước khi FastAPI nhận body.
  - Concurrency dùng semaphore không xếp hàng: vượt giới hạn trả 503 kèm `Retry-After`. Giới hạn này tính theo từng process, nên nhiều worker uvicorn sẽ nhân lên.
  - OpenAPI được bổ sung thêm `ProcessRequest` (part JSON trong form), `ProblemDetails`, và `operationId` đặt tay (`process`, `listOperations`…). Bản contract được commit ở `MVisionAIPlatform.VisionProcessing/contracts/openapi.json` (sinh lại bằng `vision-openapi`, có test chống lệch), xuất theo OpenAPI 3.0.3. Đã thử NSwag 14.8 + .NET 10 ngày 2026-12-02: build sạch, gọi engine thật thành công. Kiota chưa thử.
  - Giới hạn pixel của ảnh đầu ra trong transform lấy từ `ExecutionContext.max_output_pixels`, do service điền từ `VP_MAX_IMAGE_PIXELS` (sửa 2026-12-02).
  - Có `VP_ALLOW_INLINE_PIPELINES` để tắt pipeline inline khi chạy production.

### M3 — Counting traditional (MVP 2, phần 1)
- **Scope:** `count.contour`, `count.components`, `count.watershed`, `count.area_estimate`, `count.slots` (nếu use case có khay). Lọc theo area, circularity, aspect.
- **Tests:** ảnh tổng hợp có N vật: tách rời, chạm nhau, nền gradient, nhiễu. Assert count chính xác theo từng kịch bản và ghi rõ kịch bản nào phương pháp **được phép sai**. Thêm ảnh thật nếu đã có.
- **Acceptance:** bảng kết quả từng phương pháp × kịch bản.
- **Trạng thái (2026-12-01):** đã làm xong (commit `18b835f`), sau đó sửa theo review (`b4052a0`). So với kế hoạch:
  - Làm `count.contours`, `count.distance_peaks` (thay cho `count.watershed`) và `count.area_estimate`. Bỏ `count.components` vì blob giờ chính là connected component, nên `count.contours` đã đếm theo component. Hoãn `count.slots` tới khi có use case khay thật.
  - `distance_peaks` dùng hạt giống là đỉnh của distance map; pixel thuộc về hạt giống gần nhất; hai mảnh được gộp khi "cổ" giữa chúng không đủ sâu (`separation`).
  - Đã kiểm chứng đúng trên: elip xoay, chữ nhật xoay, vòng đệm, chữ C, chữ L, vật nằm trong lỗ, chuỗi đĩa chạm nhau.
  - Giới hạn: cụm chồng lấn nhiều (khoảng 20% đường kính trở lên) bị gộp thành 1; khi đó dùng `area_estimate`.
  - Thêm `enhance.flatten_background` (chuyển từ M1 sang).
  - Quy ước kết quả: bbox phủ trọn pixel, area là số pixel (không tính lỗ), toạ độ theo ảnh gốc.

### M4 — Evaluation CLI (MVP 6)
- **Scope:** `evaluation/metrics.py` (count MAE/accuracy, IoU, precision/recall/F1 theo IoU threshold), `benchmark.py`: chạy pipeline trên thư mục ảnh + nhãn JSON, xuất báo cáo, đo latency p50/p95.
- **Tests:** metric trên dữ liệu tính tay.
- **Acceptance:** so sánh được các pipeline counting trên cùng dataset bằng một lệnh.
- *Lý do đặt trước M5:* cần đo trước khi đưa AI vào để so sánh có căn cứ.
- **Trạng thái (2026-12-01):** đã làm xong (`c6bae31`, sửa sau review ở `19d13b3`). Chi tiết:
  - Có CLI `vision-benchmark` và dataset dạng `labels.json`.
  - Ảnh lỗi được tính là bỏ sót box, kèm chỉ số `coverage`.
  - Có warm-up không tính giờ trước khi đo latency.
  - Matching box là greedy theo IoU (đã ghi rõ trong docstring), có thể không tối ưu trong vài ca box chồng nhau. Chưa dùng `supervision` vì chưa cần mAP.

### M5 — Model runtime + Detection (MVP 2, phần 2)
- **Scope:** `runtime/` (ModelSpec, OnnxModel, ModelStore, provider selection, sha256), `detect.onnx` (letterbox, decode, NMS, map tọa độ), `count.from_objects`.
- **Deps:** onnxruntime.
- **Tests:** decode và NMS với tensor giả (xác định); model ONNX nhỏ sinh trong test để kiểm tra load và I/O; integration test với model thật đánh dấu `@pytest.mark.model`.
- **Acceptance:** chạy pipeline detection + counting và benchmark so với M3. Phụ thuộc D8.
- **Trạng thái (2026-12-01):** code xong (`7806218`); **chưa kiểm chứng với model thật**. Chi tiết:
  - Có `ExecutionContext` truyền `ModelStore` cho operation.
  - `detect.onnx` hỗ trợ output kiểu `yolo` và `detr`; dùng `objects.filter` (thay cho `count.from_objects`) để lọc theo nhãn.
  - `model_id` sai bị phát hiện ngay lúc compile pipeline.
  - Test dùng model ONNX sinh ra có output cố định; chưa có test `@pytest.mark.model` với model thật.
  - Chưa có tiling cho vật nhỏ (`supervision.InferenceSlicer`): chỉ thêm khi benchmark cho thấy cần.

### M6 — Basic defect detection (MVP 3)
- **Scope:** `defect.rules` (blob/color trong ROI), `defect.template_diff` (căn chỉnh ECC/ORB + homography, absdiff, threshold, blob → `objects[kind=defect]`).
- **Tests:** ảnh chuẩn + ảnh có lỗi tổng hợp (vết, thiếu chi tiết, lệch vị trí nhỏ); assert phát hiện đúng vùng (IoU) và không báo lỗi trên ảnh tốt đã dịch hoặc xoay nhẹ.
- **Trạng thái (2026-12-01):** đã làm xong (`c1358ab`). Chi tiết:
  - `defect.rules` kiểm tra độ phủ của từng vùng trên mask.
  - `defect.template_diff` căn chỉnh ảnh bằng ECC (chỉ xoay + dịch, chưa dùng homography), chuẩn hoá độ sáng rồi lấy hiệu so với ảnh chuẩn.
  - Ảnh chuẩn nằm trong `config/references`, tên file bị giới hạn trong thư mục này.
  - Engine không kết luận đạt/không đạt; quyết định đó thuộc phía C#.

### Kiểm thử trên Kaggle
Xem [kaggle-testing.md](kaggle-testing.md). Quy trình: clone từ Git, dựng môi trường bằng `scripts/bootstrap.sh`, chạy pytest, chạy `vision-benchmark`, rồi chuyển sang `onnxruntime-gpu`. **Chưa chạy thử trên Kaggle.**

### Sau MVP (theo nhu cầu thực tế)
Anomaly detection ONNX → batch/video + job async → camera/RTSP → classification/segmentation → measurement có calibration → OCR → Docker.
