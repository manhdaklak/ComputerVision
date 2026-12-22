# Tích hợp engine xử lý ảnh

Tài liệu cho người phát triển Web và người vận hành. Kế hoạch gốc và quyết định thiết kế: [../../../docs/backend-plan.md](../../../docs/backend-plan.md). Contract máy đọc được của API này: [../../contracts/openapi.json](../../contracts/openapi.json). Contract của engine (nguồn sự thật phía engine): `MVisionAIPlatform.VisionProcessing/contracts/openapi.json`.

## 1. Kiến trúc và luồng

```
Web (React) --HTTP /api/v1--> C# Api --HTTP /v1/process--> Engine Python (không trạng thái)
```

- Web chỉ gọi C#. C# chọn pipeline theo `profileId`, gọi engine, đổi kết quả đếm thành kết luận OK / NG / Retake. Engine không biết profile, mã hàng hay kết luận.
- Một ảnh: `POST /api/v1/inspections` gọi engine một lần. Batch: `POST /api/v1/inspections/batch` gọi engine một lần cho mỗi ảnh, các ảnh chạy đồng thời nhưng bị giới hạn bởi cổng đồng thời của client engine (mục 3).
- Mọi request mang `X-Correlation-ID`: dùng id Web gửi nếu khớp `^[A-Za-z0-9._:-]{1,128}$`, không thì C# sinh id mới (32 ký tự hex). Id này được trả lại ở header response, ở `correlationId` của body, gửi sang engine, và nằm trong log cả hai phía. `requestId` là id request của C#; `engineRequestId` là `request_id` do engine tự sinh.

## 2. Các endpoint cho Web

| Method | URL | Request | Response |
|---|---|---|---|
| `GET` | `/api/v1/inspection-profiles` | — | `[{ id, displayName, expectedCount }]` |
| `GET` | `/api/v1/inspection-limits` | — | `{ maxImageBytes, maxBatchImages, maxBatchBytes, acceptedFormats }` |
| `POST` | `/api/v1/inspections` | multipart: `profileId`, `image` (một file) | `InspectionResponse` |
| `POST` | `/api/v1/inspections/batch` | multipart: `profileId`, `images` (lặp lại field) | `BatchInspectionResponse` |
| `GET` | `/health/live` | — | `{ "status": "ok" }` |
| `GET` | `/health/ready` | — | 200 `{ "status": "ok" }` hoặc 503 ProblemDetails |

Định dạng ảnh nhận: JPEG, PNG, BMP, TIFF (C# kiểm phần mở rộng và content type; giải mã thật do engine). JSON dùng camelCase, các trường không có giá trị được ghi `null` (không bỏ trường). Toạ độ là pixel của ảnh gốc sau khi xoay theo EXIF; Web tự vẽ overlay từ `bbox`/`polygon`.

### 2.1. Kết quả một ảnh

Ví dụ thật (ảnh khay tổng hợp 30 chi tiết, profile `tray-screw-a`, đã rút `objects` còn một phần tử):

```json
{
  "requestId": "0HNQRH969V06O:00000001",
  "engineRequestId": "0b7187957aa040e2b890be3d8ce7236d",
  "correlationId": "line1-tray-000123",
  "profileId": "tray-screw-a",
  "pipeline": { "id": "count-tray", "version": 1 },
  "verdict": "OK",
  "verdictReason": "COUNT_MATCH",
  "expectedCount": 30,
  "actualCount": 30,
  "quality": null,
  "image": { "width": 1200, "height": 900 },
  "counts": [ { "slot": "objects", "label": "part", "value": 30, "method": "count.distance_peaks@1" } ],
  "objects": [
    { "id": 1, "slot": "objects", "label": "part", "kind": "object", "confidence": null,
      "bbox": { "x": 823.17, "y": 169.86, "width": 35.01, "height": 43.02 },
      "centroid": { "x": 840.21, "y": 190.9 }, "area": 1178.56, "polygon": null,
      "attributes": { "area_px": 1178, "circularity": 0.885, "aspect_ratio": 1.229 } }
  ],
  "images": [],
  "timing": { "engineTotalMs": 90.421, "engineDecodeMs": 9.864, "enginePipelineMs": 80.244, "totalMs": 2132.7405 }
}
```

| Trường | Quy tắc |
|---|---|
| `verdict` | `OK`, `NG`, `Retake`, hoặc `null` khi profile không có `expectedCount` |
| `verdictReason` | `COUNT_MATCH`, `COUNT_MISMATCH`, `IMAGE_QUALITY`, `TRAY_NOT_FOUND`; `null` khi `verdict` là `null` |
| `actualCount` | `counts[].value` của slot `CountSlot` trong profile (mặc định `objects`); `null` khi `Retake` |
| `confidence` | `null` khi phương pháp không có điểm tin cậy; C# không tự tính |
| `polygon` | Chỉ có khi profile bật `IncludePolygons` |
| `images` | Chỉ có khi profile khai báo `ReturnImageSlots` (PNG base64, dùng để xem kỹ thuật); luôn rỗng trong batch |
| `timing.totalMs` | Thời gian phía C# (gồm chờ cổng đồng thời và retry). Trong batch, mọi ảnh bắt đầu cùng lúc nên con số này gồm cả thời gian chờ tới lượt |

**Chụp lại (`Retake`)** trả **200**, không phải lỗi. Ví dụ thật với ảnh xám phẳng:

```json
{
  "requestId": "0HNQRH969V06P:00000001", "engineRequestId": "3e4a6ec8ed93440e9ff9ea82158168bc",
  "correlationId": "line1-tray-000124", "profileId": "tray-screw-a", "pipeline": null,
  "verdict": "Retake", "verdictReason": "IMAGE_QUALITY", "expectedCount": 30, "actualCount": null,
  "quality": { "failed": ["contrast_low"],
               "metrics": { "brightness": 120, "contrast": 0, "clipped_dark": 0, "clipped_bright": 0, "sharpness": 0 } },
  "image": null, "counts": [], "objects": [], "images": [],
  "timing": { "engineTotalMs": null, "engineDecodeMs": null, "enginePipelineMs": null, "totalMs": 9.5502 }
}
```

`quality` chỉ có với `IMAGE_QUALITY` (lấy từ `details` của engine). Với `TRAY_NOT_FOUND`, `quality` là `null`. Khi `Retake`, `pipeline`, `image` và `timing.engine*` là `null` vì engine không trả chúng.

### 2.2. Batch

Ví dụ thật (4 ảnh: OK, NG, ảnh xám → Retake, một file `.gif` bị từ chối; đã rút `result` còn các trường chính):

```json
{
  "correlationId": "e2e-batch-1",
  "profileId": "tray-screw-a",
  "summary": { "total": 4, "ok": 1, "ng": 1, "retake": 1, "failed": 1 },
  "items": [
    { "index": 0, "fileName": "tray.png",   "result": { "verdict": "OK",     "verdictReason": "COUNT_MATCH",    "expectedCount": 30, "actualCount": 30, "images": [] }, "problem": null },
    { "index": 1, "fileName": "tray27.png", "result": { "verdict": "NG",     "verdictReason": "COUNT_MISMATCH", "expectedCount": 30, "actualCount": 27, "images": [] }, "problem": null },
    { "index": 2, "fileName": "flat.png",   "result": { "verdict": "Retake", "verdictReason": "IMAGE_QUALITY",  "expectedCount": 30, "actualCount": null, "images": [] }, "problem": null },
    { "index": 3, "fileName": "fake.gif",   "result": null,
      "problem": { "code": "REQUEST_INVALID", "category": "validation", "retryable": false,
                   "title": "Unsupported image format. Accepted: JPEG, PNG, BMP, TIFF." } }
  ]
}
```

- Trả **200** khi đã xử lý xong mọi ảnh, kể cả có ảnh lỗi. `items` giữ đúng thứ tự file gửi lên (`index` bắt đầu từ 0).
- `summary.total` là số ảnh gửi lên. `ok`, `ng`, `retake` đếm theo `verdict`; `failed` đếm ảnh có `problem`. Ảnh có `verdict = null` (profile không có `expectedCount`) **chỉ được tính vào `total`**, nên `ok + ng + retake + failed` có thể nhỏ hơn `total`.
- Ảnh sai định dạng, rỗng, vượt `maxImageBytes`, hoặc engine lỗi trên ảnh đó trở thành `problem` của ảnh đó; các ảnh khác vẫn được xử lý. `problem.title` là câu cố định theo `code`, không chứa chi tiết của engine.
- Lỗi của cả request trả `ProblemDetails`: thiếu `profileId` hoặc không có ảnh (400), quá `maxBatchImages` (400 `REQUEST_INVALID`), tổng dung lượng quá `maxBatchBytes` (413 `BATCH_TOO_LARGE`), profile không tồn tại (404).
- Huỷ request (Web đóng kết nối) làm các ảnh chưa gọi engine không được gọi nữa.
- Batch lớn kéo dài request: 20 ảnh × 30 giây / 2 luồng có thể tới khoảng 300 giây. Web nên gửi batch nhỏ.

## 3. C# gọi engine

| Hạng mục | Cách làm |
|---|---|
| Endpoint | `POST /v1/process` (multipart), `GET /v1/pipelines/{id}`, `GET /health/ready` |
| Multipart | Part `request` là JSON (`application/json`) gồm `pipeline_id`, `overrides`, `options.return_images`, `options.include_polygons`; part `image` có tên file và content type của file. Dựng lại **mỗi lần thử** và tua stream ảnh về đầu; `Content-Length` tính được nên engine không trả 411 |
| Header | Gửi `X-Correlation-ID`. **Không** gửi `X-Request-ID` (engine không đọc, luôn tự sinh `request_id`) |
| JSON | `System.Text.Json`, `SnakeCaseLower`; DTO viết tay trong `Infrastructure/VisionEngine/Contracts`, chỉ đọc trường C# cần, bỏ qua trường mới của engine |
| Timeout | `HttpClient.Timeout` vô hạn; mỗi lần thử có timeout `VisionEngine:TimeoutSeconds`. Hết giờ trả `ENGINE_TIMEOUT` (504, không retry). Người dùng huỷ khác với hết giờ: huỷ thì không có response (framework đặt 499, xem bảng lỗi) |
| Đồng thời | Một `SemaphoreSlim(MaxConcurrentRequests)` dùng chung cho cả ứng dụng. Cổng được nhả trong lúc chờ `Retry-After` |
| Retry | Chỉ khi engine trả 503 `BUSY` (chờ `Retry-After`, mặc định 1 giây, tối đa 30 giây) hoặc không kết nối được. Tối đa `BusyRetryCount` lần. Không retry 4xx, 500, 504, timeout |
| Contract test | `EngineContractTests` so tên trường và trường bắt buộc của DTO với `openapi.json` của engine |
| Log | Mỗi lần thử một dòng có `EngineRequestId`, `CorrelationId`, `ProfileId`, `PipelineId`, `EngineStatus`, `EngineCode`, `Category`, `DurationMs`, `ImageBytes`, `Attempt`; không bao giờ log nội dung ảnh |

### Quy ước cấu hình với engine

Engine không công bố settings qua API nên C# không tự kiểm được; khi đổi cấu hình engine phải đổi `appsettings` của C# theo:

| C# (`VisionEngine`) | Engine | Quy ước |
|---|---|---|
| `MaxImageBytes` (52428800) | `max_image_bytes` | không lớn hơn |
| `TimeoutSeconds` (40) | `processing_timeout_seconds` (30) | lớn hơn, cộng thời gian upload |
| `MaxConcurrentRequests` (2) | `max_concurrent_jobs` (2) | bằng nhau |
| `BaseUrl` | `host`, `port` (mặc định `127.0.0.1:8000`) | engine không có xác thực: chỉ mở trong mạng nội bộ, chỉ C# gọi tới |

## 4. Lỗi

Lỗi trả `application/problem+json` (RFC 9457) kèm các key `code`, `category`, `retryable`, `requestId`, `correlationId` và `engineRequestId` (chỉ khi lỗi đến từ engine). Web dựa vào `code`, không dựa vào `detail`.

| Nguồn | `code` | `category` | HTTP | `retryable` |
|---|---|---|---|---|
| Thiếu file/`profileId`, sai định dạng, file rỗng, quá số ảnh batch, body không phải multipart | `REQUEST_INVALID` | `validation` | 400 | không |
| Profile không có | `PROFILE_NOT_FOUND` | `validation` | 404 | không |
| Ảnh hoặc request quá lớn (C# hoặc engine) | `IMAGE_TOO_LARGE` | `validation` | 413 | không |
| Batch quá lớn | `BATCH_TOO_LARGE` | `validation` | 413 | không |
| Engine 422 `IMAGE_INVALID` | `IMAGE_INVALID` | `validation` | 422 | không |
| Engine 422 `IMAGE_QUALITY`, `TRAY_NOT_FOUND` | — | — | **200**, `verdict = Retake` | — |
| Engine 422 `REQUEST_INVALID`, 404 `NOT_FOUND`, 500 `CONFIGURATION_INVALID`; slot đếm không có | `PROFILE_MISCONFIGURED` | `configuration` | 500 | không |
| Engine 411 `HTTP_411` (lỗi của C#); lỗi không lường trước | `INTERNAL_ERROR` | `internal` | 500 | không |
| Engine 500 `OPERATION_FAILED`, `INTERNAL_ERROR` | `ENGINE_PROCESSING_FAILED` | `processing` | 502 | không |
| Engine 503 `BUSY` (sau khi hết retry), `MODEL_UNAVAILABLE` | `ENGINE_UNAVAILABLE` | `unavailable` | 503 | có |
| Engine 504 `TIMEOUT`; C# hết thời gian chờ | `ENGINE_TIMEOUT` | `timeout` | 504 | có |
| Không kết nối được engine | `ENGINE_UNREACHABLE` | `communication` | 503 | có |
| JSON hỏng, status hoặc code engine lạ | `ENGINE_BAD_RESPONSE` | `communication` | 502 | không |
| Người dùng huỷ request | — | — | 499 do framework đặt, không có body; log mức Debug của `ExceptionHandlerMiddleware` (log "Request finished" Information có status 499), không có log lỗi | — |

`detail` là câu cố định theo `code`: không chuyển `detail` của engine ra Web (có thể chứa đường dẫn, tên bước); chi tiết nằm ở log kèm mã gốc của engine. Ví dụ thật:

```json
{
  "type": "about:blank", "title": "Not Found", "status": 404,
  "detail": "Inspection profile 'nope' does not exist.",
  "code": "PROFILE_NOT_FOUND", "category": "validation", "retryable": false,
  "requestId": "0HNQRH969V06Q:00000001", "correlationId": "line1-tray-000125"
}
```

## 5. Cấu hình

Trong `src/MVisionAIPlatform.Api/appsettings.json`; ghi đè bằng biến môi trường (`VisionEngine__BaseUrl`, `InspectionProfiles__0__ExpectedCount`). Cấu hình sai thì ứng dụng không khởi động.

| Mục | Ghi chú |
|---|---|
| `VisionEngine` | `BaseUrl` (http/https tuyệt đối), `TimeoutSeconds` (1-600), `MaxImageBytes` (1 đến 2 GiB), `MaxConcurrentRequests` (1-64), `BusyRetryCount` (0-10) |
| `Inspection` | `MaxBatchImages` (20, tối đa 1000), `MaxBatchBytes` (209715200, 1 đến 2 GiB; trần để cộng phần dư multipart không tràn số) |
| `Cors:AllowedOrigins` | Rỗng thì không bật CORS. Development cho `http://localhost:5173`. Response expose `X-Correlation-ID` |
| `InspectionProfiles` | Danh sách profile: `Id` (không trùng), `DisplayName`, `PipelineId`, `CountSlot` (mặc định `objects`), `ExpectedCount` (bỏ trống thì không có kết luận OK/NG), `ReturnImageSlots` (tối đa 8), `IncludePolygons`, `Overrides` |

`Overrides` là tham số ghi đè theo **id bước** của pipeline, ví dụ ROI cố định: `Overrides:tray:mode = fixed` và `Overrides:tray:points:0:0 = 120`, ... Giới hạn do cấu hình chỉ có chuỗi (provider JSON của .NET làm mất thông tin): (1) chuỗi `"true"`/`"false"` và chuỗi số bị đổi thành boolean/số, nên không gửi được chuỗi `"1"`; (2) mảng là các key `0`, `1`, ..., object có đúng các key đó cũng thành mảng; (3) provider biến `[]` thành chuỗi rỗng và `{}` thành `null`, nên chuỗi rỗng, `null`, `[]`, `{}` không phân biệt được và **bị từ chối lúc khởi động** với thông báo nêu đường dẫn (ví dụ `Overrides.tray.points`) - bỏ key đó để dùng mặc định của engine. Một bước chỉ có `{}` cũng bị từ chối.

**Kiểm profile với engine:** lúc khởi động (nền, không chặn) và mỗi lần gọi `/health/ready`, C# gọi `GET /v1/pipelines/{id}` cho từng profile, kiểm pipeline tồn tại và mọi key của `Overrides` là id bước thật. Engine chưa chạy thì ghi cảnh báo và thử lại mỗi 30 giây. Profile sai làm `/health/ready` trả 503 `PROFILE_MISCONFIGURED`. `CountSlot` chỉ kiểm được lúc chạy (thiếu slot thì lỗi `PROFILE_MISCONFIGURED`, log ghi tên các slot engine trả về).

## 6. Chạy cục bộ

Hai terminal, bắt đầu bằng engine (xem README của engine để cài):

```powershell
# Terminal 1: engine, mặc định 127.0.0.1:8000
cd MVisionAIPlatform.VisionProcessing
.venv/Scripts/python.exe -m vision_processing

# Terminal 2: API (phải đứng trong thư mục project để đọc đúng appsettings)
cd MVisionAIPlatform.Api/src/MVisionAIPlatform.Api
$env:ASPNETCORE_ENVIRONMENT = "Development"
dotnet run --urls http://127.0.0.1:5191
```

Thử nhanh:

```powershell
curl.exe http://127.0.0.1:5191/health/ready
curl.exe -H "X-Correlation-ID: demo-001" -F profileId=tray-screw-a -F "image=@tray.png;type=image/png" http://127.0.0.1:5191/api/v1/inspections
curl.exe -F profileId=tray-screw-a -F "images=@a.png;type=image/png" -F "images=@b.png;type=image/png" http://127.0.0.1:5191/api/v1/inspections/batch
```

Ở môi trường Development, `/openapi/v1.json` trả tài liệu OpenAPI hiện tại. Web sinh type TypeScript từ file đã commit `contracts/openapi.json`, không từ endpoint này.

## 7. Kiểm thử

Trong `MVisionAIPlatform.Api/`:

```powershell
dotnet restore
dotnet build      # 0 warning, 0 error
dotnet test       # Unit, Integration, Architecture
```

| Loại | Phạm vi | Engine |
|---|---|---|
| Unit | Domain `VerdictRule`; `InspectionService`, `BatchInspectionService`; client engine (retry, timeout, huỷ, multipart, ánh xạ lỗi); options và profile | `HttpMessageHandler` giả |
| Contract | DTO của C# khớp `openapi.json` của engine | file contract của engine |
| Integration | Toàn bộ endpoint qua `WebApplicationFactory`: JSON, ProblemDetails, CORS, 413, health | `IVisionEngine` giả |
| Architecture | Chiều phụ thuộc giữa các project | — |
| Contract C# | `OpenApiContractTests`: `contracts/openapi.json` phải bằng tài liệu app sinh ra | — |

Không có test tự động nào gọi engine thật. Kiểm tay với engine thật (ảnh tổng hợp, đúng như các ví dụ ở trên) là bước riêng trước khi báo xong một mốc.

**Cập nhật contract của C#** khi đổi API (chỉ được thêm, không đổi hay bỏ trường đã có vì Web sinh type từ file này):

```powershell
$env:UPDATE_OPENAPI_CONTRACT = "1"
dotnet test --filter OpenApiContractTests
Remove-Item Env:UPDATE_OPENAPI_CONTRACT
```

rồi commit `contracts/openapi.json`. Nếu quên, test `Generated_document_matches_the_committed_contract` fail và in lệnh này.

## 8. Hạn chế đã biết và việc hoãn lại

- **Chờ vô hạn ở cổng đồng thời của engine:** `WaitAsync(token)` chỉ dừng khi người dùng huỷ; timeout từng lần thử (`TimeoutSeconds`) chỉ tính từ lúc request được gửi đi, không tính thời gian xếp hàng. Khi tải cao (nhiều request hoặc batch cùng lúc) request có thể chờ lâu mà không bị cắt. Chưa xử lý: cần giới hạn thời gian chờ hoặc hàng đợi có kích thước.
- Chưa có database: không lưu kết quả, ảnh NG, lịch sử, thống kê. Chưa có job bất đồng bộ, nên batch là một request đồng bộ.
- Chưa có xác thực giữa Web ↔ C# và C# ↔ engine; chưa có user, phân quyền, quản lý SKU qua giao diện (profile nằm trong `appsettings`).
- Chưa kiểm tay với engine thật: 413 do Kestrel (TestServer không có giới hạn body của Kestrel), `BUSY`/`TIMEOUT` thật, `TRAY_NOT_FOUND`.
- Phần C# tự đọc form bắt lỗi quá dung lượng bằng cách kiểm `Content-Length`, kích thước file và nhận diện `InvalidDataException` theo nội dung thông điệp; cách nhận diện cuối này phụ thuộc framework.
- Engine không có video; C# không hỗ trợ camera hay PLC.
- Contract C# mới là tài liệu mô tả: schema `ProblemResponse` mô tả body lỗi, còn server ghi `ProblemDetails` có các key extension tương ứng.
