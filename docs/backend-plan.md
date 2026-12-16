# Kế hoạch backend C# (MVisionAIPlatform.Api)

Trạng thái: **B0–B4 đã cài trên nhánh `feature/backend-csharp`** (khung solution, client engine, kiểm tra một ảnh, batch, contract OpenAPI và tài liệu tích hợp); chưa merge. Các điểm khác với bản đề xuất ở mục 14. Hướng dẫn tích hợp: [MVisionAIPlatform.Api/docs/integration/vision-engine-integration.md](../MVisionAIPlatform.Api/docs/integration/vision-engine-integration.md). Plan cho Web: [web-plan.md](web-plan.md).

Engine Python (`MVisionAIPlatform.VisionProcessing`) **giữ nguyên**: không thêm endpoint, không đổi contract. Backend C# dùng đúng những gì engine đang có.

## 1. Mục tiêu và phạm vi

Backend C# là lớp nghiệp vụ và điều phối. Web chỉ gọi C#, C# gọi engine. C# không làm thuật toán xử lý ảnh, không biết engine dùng OpenCV hay model nào.

| Trong giai đoạn này | Để sau |
|---|---|
| Client gọi engine (typed `HttpClient`) | Database, lưu ảnh NG, lịch sử, thống kê |
| Cấu hình kiểm tra theo mã hàng (`InspectionProfile`) trong `appsettings` | Quản lý user, đăng nhập, phân quyền |
| Kiểm tra một ảnh: gọi engine, kết luận OK / NG / chụp lại | Quản lý sản phẩm, SKU qua giao diện |
| Kiểm tra nhiều ảnh trong một request (số lượng và dung lượng có giới hạn) | Job bất đồng bộ (batch lớn, video) |
| Health, log có correlation, lỗi theo `ProblemDetails`, CORS cho Web | Video: engine chưa hỗ trợ. Camera, PLC |

## 2. Engine hiện có (nguồn sự thật: `contracts/openapi.json`)

| Endpoint | Dùng ở C# |
|---|---|
| `POST /v1/process` (multipart: `image` + `request` JSON) | Mọi lần kiểm tra |
| `GET /v1/pipelines/{id}` | Kiểm pipeline của profile có tồn tại và `overrides` trỏ đúng id bước |
| `GET /health/ready` | `/health/ready` của C# |
| `GET /v1/pipelines`, `GET /v1/operations` | Chưa dùng |

**Request** `ProcessRequest`: `pipeline_id`, `overrides` (params theo id bước, ví dụ ROI cố định là `{"tray": {"mode": "fixed", "points": [...]}}`), `options.return_images` (danh sách **tên slot**, tối đa 8), `options.include_polygons` (mặc định `false`).

**Response** `ProcessResponse`: `request_id`, `correlation_id`, `status` (`succeeded`), `image {format, width, height, channels, size_bytes}`, `pipeline {id, version}`, `steps[] {id, index, operation, duration_ms}`, `timing {decode_ms, pipeline_ms, total_ms}`, `counts[] {slot, label, value, method}`, `objects[] {id, slot, label, kind, confidence?, bbox, centroid, area, polygon?, attributes}`, `images[] {slot, width, height, media_type, data}` (PNG base64). **Không có** `warnings`.

**Toạ độ:** pixel của ảnh gốc sau khi xoay theo EXIF. `bbox` phủ trọn pixel (x, y là pixel đầu, width/height là số pixel). `centroid` là điểm `{x, y}`.

**Hành vi cần biết** (đã đối chiếu code engine):

| Điểm | Giá trị | Nguồn |
|---|---|---|
| Giới hạn ảnh / số pixel | 50 MB / 50 MP | `settings.py` |
| Giới hạn toàn body | `max_image_bytes` + 1 MiB, thiếu `Content-Length` → 411 | `api/app.py`, `api/limits.py` |
| Timeout xử lý / số job song song | 30 giây / 2 (vượt → 503 `BUSY`, `Retry-After: 1`) | `settings.py`, `api/errors.py` |
| `request_id` | **Engine luôn tự sinh**, không đọc từ header | `api/middleware.py` |
| `X-Correlation-ID` | Đọc nếu khớp `[A-Za-z0-9._:-]{1,128}`, không khớp thì dùng `request_id` | `api/middleware.py` |
| `/health/ready` | Luôn trả ok khi app chạy (pipeline nạp lúc khởi động) | `api/health.py` |
| Slot đếm mặc định | `objects` | test của engine |
| Xác thực | Không có, chạy trong mạng nội bộ | — |

Các giá trị trên là **quy ước cấu hình**: engine không công bố settings qua API, nên C# không tự kiểm được. Khi đổi cấu hình engine phải đổi `appsettings` của C# theo.

## 3. Quyết định (cần duyệt)

| # | Quyết định | Đề xuất | Phương án khác và lý do không chọn |
|---|---|---|---|
| D1 | Cách tạo DTO gọi engine | **Viết tay** DTO request/response (khoảng 12 record nhỏ, `internal` trong Infrastructure), tự dựng multipart. Thêm **contract test** đọc `contracts/openapi.json` và so tên trường, trường bắt buộc với DTO. Không thêm package. | NSwag: phương thức `process` sinh ra không dùng được vì phải tự dựng multipart (Content-Type từng part, dựng lại khi retry); còn lại chỉ là DTO; tên `ProblemDetails` dễ trùng với ASP.NET Core; build phụ thuộc đường dẫn sang thư mục engine. |
| D2 | Số project | **Đủ bộ theo master prompt** (đã chốt 2026-12-16): `Api`, `Application`, `Domain`, `Infrastructure`, `ApiModels`, `Shared` + 3 project test. Chỉ tạo thư mục khi có class thật. | — |
| D3 | Mô hình xử lý | **Đồng bộ.** Batch = C# gọi engine cho từng ảnh, song song tối đa `MaxConcurrentRequests`, giới hạn số ảnh và tổng dung lượng. | Job bất đồng bộ: cần nơi lưu job bền (DB). Để tới khi có DB; job do C# sở hữu, engine vẫn không trạng thái. |
| D4 | Mã hàng → pipeline | `InspectionProfiles` trong `appsettings` (mục 7). Chuyển sang DB ở giai đoạn sau. | Lưu DB ngay: kéo theo migration, CRUD, UI khi chưa có yêu cầu. |
| D5 | Kết quả "chụp lại" | Engine trả 422 `IMAGE_QUALITY` / `TRAY_NOT_FOUND` → C# trả **200** với `verdict = "Retake"`, `verdictReason` và `quality` (số đo từ `details` của engine). | Trả 422: Web phải tách lỗi request với lỗi ảnh qua `code`. |
| D6 | Retry | Tự viết, không thêm thư viện: chỉ retry khi `503 BUSY` (chờ theo `Retry-After`) hoặc không mở được kết nối, tối đa `BusyRetryCount` lần. **Mỗi lần thử dựng lại multipart** và tua stream ảnh về đầu. Không retry 4xx, 500, 504, timeout. | `Microsoft.Extensions.Http.Resilience`: mặc định retry mọi 5xx và tổng timeout 30 giây, phải cấu hình lại gần hết; vẫn phải tự xử lý dựng lại content. |
| D7 | Định dạng trả cho Web | Thành công: DTO camelCase, không bọc `success/data/errors`. Lỗi: `ProblemDetails` (`application/problem+json`) có thêm `code`, `category`, `retryable`, `requestId`, `correlationId`. | Envelope `success/data/errors`: trùng thông tin với HTTP status. |
| D8 | Thư viện test | xUnit + `Assert` có sẵn, `Microsoft.AspNetCore.Mvc.Testing`. Không dùng FluentAssertions (v8 trả phí), không dùng MediatR (v13 trả phí, cũng không cần). | — |
| D9 | Ảnh vẽ đè (overlay) | **Web tự vẽ** từ `bbox`/`polygon` lên ảnh người dùng vừa chọn. `images[]` chỉ trả khi profile khai báo `ReturnImageSlots` (ví dụ ảnh khay đã nắn thẳng), dùng để xem kỹ thuật. | Engine vẽ sẵn: engine chưa có tính năng này (F1 chưa làm), và giữ nguyên engine. |

## 4. Kiến trúc

### 4.1. Cấu trúc thư mục

```
MVisionAIPlatform.Api/
├─ MVisionAIPlatform.sln
├─ global.json                  # cố định SDK 10.0.x
├─ Directory.Build.props        # net10.0, Nullable, TreatWarningsAsErrors, analyzers
├─ README.md
├─ src/
│  ├─ MVisionAIPlatform.Api/
│  │  ├─ Endpoints/             # InspectionEndpoints, InspectionProfileEndpoints (minimal API)
│  │  ├─ Middleware/            # CorrelationIdMiddleware
│  │  ├─ ErrorHandling/         # IExceptionHandler → ProblemDetails (code, category, retryable)
│  │  ├─ Mapping/               # Application models → ApiModels
│  │  ├─ Program.cs
│  │  └─ appsettings.json, appsettings.Development.json
│  ├─ MVisionAIPlatform.Application/
│  │  ├─ Abstractions/          # IVisionEngine, IInspectionProfileProvider
│  │  ├─ Features/Inspections/  # InspectionService, BatchInspectionService, InspectionResult, VisionResult
│  │  ├─ Exceptions/            # VisionEngineException, ProfileNotFoundException
│  │  └─ DependencyInjection.cs
│  ├─ MVisionAIPlatform.Domain/
│  │  └─ Inspections/           # InspectionProfile, Verdict, VerdictReason, VerdictRule
│  ├─ MVisionAIPlatform.Infrastructure/
│  │  ├─ VisionEngine/
│  │  │  ├─ Contracts/          # DTO viết tay theo openapi.json của engine (internal)
│  │  │  ├─ VisionEngineClient.cs, VisionEngineOptions.cs
│  │  │  └─ EngineErrorMapper.cs
│  │  ├─ InspectionProfiles/    # đọc profile từ cấu hình, kiểm pipeline với engine
│  │  └─ DependencyInjection.cs
│  ├─ MVisionAIPlatform.ApiModels/
│  │  ├─ Inspections/           # InspectionResponse, BatchInspectionResponse, InspectionProfileResponse
│  │  └─ Common/                # ApiProblem (mô tả extensions của ProblemDetails)
│  └─ MVisionAIPlatform.Shared/
│     ├─ Constants/             # HeaderNames.CorrelationId, CorrelationIdFormat (regex dùng chung)
│     └─ Enums/                 # ErrorCategory (dùng ở Application và ApiModels)
├─ tests/
│  ├─ MVisionAIPlatform.UnitTests/         # Domain, Application, client với HttpMessageHandler giả, contract test
│  ├─ MVisionAIPlatform.IntegrationTests/  # WebApplicationFactory + engine giả; e2e với engine thật (chạy tay)
│  └─ MVisionAIPlatform.ArchitectureTests/ # chiều phụ thuộc giữa các project
└─ docs/
   └─ integration/              # vision-engine-integration.md (B4)
```

- B0 tạo đủ 9 project (mỗi project có ít nhất một file thật). Thư mục con chỉ xuất hiện ở mốc dùng tới nó.
- Chưa tạo `Persistence/`, `Storage/`, `Repositories/`, `Behaviors/`, `Commands/Queries/`: chưa có DB, không dùng MediatR. Ngoài `IVisionEngine` và `IInspectionProfileProvider` không thêm interface nào.
- `Shared` chỉ chứa thứ được ít nhất hai project dùng.
- `ApiModels` là contract C# trả cho Web, tách khỏi DTO của engine, không tham chiếu `Application` hay `Domain`.
- Dùng `.sln`. Có thể chuyển sang `.slnx` sau bằng `dotnet sln migrate`.

### 4.2. Chiều phụ thuộc

```mermaid
flowchart LR
    Web[React Web] -->|HTTP /api/v1| Api
    Api --> ApiModels
    Api --> Application
    Api --> Infrastructure
    Application --> Domain
    Application --> Shared
    Infrastructure --> Application
    Infrastructure --> Domain
    Infrastructure --> Shared
    ApiModels --> Shared
    Infrastructure -->|HTTP /v1/process| Engine[Python VisionProcessing]
```

| Project | Được tham chiếu | Không được tham chiếu |
|---|---|---|
| `Domain` | (không gì) | mọi project khác, `System.Net.Http`, ASP.NET Core |
| `Shared` | (không gì) | mọi project khác |
| `Application` | `Domain`, `Shared` | `Infrastructure`, `Api`, `ApiModels`, ASP.NET Core |
| `Infrastructure` | `Application`, `Domain`, `Shared` | `Api`, `ApiModels` |
| `ApiModels` | `Shared` | `Application`, `Domain`, `Infrastructure` |
| `Api` | tất cả | — |

`Api` tham chiếu `Infrastructure` chỉ để đăng ký DI. `ArchitectureTests` kiểm bảng trên bằng reflection trên assembly, không cần thư viện thêm.

### 4.3. Luồng kiểm tra một ảnh

```mermaid
sequenceDiagram
    participant W as Web
    participant A as C# Api
    participant S as InspectionService
    participant C as VisionEngineClient
    participant E as Engine
    W->>A: POST /api/v1/inspections (image, profileId) + X-Correlation-ID?
    A->>A: correlation id hợp lệ? không thì sinh mới; validate file, profile
    A->>S: InspectAsync
    S->>C: ProcessAsync(pipelineId, overrides, options, image)
    C->>E: POST /v1/process + X-Correlation-ID
    E-->>C: 200 ProcessResponse | ProblemDetails (+ request_id)
    C-->>S: VisionResult | VisionEngineException(category, engineRequestId)
    S->>S: Domain: VerdictRule → OK / NG / Retake / null
    S-->>A: InspectionResult
    A-->>W: 200 JSON | ProblemDetails (+ X-Correlation-ID)
```

## 5. API cho Web

| Method | URL | Request | Response |
|---|---|---|---|
| `GET` | `/api/v1/inspection-profiles` | — | `InspectionProfileResponse[]` |
| `GET` | `/api/v1/inspection-limits` | — | `{ maxImageBytes, maxBatchImages, maxBatchBytes, acceptedFormats }` để Web kiểm trước khi gửi |
| `POST` | `/api/v1/inspections` | multipart: `image`, `profileId` | `InspectionResponse` |
| `POST` | `/api/v1/inspections/batch` | multipart: `images` (lặp lại, ≤ `MaxBatchImages`), `profileId` | `BatchInspectionResponse` |
| `GET` | `/health/live`, `/health/ready` | — | `ready` gọi `/health/ready` của engine |

Mọi response có header `X-Correlation-ID` (CORS expose header này). Việc trả `images[]` và `polygon` do profile quyết định, Web không gửi tuỳ chọn kỹ thuật.

Định dạng nhận: JPEG, PNG, BMP, TIFF (đúng `SUPPORTED_FORMATS` của engine). C# kiểm phần mở rộng và content type; giải mã thật vẫn do engine.

**`InspectionProfileResponse`:** `id`, `displayName`, `expectedCount` (có thể `null`).

**`InspectionResponse`** (không gắn riêng cho đếm khay):

```json
{
  "requestId": "c0ffee…",
  "engineRequestId": "9f3a…",
  "correlationId": "line1-tray-000123",
  "profileId": "tray-screw-a",
  "pipeline": { "id": "count-tray", "version": 1 },
  "verdict": "NG",
  "verdictReason": "COUNT_MISMATCH",
  "expectedCount": 30,
  "actualCount": 27,
  "quality": null,
  "image": { "width": 1920, "height": 1080 },
  "counts": [ { "slot": "objects", "label": "part", "value": 27, "method": "count.distance_peaks@1" } ],
  "objects": [ { "id": 1, "slot": "objects", "label": "part", "kind": "object", "confidence": null,
                 "bbox": { "x": 10, "y": 20, "width": 30, "height": 30 },
                 "centroid": { "x": 24.5, "y": 34.5 }, "area": 640.0,
                 "polygon": null, "attributes": {} } ],
  "images": [],
  "timing": { "engineTotalMs": 135.2, "engineDecodeMs": 12.0, "enginePipelineMs": 120.1, "totalMs": 160.4 }
}
```

| Trường | Quy tắc |
|---|---|
| `verdict` | `OK`, `NG`, `Retake`, hoặc `null` khi profile không có quy tắc (không có `expectedCount`) |
| `verdictReason` | `COUNT_MATCH`, `COUNT_MISMATCH`, `IMAGE_QUALITY`, `TRAY_NOT_FOUND`; `null` khi `verdict` là `null` |
| `actualCount` | `counts[].value` của slot `countSlot`. Không có slot đó trong kết quả → lỗi `configuration` (profile sai) |
| `quality` | Chỉ có khi `IMAGE_QUALITY`: `{ failed: string[], metrics: { tên: số } }` lấy từ `details` của engine |
| Khi `Retake` | `counts`, `objects`, `images` rỗng; `pipeline`, `timing` vẫn có nếu engine trả |
| `confidence` | `null` khi engine không có điểm tin cậy (cách truyền thống). C# không tự tính |
| Toạ độ | Pixel của ảnh gốc sau khi xoay theo EXIF; Web scale theo `image.width/height` |
| `steps` | Không trả cho Web (chỉ log). Thêm sau nếu cần màn hình kỹ thuật |

**`BatchInspectionResponse`:**

```json
{
  "correlationId": "line1-batch-0007",
  "profileId": "tray-screw-a",
  "summary": { "total": 3, "ok": 1, "ng": 1, "retake": 0, "failed": 1 },
  "items": [
    { "index": 0, "fileName": "a.jpg", "result": { "...": "InspectionResponse" }, "problem": null },
    { "index": 2, "fileName": "c.jpg", "result": null,
      "problem": { "code": "IMAGE_INVALID", "category": "validation", "retryable": false, "title": "…" } }
  ]
}
```

- Trả 200 khi đã xử lý xong mọi ảnh, kể cả có ảnh lỗi. Lỗi cả request (profile không có, quá số ảnh, quá dung lượng) mới trả `ProblemDetails`.
- Batch **không** trả `images[]` (bỏ qua `ReturnImageSlots`) để response không phình to.
- `items` giữ đúng thứ tự file gửi lên.

## 6. Lỗi

| Nguồn | `code` (trả Web) | `category` | HTTP trả Web | `retryable` |
|---|---|---|---|---|
| C#: thiếu file, sai định dạng, quá số ảnh | `REQUEST_INVALID` | `validation` | 400 | không |
| C#: profile không có | `PROFILE_NOT_FOUND` | `validation` | 404 | không |
| C#/Kestrel: file hoặc batch quá lớn | `IMAGE_TOO_LARGE`, `BATCH_TOO_LARGE` | `validation` | 413 | không |
| Engine 422 `IMAGE_QUALITY`, `TRAY_NOT_FOUND` | — | — | **200**, `verdict = Retake` | — |
| Engine 422 `IMAGE_INVALID`, 413 `IMAGE_TOO_LARGE` | giữ nguyên code engine | `validation` | 422 / 413 | không |
| Engine 422 `REQUEST_INVALID`, 404 `NOT_FOUND`, 500 `CONFIGURATION_INVALID`; slot đếm không có | `PROFILE_MISCONFIGURED` | `configuration` | 500, log lỗi kèm code gốc | không |
| Engine 411 `HTTP_411` (lỗi của C#) | `INTERNAL_ERROR` | `internal` | 500 | không |
| Engine 500 `OPERATION_FAILED`, `INTERNAL_ERROR` | `ENGINE_PROCESSING_FAILED` | `processing` | 502 | không |
| Engine 503 `BUSY` (sau khi đã retry), `MODEL_UNAVAILABLE` | `ENGINE_UNAVAILABLE` | `unavailable` | 503 | có |
| Engine 504 `TIMEOUT`; C# hết thời gian chờ | `ENGINE_TIMEOUT` | `timeout` | 504 | có |
| Không kết nối được engine | `ENGINE_UNREACHABLE` | `communication` | 503 | có |
| JSON hỏng, status hoặc code engine lạ (kể cả `HTTP_<status>`) | `ENGINE_BAD_RESPONSE` | `communication` | 502 | không |
| Người dùng huỷ request | — | — | không trả; log Information | — |
| Lỗi không lường trước trong C# | `INTERNAL_ERROR` | `internal` | 500, không lộ stack trace | không |

- `VisionEngineException` giữ: code engine, HTTP status engine, `engineRequestId`, `category`, exception gốc. Chỉ log, không đưa `detail` của engine ra Web khi `category` là `configuration`/`internal`.
- `ProblemDetails` cho Web luôn có `requestId` (C#), `correlationId`; có `engineRequestId` khi lỗi đến từ engine. Tên key extension viết camelCase trực tiếp (extensions không qua naming policy), có test kiểm.

## 7. Cấu hình

```json
"VisionEngine": {
  "BaseUrl": "http://localhost:8000",
  "TimeoutSeconds": 40,
  "MaxImageBytes": 52428800,
  "MaxConcurrentRequests": 2,
  "BusyRetryCount": 2
},
"Inspection": {
  "MaxBatchImages": 20,
  "MaxBatchBytes": 209715200
},
"Cors": {
  "AllowedOrigins": [ "http://localhost:5173" ]
},
"InspectionProfiles": [
  { "Id": "tray-screw-a", "DisplayName": "Khay vít A", "PipelineId": "count-tray",
    "Overrides": {}, "CountSlot": "objects", "ExpectedCount": 30,
    "ReturnImageSlots": [], "IncludePolygons": false }
]
```

- Options có kiểu, `ValidateDataAnnotations()` + `ValidateOnStart()`: `BaseUrl` là URL tuyệt đối, `ReturnImageSlots` ≤ 8, `Id` profile không trùng.
- **Giới hạn upload:** endpoint đơn đặt `RequestSizeLimit = MaxImageBytes + 1 MiB`; endpoint batch đặt `RequestSizeLimit = MaxBatchBytes + 1 MiB` và `FormOptions.MultipartBodyLengthLimit` tương ứng (Kestrel mặc định chỉ 30 MB). Từng ảnh vẫn kiểm `≤ MaxImageBytes`.
- **Quy ước với engine** (không tự kiểm được, ghi trong README): `MaxImageBytes` ≤ `max_image_bytes`; `TimeoutSeconds` > `processing_timeout_seconds` (cộng thời gian upload); `MaxConcurrentRequests` = `max_concurrent_jobs`.
- **Kiểm profile với engine:** gọi `GET /v1/pipelines/{id}` cho từng profile lúc khởi động (nền, không chặn khởi động) và trong `/health/ready`. Kiểm pipeline tồn tại và mọi key của `Overrides` là id bước có thật. Engine chưa chạy thì ghi cảnh báo và kiểm lại ở lần gọi sau. `CountSlot` chỉ kiểm được lúc chạy (định nghĩa pipeline không ghi slot đầu ra mặc định).
- Override bằng biến môi trường (`VisionEngine__BaseUrl`). Không có bí mật nào trong giai đoạn này.

## 8. Client gọi engine

- `AddHttpClient<IVisionEngine, VisionEngineClient>()`, `BaseAddress` từ options. `HttpClient.Timeout = Infinite`; timeout cho **từng lần thử** bằng `CancellationTokenSource.CreateLinkedTokenSource(requestAborted)` + `CancelAfter(TimeoutSeconds)`. Nhờ vậy phân biệt được: token của người dùng bị huỷ → huỷ; chỉ CTS timeout bị huỷ → `ENGINE_TIMEOUT`.
- **Multipart:** dựng mới cho mỗi lần thử. Part `request` là `StringContent` JSON với `Content-Type: application/json`; part `image` là `StreamContent` với content type của file và tên file. Stream ảnh phải seekable (`IFormFile` đã buffer), đặt `Position = 0` trước mỗi lần thử, `Content-Length` tính được nên không bị 411. Không chép ảnh thêm vào `byte[]`.
- **Đồng thời:** một `SemaphoreSlim(MaxConcurrentRequests)` dùng chung (singleton) cho mọi request, `WaitAsync(token)`. Nhả semaphore trong lúc chờ `Retry-After` để không giữ chỗ khi engine báo bận.
- **Retry:** theo D6. Thời gian chờ = `Retry-After` (mặc định 1 giây), vẫn tôn trọng token huỷ.
- **Correlation:** middleware C# đọc `X-Correlation-ID` từ Web; hợp lệ theo regex của engine thì dùng, không thì sinh mới (`Guid.NewGuid().ToString("N")`). Gửi sang engine đúng header này. **Không gửi `X-Request-ID`** (engine không đọc); `requestId` của C# là `HttpContext.TraceIdentifier`, `engineRequestId` lấy từ body hoặc `ProblemDetails` của engine.
- Deserialize bằng `System.Text.Json` với `JsonNamingPolicy.SnakeCaseLower`. `Content-Type` lỗi là `application/problem+json`.
- `using` cho request, response và content. Không log nội dung ảnh, chỉ log kích thước file.

## 9. Log

Mỗi lần gọi engine ghi một dòng có cấu trúc: `RequestId`, `EngineRequestId`, `CorrelationId`, `ProfileId`, `PipelineId`, `EngineStatus`, `EngineCode`, `Category`, `DurationMs`, `ImageBytes`, `Attempt`. Mỗi request mở `ILogger` scope có `CorrelationId` và `RequestId`. Đối chiếu với log engine bằng `correlation_id` (chung) và `request_id` (= `EngineRequestId`).

## 10. Test

| Loại | Nội dung | Engine |
|---|---|---|
| Unit | `VerdictRule`; validate options và profile; map **từng** code engine sang bảng mục 6 (kể cả code lạ, JSON hỏng); retry chỉ cho `BUSY`/không kết nối và **lần thử thứ 2 gửi đủ ảnh**; huỷ khác timeout; correlation hợp lệ/không hợp lệ; multipart có `Content-Length` và `Content-Type` đúng từng part; semaphore không vượt giới hạn | `HttpMessageHandler` giả |
| Contract | DTO viết tay khớp `ProcessRequest`, `ProcessResponse`, `ProblemDetails` trong `openapi.json` của engine (tên trường, trường bắt buộc) | file contract |
| Kiến trúc | Bảng phụ thuộc mục 4.2 | — |
| Integration | `/api/v1/inspections`, batch (một ảnh lỗi, quá số ảnh, quá dung lượng), `ProblemDetails` và extension camelCase, 413 từ Kestrel, CORS, health | `WebApplicationFactory` + engine giả |
| E2E | Gọi engine thật với ảnh tổng hợp, `count-tray` | Engine thật, **chạy tay**, báo riêng; không tính là test tự động |

Chạy `dotnet restore`, `dotnet build`, `dotnet test` trong `MVisionAIPlatform.Api/`. Contract test đọc `../MVisionAIPlatform.VisionProcessing/contracts/openapi.json` (cùng repo). Báo kết quả tách rõ: test với engine giả và test với engine thật.

## 11. Lộ trình

| Mốc | Nội dung | Xong khi |
|---|---|---|
| **B0** | Khung solution `.sln`: 6 project src, 3 project test, tham chiếu đúng bảng 4.2; `Directory.Build.props`, `global.json`, `/health/live`, middleware correlation, `ArchitectureTests`, `.gitignore` cho `bin/obj` | `dotnet build` và `dotnet test` sạch, không cảnh báo |
| **B1** | Client engine: DTO + contract test, options, multipart, semaphore, retry `BUSY`, timeout từng lần thử, map lỗi, `/health/ready` | Unit + contract test pass; gọi thử engine thật, ghi lại trong PR |
| **B2** | Domain + `InspectionService`, profile trong config và kiểm với engine, `POST /api/v1/inspections`, `GET /api/v1/inspection-profiles`, `GET /api/v1/inspection-limits`, `ProblemDetails`, giới hạn upload, **CORS**, bật `/openapi/v1.json` (chưa commit) để Web sinh type sớm | Integration test pass; e2e `count-tray` với engine thật |
| **B3** | `POST /api/v1/inspections/batch` | Test một ảnh lỗi, quá số ảnh, quá dung lượng, thứ tự `items` |
| **B4** | OpenAPI của C# cho Web (`Microsoft.AspNetCore.OpenApi` có sẵn), commit `MVisionAIPlatform.Api/contracts/openapi.json` + test chống lệch; tài liệu `docs/integration/vision-engine-integration.md` | Web sinh được type TypeScript từ contract |
| Sau | Chọn DB và nơi lưu ảnh; lưu kết quả, ảnh NG, thống kê; job bất đồng bộ; user, phân quyền; SKU; xác thực C# ↔ engine (cần sửa engine) | Có plan riêng |

Web có thể bắt đầu song song từ B2 với API giả (xem [web-plan.md](web-plan.md)). Mỗi mốc là một nhánh `feature/…` và một PR, commit message tiếng Anh.

## 12. Rủi ro

| Rủi ro | Cách giảm |
|---|---|
| Engine thêm trường mới | Contract chỉ additive (CONTRIBUTING.md mục 6). Trường mới bị bỏ qua khi deserialize, không làm hỏng C#; contract test báo khi có trường bắt buộc mới |
| Batch làm request HTTP quá lâu (20 ảnh × 30 giây / 2 luồng ≈ 300 giây) | Giới hạn `MaxBatchImages`; Web gửi batch nhỏ; job bất đồng bộ khi có DB |
| Cấu hình C# lệch với engine (timeout, dung lượng, số job) | Ghi quy ước trong README; lỗi lệch hiện ra thành `ENGINE_UNAVAILABLE`/`IMAGE_TOO_LARGE` có log rõ |
| `CountSlot` sai | Báo `PROFILE_MISCONFIGURED` lúc chạy kèm log tên slot engine trả về |
| Engine không có xác thực | Chỉ mở cổng engine trong mạng nội bộ, chỉ C# gọi tới |

## 13. Cần duyệt

D1, D3–D9 ở mục 3. Đổi so với bản trước: **D1** chuyển từ NSwag sang DTO viết tay + contract test; thêm **D9** (Web tự vẽ overlay). D2 đã chốt.


## 14. Khác với bản đề xuất (khi cài B0–B4)

- **Huỷ request:** do `ExceptionHandlerMiddleware` của framework xử lý: status 499, không có body, log mức Debug (log "Request finished" mức Information có status 499). `IExceptionHandler` của ta không chạy cho trường hợp này (đã kiểm bằng integration test, nhánh riêng đã bỏ vì không bao giờ chạy), nên không có log Information riêng như kế hoạch ban đầu.
- **`Overrides` của profile** là `IReadOnlyDictionary<string, IReadOnlyDictionary<string, JsonElement>>` ngay trong Domain (JSON tuỳ ý theo bước, không kéo phụ thuộc HTTP). Đọc từ cấu hình bằng cách đổi chuỗi `true`/`false`/`null`/số về đúng kiểu JSON.
- **`/health/ready`** không chỉ hỏi engine: còn kiểm mọi profile với pipeline của engine (503 `PROFILE_MISCONFIGURED` nếu sai); kiểm nền lúc khởi động do `ProfileCheckHostedService`, `InspectionProfileChecker` nằm ở Application.
- **Form multipart** do endpoint tự đọc (`ReadFormAsync`), không bind `IFormFile`, để bắt lỗi quá dung lượng thành `IMAGE_TOO_LARGE` / `BATCH_TOO_LARGE`; `.DisableAntiforgery()` ghi rõ ý định (không có cookie xác thực).
- **Quá số ảnh batch** trả 400 `REQUEST_INVALID`; **tổng dung lượng batch** quá `MaxBatchBytes` trả 413 `BATCH_TOO_LARGE`; từng ảnh quá `MaxImageBytes` thành `problem` của ảnh đó.
- **`summary` của batch:** ảnh có `verdict = null` chỉ được tính vào `total`.
- **Batch** không có bộ giới hạn đồng thời thứ hai: mọi ảnh bắt đầu cùng lúc và xếp hàng ở cổng của client engine, nên `timing.totalMs` của từng ảnh gồm cả thời gian chờ tới lượt.
- **Contract OpenAPI của C#** sinh bằng test `OpenApiContractTests` (boot app bằng `WebApplicationFactory`, ghi `/openapi/v1.json` khi đặt `UPDATE_OPENAPI_CONTRACT=1`) thay vì sinh lúc build, để không phải chạy app trong build. Schema lỗi mô tả bằng `ProblemResponse`.
- **Package thêm ngoài danh sách ban đầu** (MIT): `Microsoft.AspNetCore.OpenApi`, `Microsoft.Extensions.Http`, `Hosting.Abstractions`, `Logging.Abstractions`, `Options.DataAnnotations`, `Configuration.*` (xem `Directory.Packages.props`).
- **Hạn chế đã biết:** chờ ở cổng đồng thời của engine không có giới hạn thời gian (chỉ dừng khi người dùng huỷ), nên khi tải cao request có thể chờ lâu; chưa xử lý. Cấu hình `Overrides` không biểu diễn được chuỗi rỗng, `null`, `[]`, `{}` (bị từ chối lúc khởi động); chuỗi số/boolean thành số/boolean. `MaxImageBytes`, `MaxBatchBytes` tối đa 2 GiB.
- **Chưa làm / chưa kiểm:** kiểm tay 413 của Kestrel thật, `BUSY`/`TIMEOUT` thật với engine; database và job bất đồng bộ vẫn để sau.
