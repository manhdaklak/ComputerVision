# MVisionAIPlatform.Api

Backend C# (ASP.NET Core minimal API) đứng giữa Web và engine Python `MVisionAIPlatform.VisionProcessing`. Kế hoạch và quyết định: [../docs/backend-plan.md](../docs/backend-plan.md). Hướng dẫn tích hợp engine (luồng, endpoint, lỗi, cấu hình, chạy thử): [docs/integration/vision-engine-integration.md](docs/integration/vision-engine-integration.md). Contract OpenAPI cho Web: [contracts/openapi.json](contracts/openapi.json).

## Yêu cầu

- .NET SDK 10.0.403 trở lên trong dải 10.0.x (`global.json`, `rollForward: latestFeature`).

## Lệnh

Chạy trong thư mục `MVisionAIPlatform.Api/`:

```powershell
dotnet restore
dotnet build
dotnet test
dotnet run --project src/MVisionAIPlatform.Api
```

Kiểm tra nhanh khi đang chạy (địa chỉ in ra lúc khởi động):

```powershell
curl -i -H "X-Correlation-ID: demo-001" http://localhost:5000/health/live
```

## Cấu trúc

| Project | Vai trò |
|---|---|
| `src/MVisionAIPlatform.Api` | Host, endpoint, middleware |
| `src/MVisionAIPlatform.Application` | Use case, abstraction |
| `src/MVisionAIPlatform.Domain` | Quy tắc nghiệp vụ (verdict) |
| `src/MVisionAIPlatform.Infrastructure` | Client engine, cấu hình |
| `src/MVisionAIPlatform.ApiModels` | Contract JSON trả cho Web |
| `src/MVisionAIPlatform.Shared` | Hằng số và enum dùng chung |
| `tests/*` | Unit, Integration, Architecture (kiểm chiều phụ thuộc, plan mục 4.2) |

## Quy ước

- Warning là lỗi (`TreatWarningsAsErrors`). Version package quản lý tập trung ở `Directory.Packages.props`.
- Chỉ dùng package có giấy phép MIT/Apache/BSD; không FluentAssertions, MediatR.
- `X-Correlation-ID`: dùng nếu khớp `^[A-Za-z0-9._:-]{1,128}$`, không thì sinh mới; luôn trả lại trên response.

## Cấu hình engine (`VisionEngine`)

`BaseUrl`, `TimeoutSeconds`, `MaxImageBytes`, `MaxConcurrentRequests`, `BusyRetryCount` trong `appsettings.json`; ghi đè bằng biến môi trường (`VisionEngine__BaseUrl`). Cấu hình sai thì ứng dụng không khởi động. Các giá trị phải khớp engine (engine không công bố settings qua API):

- `MaxImageBytes` không lớn hơn `max_image_bytes` của engine.
- `TimeoutSeconds` lớn hơn `processing_timeout_seconds` của engine (cộng thời gian upload).
- `MaxConcurrentRequests` bằng `max_concurrent_jobs` của engine.

`/health/ready` gọi `/health/ready` của engine: 200 khi engine sẵn sàng, 503 kèm `code` và `category` khi không.

## API cho Web (B2)

| Method | URL | Ghi chú |
|---|---|---|
| `GET` | `/api/v1/inspection-profiles` | `id`, `displayName`, `expectedCount` |
| `GET` | `/api/v1/inspection-limits` | `maxImageBytes`, `maxBatchImages`, `maxBatchBytes`, `acceptedFormats` |
| `POST` | `/api/v1/inspections` | multipart: `image` (JPEG/PNG/BMP/TIFF, một file) + `profileId` |
| `GET` | `/health/live`, `/health/ready` | `ready` hỏi engine và kiểm profile với pipeline của engine |

- Lỗi trả `application/problem+json` có thêm `code`, `category`, `retryable`, `requestId`, `correlationId` (và `engineRequestId` khi có). Ảnh cần chụp lại (`IMAGE_QUALITY`, `TRAY_NOT_FOUND`) trả 200 với `verdict = "Retake"`.
- Profile khai báo trong `InspectionProfiles` (appsettings). `Overrides` là tham số ghi đè theo id bước; vì cấu hình chỉ có chuỗi nên chuỗi `"true"`/`"false"`/chuỗi số bị đổi thành boolean/số, mảng là các key `0`, `1`, ... (object có đúng các key đó cũng thành mảng). Chuỗi rỗng, `null`, `[]` và `{}` không phân biệt được trong cấu hình nên bị từ chối lúc khởi động: bỏ key đi để dùng mặc định của engine.
- Lúc khởi động, `ProfileCheckHostedService` kiểm pipeline và id bước của mọi profile (nền, không chặn khởi động; engine chưa chạy thì ghi cảnh báo và thử lại mỗi 30 giây). `CountSlot` chỉ kiểm được lúc chạy.
- `Cors:AllowedOrigins` rỗng thì không bật CORS. Development mặc định cho `http://localhost:5173`.
- `/openapi/v1.json` chỉ có ở môi trường Development. Chạy bằng `dotnet run` phải đứng trong `src/MVisionAIPlatform.Api` (hoặc dùng `--project`) để đọc đúng appsettings.

## Contract OpenAPI

`contracts/openapi.json` được test `OpenApiContractTests` so với tài liệu app sinh ra. Đổi API thì cập nhật contract rồi commit (chỉ được thêm, không đổi hay bỏ trường đã có):

```powershell
$env:UPDATE_OPENAPI_CONTRACT = "1"
dotnet test --filter OpenApiContractTests
Remove-Item Env:UPDATE_OPENAPI_CONTRACT
```
