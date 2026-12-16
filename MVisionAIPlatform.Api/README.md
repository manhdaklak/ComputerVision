# MVisionAIPlatform.Api

Backend C# (ASP.NET Core minimal API) đứng giữa Web và engine Python `MVisionAIPlatform.VisionProcessing`. Kế hoạch và quyết định: [../docs/backend-plan.md](../docs/backend-plan.md). Trạng thái hiện tại: mốc B0 (khung solution, `/health/live`, correlation id); chưa gọi engine.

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
