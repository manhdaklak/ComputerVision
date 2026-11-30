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

## Cấu hình

Đọc từ biến môi trường tiền tố `VP_` hoặc file `.env` ở thư mục project (không commit).

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `VP_HOST` | `127.0.0.1` | Địa chỉ lắng nghe |
| `VP_PORT` | `8000` | Cổng |
| `VP_LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` / `CRITICAL` |
| `VP_LOG_FORMAT` | `json` | `json` (thu thập log) hoặc `text` (đọc trên terminal) |

## Lỗi

Mọi lỗi trả về `application/problem+json` (RFC 7807) có `code` ổn định và `request_id`. Lỗi 5xx chỉ trả thông điệp chung; nội dung chi tiết nằm trong log, tra theo `request_id`. Header `X-Request-ID` có trên mọi response; `X-Correlation-ID` được giữ nguyên nếu hợp lệ (`[A-Za-z0-9._:-]{1,128}`), nếu không sẽ thay bằng request id.

| code | HTTP |
|---|---|
| `REQUEST_INVALID`, `IMAGE_INVALID` | 422 |
| `OPERATION_FAILED`, `CONFIGURATION_INVALID`, `INTERNAL_ERROR` | 500 |
| `MODEL_UNAVAILABLE`, `BUSY` | 503 |
| `TIMEOUT` | 504 |
| `HTTP_<status>` | lỗi routing (404, 405…) |
