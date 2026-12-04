# Quy tắc làm việc chung

Áp dụng cho mọi người (và mọi trợ lý AI) làm việc trên repo này. Mục tiêu: code chạy đúng trong sản xuất, ai cũng dựng lại được môi trường, và lịch sử git đọc được.

## 1. Cấu trúc repo

| Thư mục | Nội dung |
|---|---|
| `MVisionAIPlatform.VisionProcessing/` | Engine xử lý ảnh (Python 3.13, FastAPI, OpenCV, ONNX Runtime). Hướng dẫn chi tiết ở [README](MVisionAIPlatform.VisionProcessing/README.md). |
| `MVisionAIPlatform.VisionProcessing/contracts/openapi.json` | Contract API cho backend C# (sinh client bằng NSwag). |
| `MVisionAIPlatform.VisionProcessing/config/pipelines/` | Pipeline YAML có version. |
| `MVisionAIPlatform.VisionProcessing/training/` | Script train model (RF-DETR), chạy ngoài engine. |
| `docs/` | Kiến trúc, thiết kế kiểm tra khay, đánh giá tính năng, hướng dẫn Kaggle. |

## 2. Môi trường và lệnh

Mọi toolchain nằm trong thư mục project (`.tools/`, `.venv/`), không cài vào hệ thống. Chạy trong `MVisionAIPlatform.VisionProcessing/`:

| Việc | Windows (PowerShell) | Linux / Kaggle |
|---|---|---|
| Dựng môi trường (một lần) | `./scripts/bootstrap.ps1` | `scripts/bootstrap.sh` |
| Chạy test | `./scripts/uv.ps1 run pytest -q` | `scripts/uv.sh run pytest -q` |
| Lint và format | `./scripts/uv.ps1 run ruff check` và `./scripts/uv.ps1 run ruff format` | `scripts/uv.sh run ruff check` và `scripts/uv.sh run ruff format` |
| Sinh lại contract API | `./scripts/uv.ps1 run vision-openapi` | `scripts/uv.sh run vision-openapi` |
| Chạy server | `./scripts/uv.ps1 run vision-processing` | `scripts/uv.sh run vision-processing` |

Không thêm thư viện mới khi chưa cần. Nếu cần thêm thì kiểm tra trước nguồn gốc, giấy phép (ưu tiên MIT/BSD/Apache-2.0; **không dùng AGPL/GPL** trong engine) và mức độ được duy trì. Sau đó thêm vào `pyproject.toml` và commit cả `uv.lock`.

## 3. Nhánh và pull request

- `main` luôn chạy được: test pass, lint sạch.
- Không push thẳng lên `main`. Mỗi việc làm trên một nhánh riêng, đặt tên theo loại việc:
  - `feature/<mô-tả-ngắn>` cho tính năng mới;
  - `fix/<mô-tả-ngắn>` cho sửa lỗi;
  - `docs/<mô-tả-ngắn>` cho tài liệu.
- Mở pull request vào `main`. Mô tả PR phải nêu:
  1. **Mục đích:** thay đổi gì, vì sao.
  2. **Cách kiểm tra:** lệnh đã chạy, kết quả, dữ liệu đã dùng.
  3. **Rủi ro:** điểm có thể hỏng, ảnh hưởng tới contract hay pipeline đang chạy.
- Ít nhất một người khác review rồi mới merge.
- Không `push --force` lên nhánh dùng chung. Không xoá nhánh của người khác.

## 4. Commit

- Mỗi commit là một thay đổi logic.
- Message viết bằng tiếng Anh, ở thể mệnh lệnh, nêu mục đích. Ví dụ: `Add pocket-state labels to the benchmark`.
- Tác giả commit là người chịu trách nhiệm về thay đổi. **Không ghi tên công cụ AI vào commit**: không thêm `Co-Authored-By` của AI, không thêm dòng "Generated with …".
- Không commit bí mật (token, mật khẩu, khoá API), file `.env`, ảnh hay dữ liệu sản xuất, model (`*.onnx`, `*.pth`).

## 5. Test

- Mỗi hành vi mới và mỗi lỗi đã sửa đều có test đi kèm. Khi sửa lỗi, viết test tái hiện lỗi trước rồi mới sửa.
- Test phải xác định: không phụ thuộc thời gian, mạng hay thứ tự chạy. Ảnh test được sinh tổng hợp trong `tests/synthetic.py`.
- Trước khi push: `pytest -q` pass và `ruff check` sạch.
- Test đang fail sẵn thì báo cho cả nhóm. Không xoá test, không `skip` cho qua.
- Số đo độ chính xác trên ảnh thật lấy từ `vision-benchmark` với nhãn do người gán. Nhãn nháp từ `vision-prelabel` phải được người kiểm tra lại.

## 6. Contract API và pipeline

- **Contract (`contracts/openapi.json`):** chỉ được thay đổi kiểu additive, tức là thêm trường hoặc thêm endpoint. Đổi tên, xoá trường hay đổi kiểu dữ liệu là thay đổi phá vỡ, phải thống nhất với nhóm backend C# trước. Sau khi đổi API, chạy `vision-openapi` và commit file contract; có test bắt lỗi khi contract bị lệch.
- **Pipeline YAML:** pipeline đang dùng trong sản xuất thì không sửa tại chỗ. Muốn đổi params, tạo bản mới với `version` tăng lên, và ghi trong mô tả PR lý do đổi cùng kết quả benchmark trước và sau.
- **Model:** file `.onnx` được phân phối ngoài git, ví dụ qua Kaggle Dataset hoặc ổ chung. Spec `config/models/*.yaml` phải có `sha256`, để file model bị tráo không âm thầm làm đổi kết quả.

## 7. Dữ liệu và bảo mật

- Ảnh sản xuất và dataset không đưa lên git. Chia sẻ qua nơi lưu trữ có phân quyền.
- Token chỉ cấp quyền tối thiểu, ví dụ GitHub fine-grained token chỉ có quyền đọc. Trên Kaggle, token để trong Secrets, không dán vào notebook.
- Không in ra log, không ghi vào report các thông tin nhạy cảm.
- Không tắt kiểm tra TLS hay xác thực để "cho chạy được".

## 8. Dùng trợ lý AI (Claude Code và công cụ khác)

- Trợ lý AI tuân theo [CLAUDE.md](CLAUDE.md) và các quy tắc trong file này.
- Code do AI viết được review và test như code do người viết. Người commit chịu trách nhiệm về code đó.
- AI không tự push, không tự merge, không tự xoá dữ liệu hay nhánh khi chưa có người đồng ý.
