# Chạy VisionProcessing trên Kaggle

Mục tiêu: clone repo trong một notebook Kaggle, dựng môi trường giống máy dev (Python 3.13 qua `uv`), chạy toàn bộ test, rồi benchmark trên GPU khi đã có model.

> **Trạng thái:** các bước dưới đây **chưa được chạy thử trên Kaggle**. Lần chạy đầu cần kiểm chứng ba điểm:
> 1. Kaggle có cho `uv python install` tải Python 3.13 về hay không (cần bật Internet).
> 2. `onnxruntime-gpu` bản 1.32 có khớp với CUDA của Kaggle hay không.
> 3. Hai script `scripts/bootstrap.sh` và `scripts/uv.sh` chạy đúng trên Linux (mới chỉ viết, chưa chạy).

## 0. Chuẩn bị notebook

- **Settings → Internet: On.** Bắt buộc để clone repo và tải package.
- **Accelerator:** chỉ cần GPU khi chạy model ONNX. Toàn bộ test hiện tại chạy trên CPU.
- **Repo private:** tạo một GitHub fine-grained token chỉ có quyền đọc repo này, lưu trong **Add-ons → Secrets** với tên `GITHUB_TOKEN`. Không dán token trực tiếp vào notebook.

## 1. Clone và dựng môi trường

```python
# Cell 1: clone (repo private đọc token từ Kaggle Secrets)
from kaggle_secrets import UserSecretsClient
import subprocess

token = UserSecretsClient().get_secret("GITHUB_TOKEN")
repo = "github.com/<owner>/<repo>.git"  # thay bằng repo của bạn
subprocess.run(["git", "clone", "--depth", "1", f"https://{token}@{repo}", "/kaggle/working/cv"], check=True)
```

```bash
# Cell 2: dựng môi trường trong thư mục project (không đụng Python của Kaggle)
%%bash
cd /kaggle/working/cv/MVisionAIPlatform.VisionProcessing
chmod +x scripts/*.sh
scripts/bootstrap.sh
```

## 2. Chạy test

```bash
%%bash
cd /kaggle/working/cv/MVisionAIPlatform.VisionProcessing
scripts/uv.sh run pytest -q -W error
```

Kết quả mong đợi: toàn bộ test pass, giống máy dev. Nếu test fail trên Linux mà pass trên Windows, khả năng cao là khác biệt phiên bản OpenCV/codec. Hãy gửi output về để phân tích.

## 3. Benchmark trên dataset

Upload dataset lên Kaggle (Add data). Thư mục dataset gồm ảnh và `labels.json`, định dạng xem README mục M4.

```bash
%%bash
cd /kaggle/working/cv/MVisionAIPlatform.VisionProcessing
scripts/uv.sh run vision-benchmark \
  --dataset /kaggle/input/<dataset> \
  --pipeline count-parts \
  --output /kaggle/working/reports/count-parts.json
```

File JSON trong `/kaggle/working/reports/` là thứ cần mang về để so sánh các pipeline (tải từ tab Output của notebook).

## 4. Model ONNX trên GPU

Training (RF-DETR, anomalib…) chạy trong môi trường Python mặc định của Kaggle, **không** chạy trong venv của engine. Export model sang ONNX, rồi:

```bash
%%bash
cd /kaggle/working/cv/MVisionAIPlatform.VisionProcessing
mkdir -p config/models
cp /kaggle/working/export/parts.onnx config/models/
sha256sum config/models/parts.onnx   # điền vào trường sha256 của config/models/parts.yaml

# Thay onnxruntime (CPU) bằng bản GPU trong venv của engine
scripts/uv.sh pip uninstall onnxruntime
scripts/uv.sh pip install "onnxruntime-gpu==1.32.*"

export VP_ONNX_PROVIDERS='["CUDAExecutionProvider", "CPUExecutionProvider"]'
scripts/uv.sh run --no-sync vision-benchmark --dataset /kaggle/input/<dataset> \
  --pipeline detect-parts --output /kaggle/working/reports/detect-parts.json
```

- Dùng `--no-sync` để `uv` không cài lại `onnxruntime` bản CPU theo lockfile.
- Muốn biết model có thực sự chạy trên GPU hay không, xem log `model loaded`: trường `providers` phải có `CUDAExecutionProvider`. Nếu provider đó không khả dụng, engine tự lùi về CPU mà không báo lỗi.
- Trước khi tin kết quả detection, cần đối chiếu output của model với `output_format` trong spec. Kiểm tra bằng cách xem `onnxruntime.InferenceSession(path).get_outputs()`: YOLO là một tensor `[1, 4+C, N]`; DETR là boxes `[1, N, 4]` cộng logits `[1, N, C]`.

## 5. Phân tích kết quả cùng Claude

Mang về các file `reports/*.json` cùng vài ảnh mà pipeline đếm sai (xem `per_image`). Claude dùng chúng để so sánh pipeline và đề xuất tham số. Độ chính xác phải tính trên nhãn do người gán; nhận xét của Claude khi nhìn ảnh không thay được ground truth.
