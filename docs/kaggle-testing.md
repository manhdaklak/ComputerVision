# Chạy test, benchmark và train model trên Kaggle

Hướng dẫn này đi từ đầu đến cuối trong một notebook Kaggle:

1. Đưa code lên Kaggle.
2. Dựng môi trường engine (Python 3.13 qua `uv`) và chạy toàn bộ test.
3. Benchmark và nghiệm thu trên bộ ảnh có nhãn.
4. Train RF-DETR trên GPU, rồi chạy model đó trong engine.

> **Trạng thái (2026-12-04):** các bước này **chưa chạy thử trên Kaggle**; trên máy Windows thì toàn bộ đã chạy được. Lần chạy đầu trên Kaggle cần để ý ba điểm, cách xử lý ở mục 8:
> - `uv python install` có tải được Python 3.13 không;
> - `onnxruntime-gpu` 1.32 có khớp CUDA của Kaggle không;
> - hai script `.sh` có chạy đúng trên Linux không.

> **Google Colab (đã chạy được, 2026-12-16):** không cần xác minh số điện thoại, Internet bật sẵn, có GPU T4 miễn phí theo hạn mức. Các bước giống hệt bên dưới, chỉ đổi `/kaggle/working` thành `/content`. Code đưa lên bằng file zip từ `git archive`, upload qua bảng **Tệp**, nên không cần token GitHub. Một ô là đủ:
>
> ```python
> import zipfile; zipfile.ZipFile('/content/vision-src.zip').extractall('/content/cv')
> !cd /content/cv/MVisionAIPlatform.VisionProcessing && chmod +x scripts/*.sh && scripts/bootstrap.sh 2>&1 | tail -15
> !cd /content/cv/MVisionAIPlatform.VisionProcessing && scripts/uv.sh run pytest -q -W error > /content/pytest.txt 2>&1; tail -30 /content/pytest.txt
> ```
>
> Máy Colab không có `python3-venv` (Kaggle có thể cũng vậy); từ bản này `bootstrap.sh` tự chuyển sang cài `uv` bằng `pip --target`. Muốn dùng GPU: **Thời gian chạy → Thay đổi loại thời gian chạy → T4 GPU**.

Mỗi khối code dưới đây là **một cell** trong notebook. Cell bắt đầu bằng `%%bash` là cell shell; cell còn lại là Python.

## 0. Chuẩn bị notebook

- **Settings → Internet: On.** Bắt buộc, để tải `uv`, Python 3.13 và các package. Kaggle có thể yêu cầu xác minh số điện thoại trước khi cho bật Internet.
- **Settings → Accelerator:**
  - Chạy test và benchmark pipeline truyền thống (mục 2–3) thì chọn **None**, tức CPU là đủ.
  - Train model (mục 5–6) thì chọn **GPU T4 x2** hoặc **GPU P100**.
  - GPU có hạn mức giờ dùng mỗi tuần, nên chỉ bật khi cần train.
- **Thư mục:**
  - `/kaggle/input/...` chỉ đọc; dữ liệu bạn đưa lên nằm ở đây.
  - `/kaggle/working` ghi được; mọi kết quả cần mang về phải để ở đây.

## 1. Đưa code lên Kaggle

Có hai cách. Cách B (clone từ GitHub) tiện hơn khi code thay đổi thường xuyên, vì chỉ cần chạy lại cell; cách A không cần token.

**Cách A: zip từ máy dev.** Chạy tại thư mục gốc repo:

```powershell
git archive --format=zip -o vision-src.zip HEAD
```

- Lệnh `git archive` chỉ lấy các file đã commit. Nó không lấy `.venv`, `.tools`, ảnh dữ liệu hay file `.onnx`, nên file zip nhỏ và không lẫn bí mật.
- Trên Kaggle: **Create → New Dataset**, upload `vision-src.zip`, đặt tên `vision-src`.
- Trong notebook: **Add Input** → chọn dataset `vision-src`.
- Mỗi lần sửa code thì tạo zip mới và bấm **New Version** cho dataset này.

```bash
%%bash
# Cell 1A: chép code sang thư mục ghi được.
# Kaggle tự giải nén file zip; kiểm tra đường dẫn thật bằng: ls /kaggle/input/vision-src
rm -rf /kaggle/working/cv
cp -r /kaggle/input/vision-src /kaggle/working/cv
ls /kaggle/working/cv
```

**Cách B: clone từ GitHub private** (repo `manhdaklak/ComputerVision`):
- Tạo một GitHub fine-grained token **chỉ có quyền đọc** repo này: GitHub → Settings → Developer settings → Fine-grained tokens → Repository access: chỉ chọn `ComputerVision` → Permissions: Contents = Read-only.
- Lưu token vào **Add-ons → Secrets** với tên `GITHUB_TOKEN`. Không dán token thẳng vào notebook.

```python
# Cell 1B
from kaggle_secrets import UserSecretsClient
import subprocess

token = UserSecretsClient().get_secret("GITHUB_TOKEN")
repo = "github.com/manhdaklak/ComputerVision.git"
subprocess.run(["git", "clone", "--depth", "1", f"https://{token}@{repo}", "/kaggle/working/cv"], check=True)
```

## 2. Dựng môi trường engine và chạy test

```bash
%%bash
# Cell 2: chỉ cài vào thư mục project, không đụng Python của Kaggle
cd /kaggle/working/cv/MVisionAIPlatform.VisionProcessing
chmod +x scripts/*.sh
scripts/bootstrap.sh
```

Script này cài `uv` vào `.tools/uv-env`, tải Python 3.13, rồi cài đúng phiên bản các package theo `uv.lock` vào `.venv`.

```bash
%%bash
# Cell 3: toàn bộ test
cd /kaggle/working/cv/MVisionAIPlatform.VisionProcessing
scripts/uv.sh run pytest -q -W error
```

- **Kết quả mong đợi:** mọi test đều pass (499 test sau khi thêm `count-loose`), mất khoảng 30–60 giây.
- **Test fail trên Linux nhưng pass trên Windows:** khả năng cao do khác biệt OpenCV/codec. Lưu output vào file và mang về để phân tích:

  ```bash
  %%bash
  cd /kaggle/working/cv/MVisionAIPlatform.VisionProcessing
  scripts/uv.sh run pytest -q -W error > /kaggle/working/pytest.txt 2>&1; tail -30 /kaggle/working/pytest.txt
  ```

- **Chỉ chạy một nhóm test:**
  - `scripts/uv.sh run pytest -q tests/algorithms/test_tray.py`
  - `scripts/uv.sh run pytest -q -k pockets`

## 3. Benchmark và nghiệm thu trên ảnh có nhãn

Upload bộ ảnh thành một Kaggle Dataset, gồm các ảnh và `labels.json`. Định dạng nhãn xem README, phần "Đánh giá pipeline (M4)" và "Nghiệm thu trên ảnh thật (T3)". Sau đó **Add Input** dataset đó vào notebook.

```bash
%%bash
# Cell 4: một pipeline, có kết luận PASS/FAIL theo tiêu chí nghiệm thu
cd /kaggle/working/cv/MVisionAIPlatform.VisionProcessing
mkdir -p /kaggle/working/reports
scripts/uv.sh run vision-benchmark \
  --dataset /kaggle/input/<dataset-anh> \
  --pipeline count-tray \
  --output /kaggle/working/reports/count-tray.json
```

```bash
%%bash
# Cell 5: thử nhiều bộ params trong một lượt, in dòng "best:"
cd /kaggle/working/cv/MVisionAIPlatform.VisionProcessing
scripts/uv.sh run vision-benchmark \
  --dataset /kaggle/input/<dataset-anh> \
  --pipeline count-pockets \
  --grid '{"threshold": {"min_contrast": [15, 25, 35]}, "pockets": {"min_fill": [0.05, 0.1]}}' \
  --output /kaggle/working/reports/count-pockets-grid.json
```

Các tuỳ chọn hay dùng:
- `--strict`: trả exit code 1 nếu không lượt nào PASS. Khi đó cell báo lỗi, tiện để bắt lỗi khi chạy lại cả notebook.
- `--min-images`, `--min-exact`, `--max-reject`, `--max-p95-ms`: đổi ngưỡng nghiệm thu khi bộ ảnh còn ít, ví dụ đang thử với 30 ảnh.
- Kiểm tra latency trên phần cứng giống máy chạy thật. CPU của Kaggle khác CPU nhà máy, nên chỉ dùng latency đo ở đây để so sánh các pipeline với nhau.

## 4. Gắn nhãn nhanh bằng nhãn nháp

Khi có ảnh mới mà chưa có `labels.json`:

```bash
%%bash
cd /kaggle/working/cv/MVisionAIPlatform.VisionProcessing
mkdir -p /kaggle/working/draft
scripts/uv.sh run vision-prelabel \
  --images /kaggle/input/<anh-chua-gan-nhan> \
  --pipeline count-pockets \
  --output /kaggle/working/draft/labels.draft.json
```

Tải `labels.draft.json` về và **sửa từng dòng theo ảnh**, rồi đổi tên thành `labels.json` và upload lại cùng bộ ảnh. Nếu bỏ qua bước sửa, benchmark chỉ đo pipeline với chính nó.

## 5. Train RF-DETR trên GPU

Cần bộ ảnh có nhãn **khung** (`objects` với `bbox`); nhãn chỉ có `count` hoặc `pockets` không train được detector. Bật **Accelerator: GPU**.

```bash
%%bash
# Cell 6: chuyển labels.json sang COCO (chạy bằng venv của engine)
cd /kaggle/working/cv/MVisionAIPlatform.VisionProcessing
rm -rf /kaggle/working/parts-coco
scripts/uv.sh run vision-dataset-coco \
  --dataset /kaggle/input/<dataset-co-bbox> \
  --output /kaggle/working/parts-coco \
  --valid 0.2 --test 0.1
```

```bash
%%bash
# Cell 7: cài RF-DETR vào Python mặc định của Kaggle (đã có sẵn PyTorch GPU), KHÔNG phải venv của engine
pip install -q -r /kaggle/working/cv/MVisionAIPlatform.VisionProcessing/training/requirements.txt
python -c "import torch, rfdetr; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

Dòng in ra phải là `cuda: True`. Nếu ra `False`, kiểm tra lại Accelerator đã bật GPU chưa.

```bash
%%bash
# Cell 8: train, export ONNX, sinh spec cho engine
cd /kaggle/working/cv/MVisionAIPlatform.VisionProcessing
python training/train_rfdetr.py \
  --data /kaggle/working/parts-coco \
  --model-id parts --size small \
  --epochs 50 --batch-size 8 --grad-accum 2 --workers 2 --device cuda \
  --output /kaggle/working/runs/parts
```

- **Kết quả:** `/kaggle/working/runs/parts/parts.onnx` và `parts.yaml` (spec có checksum, kích thước đầu vào, chuẩn hoá ảnh và nhãn). Checkpoint và log nằm trong `runs/parts/train/`.
- **Chọn cỡ model:** `nano` nhanh nhất, `small` là điểm khởi đầu hợp lý, `medium`/`large` chính xác hơn nhưng chậm hơn khi chạy trên CPU ở nhà máy. Script chỉ cho chọn các cỡ có weights Apache-2.0.
- **Thiếu bộ nhớ GPU (CUDA out of memory):** giảm `--batch-size` (8 → 4 → 2) và tăng `--grad-accum` để giữ nguyên batch hiệu dụng (batch × grad-accum ≈ 16).
- **Sợ hết giờ phiên:** chạy thử `--epochs 2` trước để đo thời gian một epoch, rồi mới đặt số epoch thật.
- Nên bấm **Save Version → Save & Run All (Commit)** cho lượt train dài. Notebook chạy nền và giữ lại `/kaggle/working` làm Output, kể cả khi bạn đóng trình duyệt.

## 6. Chạy model vừa train trong engine (GPU) và benchmark

```bash
%%bash
# Cell 9: đưa model vào engine và tạo pipeline dùng model
cd /kaggle/working/cv/MVisionAIPlatform.VisionProcessing
mkdir -p config/models
cp /kaggle/working/runs/parts/parts.onnx /kaggle/working/runs/parts/parts.yaml config/models/
cat > config/pipelines/detect-parts.yaml <<'EOF'
id: detect-parts
version: 1
description: Count parts with the RF-DETR model 'parts'.
steps:
  - id: detect
    op: detect.onnx@1
    params: { model_id: parts, confidence: 0.5 }
EOF
```

```bash
%%bash
# Cell 10: đổi onnxruntime CPU sang GPU trong venv của engine, rồi benchmark
cd /kaggle/working/cv/MVisionAIPlatform.VisionProcessing
scripts/uv.sh pip uninstall onnxruntime
scripts/uv.sh pip install "onnxruntime-gpu==1.32.*"
export VP_ONNX_PROVIDERS='["CUDAExecutionProvider", "CPUExecutionProvider"]'
scripts/uv.sh run --no-sync vision-benchmark \
  --dataset /kaggle/input/<dataset-co-bbox> \
  --pipeline detect-parts \
  --grid '{"detect": {"confidence": [0.3, 0.5, 0.7]}}' \
  --output /kaggle/working/reports/detect-parts.json
```

- Bắt buộc dùng `--no-sync`. Không có nó, `uv` sẽ cài lại `onnxruntime` bản CPU theo lockfile.
- **Kiểm tra model có thật sự chạy trên GPU:** trong log `model loaded`, trường `providers` phải có `CUDAExecutionProvider`. Nếu provider đó không dùng được, engine tự lùi về CPU mà **không báo lỗi**; khi đó xem mục 8.
- Benchmark trên **chính tập ảnh đã dùng để train** sẽ cho kết quả đẹp hơn thực tế. Hãy đo trên ảnh không có trong `train/`, ví dụ phần `test/` mà bước COCO đã tách ra (cần `labels.json` riêng cho các ảnh đó), hoặc trên một bộ ảnh chụp ở ca khác.
- **Muốn đo latency trên CPU** (giống máy nhà máy không có GPU): bỏ qua Cell 10 và không đặt `VP_ONNX_PROVIDERS`.

## 7. Mang kết quả về

- **Lưu kết quả:** bấm **Save Version**. Sau đó toàn bộ `/kaggle/working` xuất hiện ở tab **Output** của notebook và tải về được.
- **Những thứ cần mang về:**
  - `reports/*.json`: so sánh pipeline, các lượt `--grid`, kết luận nghiệm thu;
  - `runs/parts/parts.onnx` và `parts.yaml`: chép vào `config/models` trên máy engine; file `.onnx` không commit vào git;
  - `pytest.txt`, nếu có test fail;
  - vài ảnh mà pipeline đếm sai, lấy từ `per_image` trong report.
- **Phân tích cùng Claude:** gửi các file này cho Claude để so sánh và đề xuất params. Độ chính xác phải tính trên nhãn do người gán; Claude nhìn ảnh không thay được ground truth.

## 8. Lỗi thường gặp

| Hiện tượng | Nguyên nhân thường gặp | Cách xử lý |
|---|---|---|
| `bootstrap.sh`: lỗi tải uv/Python, `Could not resolve host` | Chưa bật Internet | Settings → Internet: On, chạy lại Cell 2 |
| `Permission denied` khi chạy `scripts/*.sh` | Mất quyền thực thi khi chép/giải nén | `chmod +x scripts/*.sh` |
| `uv python install` không tải được 3.13 | Mạng hoặc chính sách của Kaggle | Chạy lại; nếu vẫn lỗi, gửi output về. Engine yêu cầu đúng Python 3.13 |
| Log `model loaded` không có `CUDAExecutionProvider` | `onnxruntime-gpu` không khớp CUDA/cuDNN của Kaggle | Chạy `scripts/uv.sh run --no-sync python -c "import onnxruntime as o; print(o.get_available_providers())"`. Thử bản `onnxruntime-gpu` khác; nếu vẫn không được, benchmark trên CPU |
| `CUDA out of memory` khi train | Batch quá lớn với GPU | Giảm `--batch-size`, tăng `--grad-accum` |
| `vision-dataset-coco`: "No image in the dataset has boxes" | Nhãn chỉ có `count`/`pockets` | Cần gắn khung (`objects` + `bbox`) cho ảnh dùng để train |
| `vision-dataset-coco`: "is not empty" | Thư mục output đã có từ lần chạy trước | Xoá thư mục đó (Cell 6 đã có `rm -rf`) hoặc chọn tên mới |
| `pip install` báo xung đột phiên bản | Gói `rfdetr` nâng cấp `transformers`/`torch` của Kaggle | Chấp nhận được, vì môi trường Kaggle chỉ dùng cho lượt train này; engine vẫn dùng venv riêng |
| Phiên bị ngắt giữa lúc train | Hết giờ phiên hoặc hạn mức GPU | Dùng Save & Run All (Commit); giảm epoch hoặc dùng `--size nano` |
