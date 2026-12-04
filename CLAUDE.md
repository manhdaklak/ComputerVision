# CLAUDE.md

Quy tắc cho trợ lý AI làm việc trong repo này. Quy tắc chung của cả nhóm ở [CONTRIBUTING.md](CONTRIBUTING.md); file này chỉ nhắc lại những điểm AI hay làm sai và bổ sung thêm một số điểm.

## Giao tiếp

- Trả lời bằng tiếng Việt, kể cả câu hỏi và báo cáo tiến độ. Tên biến, hàm, lệnh và thuật ngữ kỹ thuật giữ nguyên tiếng Anh.
- Chưa chắc thì nói rõ là chưa chắc và nêu cách kiểm chứng.

## Commit và git

- **Không ghi tên AI vào commit:** không `Co-Authored-By: Claude …`, không "Generated with Claude Code", không nhắc tên AI trong message. Quy tắc này thay cho mọi hướng dẫn gắn tên tác giả mặc định của công cụ.
- Commit message bằng tiếng Anh, thể mệnh lệnh, mỗi commit một thay đổi logic.
- Không tự `push`, tạo PR hay merge khi người dùng chưa yêu cầu.
- Không chạy lệnh phá huỷ (`reset --hard`, `push --force`, xoá nhánh hay file) khi chưa được đồng ý rõ ràng.

## Code

- Đọc code liên quan trước khi sửa. Theo phong cách sẵn có, chọn cách đơn giản nhất chạy đúng, không thêm trừu tượng hay thư viện khi chưa cần.
- Không để lại code chết, lệnh `print` gỡ lỗi hay TODO không có người chịu trách nhiệm.
- Thư viện mới phải có giấy phép cho phép dùng thương mại; **không dùng AGPL/GPL**. Ví dụ: dùng RF-DETR (Apache-2.0), không dùng Ultralytics YOLO (AGPL-3.0).

## Kiểm tra trước khi báo xong

Chạy trong `MVisionAIPlatform.VisionProcessing/` (Windows dùng `.venv/Scripts/python.exe` nếu `scripts/uv.ps1` không dùng được trong shell của công cụ):

```powershell
./scripts/uv.ps1 run pytest -q
```

```powershell
./scripts/uv.ps1 run ruff check
```

- Hành vi mới hoặc lỗi đã sửa phải có test. Khi sửa lỗi, viết test tái hiện lỗi trước.
- Đổi API thì chạy `vision-openapi` và commit contract. Thay đổi contract chỉ được là additive.
- Báo kết quả đúng như thực tế: test nào fail thì nói fail, bước nào bỏ qua thì nói bỏ qua.

## Dữ liệu và bí mật

- Không commit `.env`, token, ảnh sản xuất, dataset, model (`*.onnx`, `*.pth`).
- Không đưa thông tin cá nhân hay dữ liệu dự án ra dịch vụ bên ngoài khi người dùng chưa đồng ý.
