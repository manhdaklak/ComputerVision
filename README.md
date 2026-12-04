# ComputerVision

Nền tảng thị giác máy cho kiểm tra hàng hoá trong sản xuất (MVisionAIPlatform).

| Thành phần | Mô tả |
|---|---|
| [MVisionAIPlatform.VisionProcessing](MVisionAIPlatform.VisionProcessing/README.md) | Engine Python xử lý ảnh, có HTTP API và contract OpenAPI để backend C# gọi. Tính năng: đếm hàng, kiểm tra khay và từng ô, phát hiện lỗi, chạy model ONNX (RF-DETR) |
| [docs/](docs/) | Kiến trúc, thiết kế kiểm tra khay, đánh giá tính năng, hướng dẫn chạy trên Kaggle |

Bắt đầu: xem [CONTRIBUTING.md](CONTRIBUTING.md) để nắm quy tắc làm việc chung và các lệnh dựng môi trường, chạy test.
