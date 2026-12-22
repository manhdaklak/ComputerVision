# Kế hoạch Web (MVisionAIPlatform.Web)

Trạng thái: **bản đề xuất, chờ duyệt** (2026-12-16). Chưa có code Web trong repo. Web chỉ gọi backend C# theo [backend-plan.md](backend-plan.md), không bao giờ gọi engine Python.

## 1. Mục tiêu và phạm vi

Giao diện cho người vận hành ở chuyền: chọn mã hàng, đưa ảnh khay vào, xem ngay OK / NG / chụp lại, thấy được vật nào đã được đếm.

| Trong giai đoạn này | Để sau (phụ thuộc backend) |
|---|---|
| Kiểm tra một ảnh: chọn profile, chọn ảnh, xem kết luận và overlay | Lịch sử kiểm tra, thống kê tỉ lệ NG (cần DB) |
| Kiểm tra nhiều ảnh: bảng kết quả, xem chi tiết từng ảnh | Đăng nhập, phân quyền |
| Hiện lý do chụp lại (số đo chất lượng) | Quản lý profile, mã hàng, SKU |
| Trạng thái kết nối backend/engine | Video, camera, job bất đồng bộ |
| Thông báo lỗi tiếng Việt, có mã để tra log | Đa ngôn ngữ |

Web không làm xử lý ảnh: không tự đếm, không tự cắt khay. Chỉ hiển thị và vẽ đè từ toạ độ backend trả về.

## 2. Quyết định (cần duyệt)

Mọi thư viện dưới đây dùng giấy phép MIT (Playwright: Apache-2.0). Phiên bản: bản ổn định mới nhất lúc làm W0, kiểm lại giấy phép khi cài.

| # | Quyết định | Đề xuất | Phương án khác |
|---|---|---|---|
| WD1 | Nền tảng | React + TypeScript (strict) + Vite, Node LTS (ghi trong `.nvmrc` và `engines`), npm + `package-lock.json` | pnpm: nhanh hơn nhưng thêm một công cụ phải cài |
| WD2 | Thư viện giao diện | **Mantine** (có sẵn Dropzone, Table, Badge, Notifications; giao diện dày thông tin hợp cho nhà máy) | Tailwind + tự dựng component: linh hoạt hơn nhưng tốn công cho MVP |
| WD3 | Gọi API | **TanStack Query** cho trạng thái server; `openapi-typescript` sinh type từ OpenAPI của C#, `openapi-fetch` để gọi có kiểu | Viết tay type: dễ lệch với `ApiModels` |
| WD4 | Điều hướng | React Router, 3 trang | Không router: ổn nhưng không có URL riêng cho từng trang |
| WD5 | Vẽ overlay | **SVG** đè lên `<img>`, `viewBox = 0 0 image.width image.height` theo response, nên tự scale khi đổi kích thước | Canvas: nhanh hơn khi hàng nghìn vật, chưa cần |
| WD6 | Batch | Web chia file thành lô ≤ `maxBatchImages` và ≤ `maxBatchBytes`, gửi **lần lượt** từng lô, hiện tiến độ theo lô | Gửi một request lớn: dễ chạm giới hạn và timeout (xem rủi ro batch trong backend-plan mục 12) |
| WD7 | Test | Vitest + React Testing Library + MSW (API giả dùng fixture theo `ApiModels`); Playwright cho e2e ở W4 | Jest: chậm hơn và phải cấu hình thêm với Vite |
| WD8 | Gọi backend khi dev | Vite `server.proxy` chuyển `/api` và `/health` sang C# → không cần CORS khi dev. Production: cùng origin sau reverse proxy, hoặc CORS của C# (`Cors:AllowedOrigins`) | Gọi thẳng URL C# khi dev: phải bật CORS ngay |

## 3. Màn hình

### 3.1. Kiểm tra một ảnh (`/`)

1. Chọn profile (dropdown từ `GET /api/v1/inspection-profiles`). Hiện số lượng kỳ vọng. Nhớ lựa chọn gần nhất trong `localStorage`.
2. Kéo thả hoặc chọn một ảnh. Kiểm ngay ở trình duyệt theo `GET /api/v1/inspection-limits`: định dạng, dung lượng. Hiện ảnh xem trước.
3. Nút **Kiểm tra** (phím tắt Enter). Trong lúc chờ: khoá nút, hiện thời gian đã chờ, nút **Huỷ** (huỷ `fetch` bằng `AbortController`).
4. Kết quả:
   - **Kết luận lớn:** OK (xanh), NG (đỏ), Chụp lại (vàng), "Không có quy tắc" khi `verdict = null`. Kèm `actualCount / expectedCount`.
   - **Ảnh + overlay:** khung `bbox` cho từng vật, số thứ tự; bật/tắt overlay; phóng to. Có `polygon` thì vẽ đường viền.
   - **Chụp lại:** liệt kê tiêu chí không đạt từ `quality.failed` và số đo từ `quality.metrics`, kèm gợi ý (ảnh tối, mờ, khay không nằm trọn trong khung).
   - **Chi tiết kỹ thuật** (thu gọn mặc định): pipeline và version, thời gian xử lý, `correlationId`, `requestId`, `images[]` nếu có.
5. Nút **Kiểm tra ảnh tiếp**: giữ profile, xoá ảnh cũ.

### 3.2. Kiểm tra nhiều ảnh (`/batch`)

- Chọn profile, chọn nhiều ảnh. Kiểm từng file ở trình duyệt; file không hợp lệ hiện ngay trong bảng, không gửi đi.
- Gửi theo WD6. Hiện tiến độ ("Lô 2/4"). Có thể huỷ các lô chưa gửi.
- Bảng: tên file, kết luận, đếm / kỳ vọng, lỗi (nếu có). Tổng hợp OK / NG / Chụp lại / Lỗi từ `summary`.
- Bấm một dòng → khung chi tiết giống 3.1, dùng lại ảnh gốc trong bộ nhớ (`URL.createObjectURL`, thu hồi khi rời trang).
- Xuất bảng ra CSV ở phía trình duyệt (không cần backend).

### 3.3. Trạng thái hệ thống (chỉ báo trên thanh đầu trang)

Gọi `/health/ready` mỗi 30 giây: xanh khi backend và engine sẵn sàng, đỏ kèm lý do khi không. Không có trang riêng.

## 4. Hiển thị lỗi

Mọi lỗi từ backend là `ProblemDetails`. Web hiển thị theo `category`, không hiện `detail` thô.

| `category` | Thông báo | Hành động |
|---|---|---|
| `validation` | Theo `code`: ảnh không đọc được, ảnh quá lớn, sai định dạng, profile không còn | Chọn lại ảnh/profile |
| `unavailable`, `timeout`, `communication` | "Hệ thống xử lý ảnh đang bận hoặc không kết nối được" | Nút **Thử lại** khi `retryable = true` |
| `configuration` | "Cấu hình kiểm tra của mã hàng này đang sai, báo kỹ thuật" | Không cho thử lại |
| `processing`, `internal` | "Xử lý thất bại" | Báo kỹ thuật |

Mọi thông báo lỗi hiện `correlationId` (có nút sao chép) để tra log ở C# và engine. Lỗi mạng không có `ProblemDetails` (backend tắt) xử lý như `communication`.

## 5. Kết nối với backend

- **Type:** sinh `src/api/schema.d.ts` bằng `openapi-typescript` từ OpenAPI của C# (`/openapi/v1.json` có từ B2, file commit ở B4). Commit file sinh ra; script `npm run api:types`; test chống lệch so với file contract của C# sau B4.
- **Correlation:** mỗi thao tác Kiểm tra sinh `X-Correlation-ID = crypto.randomUUID()` (khớp regex của backend và engine). Batch dùng một id cho cả lượt, kèm số lô.
- **Toạ độ:** `bbox`, `centroid`, `polygon` là pixel của ảnh gốc sau khi xoay theo EXIF. Trình duyệt mặc định cũng xoay `<img>` theo EXIF (`image-orientation: from-image`), nên dùng thẳng `viewBox` theo `image.width/height`. **Chưa kiểm chứng** với ảnh điện thoại có EXIF xoay: phải có test ở W2.
- **TIFF:** backend nhận, nhưng đa số trình duyệt không hiển thị được. Với TIFF chỉ hiện kết quả và bảng, không có ảnh xem trước/overlay; ghi chú ngay trên giao diện.
- **Cấu hình:** `VITE_API_BASE_URL` (mặc định rỗng = cùng origin). Không có bí mật nào ở Web.

## 6. Cấu trúc thư mục

```
MVisionAIPlatform.Web/
├─ package.json, package-lock.json, .nvmrc
├─ vite.config.ts               # proxy /api, /health khi dev
├─ tsconfig.json                # strict
├─ eslint.config.js, .prettierrc
├─ index.html
├─ src/
│  ├─ main.tsx, App.tsx         # MantineProvider, QueryClientProvider, router
│  ├─ api/
│  │  ├─ schema.d.ts            # sinh từ OpenAPI của C#
│  │  ├─ client.ts              # openapi-fetch, header correlation, đọc ProblemDetails
│  │  └─ problem.ts             # ApiError (code, category, retryable, correlationId)
│  ├─ features/
│  │  ├─ inspection/            # InspectionPage, ResultPanel, VerdictBadge, OverlayView, QualityDetails
│  │  ├─ batch/                 # BatchPage, BatchTable, chunking.ts, csv.ts
│  │  └─ system/                # HealthIndicator
│  ├─ components/               # FileDrop, ErrorAlert (dùng chung từ 2 feature trở lên)
│  ├─ text/messages.ts          # chuỗi tiếng Việt, map code/category → thông báo
│  └─ test/                     # MSW handlers, fixtures theo ApiModels
└─ e2e/                         # Playwright (W4)
```

Test để cạnh file (`*.test.ts(x)`). Không tạo thư mục rỗng; không thêm state manager toàn cục (Redux, Zustand) khi TanStack Query và state của component là đủ.

## 7. Test

| Loại | Nội dung |
|---|---|
| Unit | Chia lô (`chunking.ts`) theo số ảnh và dung lượng; xuất CSV; đọc `ProblemDetails` → `ApiError`; map code/category → thông báo; scale toạ độ |
| Component (RTL + MSW) | Chọn profile → gửi ảnh → hiện OK/NG/Chụp lại; lỗi `retryable` có nút thử lại; huỷ khi đang chờ; overlay đúng số khung; batch có một file lỗi |
| E2E (W4) | Playwright chạy với C# + engine thật trên máy dev, ảnh tổng hợp; **chạy tay**, báo riêng |

Lệnh: `npm run lint`, `npm run typecheck`, `npm test`, `npm run build`. Báo kết quả tách rõ test với API giả (MSW) và test với backend thật.

## 8. Lộ trình

| Mốc | Nội dung | Phụ thuộc backend | Xong khi |
|---|---|---|---|
| **W0** | Khung Vite + TS strict, Mantine, router, TanStack Query, ESLint/Prettier, Vitest/RTL/MSW, proxy dev, thanh đầu trang + `HealthIndicator` | B0 (`/health/live`) hoặc MSW | lint, typecheck, test, build sạch |
| **W1** | Lớp API: sinh type, `client.ts`, `ApiError`, `messages.ts`; fixture MSW | B2 (`/openapi/v1.json`) | Type sinh được; unit test pass |
| **W2** | Trang kiểm tra một ảnh, overlay SVG, chi tiết chụp lại | B2 | Component test pass; thử với C# + engine thật (ảnh thường và ảnh có EXIF xoay) |
| **W3** | Trang batch: chia lô, tiến độ, bảng, chi tiết, CSV | B3 | Component test pass; thử thật với 30+ ảnh |
| **W4** | Playwright e2e, README chạy Web, hướng dẫn build/triển khai cùng C# | B4 | E2E chạy tay pass, ghi kết quả trong PR |
| Sau | Lịch sử, thống kê, đăng nhập, quản lý profile | Plan backend sau B4 | — |

W0 và W1 (với MSW) làm song song với B0–B2 được. Mỗi mốc một nhánh `feature/web-…` và một PR.

## 9. Rủi ro

| Rủi ro | Cách giảm |
|---|---|
| Overlay lệch với ảnh có EXIF xoay | Test riêng ở W2 với ảnh có EXIF orientation 6 và 8 |
| Ảnh lớn làm trình duyệt chậm | Xem trước bằng object URL, không đọc base64; giới hạn từ `inspection-limits` |
| Batch lâu, người dùng đóng tab | Cảnh báo `beforeunload` khi còn lô đang gửi; job bất đồng bộ ở giai đoạn sau |
| Type Web lệch với C# | Sinh type từ OpenAPI của C#, test chống lệch sau B4 |

## 10. Cần duyệt

WD1–WD8 ở mục 2, đặc biệt: WD2 (Mantine), WD5 (overlay SVG), WD6 (Web tự chia lô).
