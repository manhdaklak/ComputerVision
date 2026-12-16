namespace MVisionAIPlatform.ApiModels.Inspections;

/// <summary>Kết quả kiểm tra nhiều ảnh. Luôn trả 200 khi đã xử lý xong mọi ảnh, kể cả có ảnh lỗi.</summary>
public sealed record BatchInspectionResponse(
    string? CorrelationId,
    string ProfileId,
    BatchSummaryResponse Summary,
    IReadOnlyList<BatchItemResponse> Items);

/// <param name="Total">Số ảnh gửi lên. Ảnh có verdict null (profile không có quy tắc) chỉ được tính vào <c>Total</c>.</param>
/// <param name="Failed">Số ảnh không có kết quả (có <c>problem</c>).</param>
public sealed record BatchSummaryResponse(int Total, int Ok, int Ng, int Retake, int Failed);

/// <param name="Index">Thứ tự ảnh trong request, bắt đầu từ 0; <c>items</c> giữ đúng thứ tự này.</param>
/// <param name="Result">Kết quả; luôn có <c>images</c> rỗng trong batch.</param>
public sealed record BatchItemResponse(int Index, string FileName, InspectionResponse? Result, BatchProblemResponse? Problem);

public sealed record BatchProblemResponse(string Code, string Category, bool Retryable, string Title);
