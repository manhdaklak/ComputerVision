using System.Text.Json;
using MVisionAIPlatform.Shared.Enums;

namespace MVisionAIPlatform.Application.Exceptions;

/// <summary>Lỗi khi gọi engine, đã phân loại theo bảng mục 6 của plan.</summary>
public sealed class VisionEngineException : Exception
{
    public const string ImageQualityCode = "IMAGE_QUALITY";
    public const string TrayNotFoundCode = "TRAY_NOT_FOUND";

    public VisionEngineException(
        string apiCode,
        ErrorCategory category,
        bool retryable,
        string message,
        string? engineCode = null,
        int? engineStatus = null,
        string? engineRequestId = null,
        IReadOnlyDictionary<string, JsonElement>? details = null,
        Exception? innerException = null)
        : base(message, innerException)
    {
        ApiCode = apiCode;
        Category = category;
        Retryable = retryable;
        EngineCode = engineCode;
        EngineStatus = engineStatus;
        EngineRequestId = engineRequestId;
        Details = details;
    }

    /// <summary>Mã trả cho Web.</summary>
    public string ApiCode { get; }

    public ErrorCategory Category { get; }

    public bool Retryable { get; }

    /// <summary>Mã gốc của engine; <c>null</c> khi lỗi xảy ra phía C# (timeout, không kết nối).</summary>
    public string? EngineCode { get; }

    public int? EngineStatus { get; }

    public string? EngineRequestId { get; }

    /// <summary>Trường <c>details</c> của engine, ví dụ <c>failed</c> và <c>metrics</c> của IMAGE_QUALITY.</summary>
    public IReadOnlyDictionary<string, JsonElement>? Details { get; }

    /// <summary>Ảnh không dùng được nhưng không phải lỗi hệ thống: B2 đổi thành verdict Retake.</summary>
    public bool IsRetake => EngineCode is ImageQualityCode or TrayNotFoundCode;
}
