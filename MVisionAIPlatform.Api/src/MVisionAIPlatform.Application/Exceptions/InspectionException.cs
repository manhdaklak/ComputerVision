using MVisionAIPlatform.Shared.Enums;

namespace MVisionAIPlatform.Application.Exceptions;

/// <summary>Lỗi do C# tự phát hiện (request sai, profile cấu hình sai). <see cref="Exception.Message"/> an toàn để trả cho Web trừ khi là Configuration.</summary>
public sealed class InspectionException : Exception
{
    private InspectionException(string apiCode, ErrorCategory category, string message)
        : base(message)
    {
        ApiCode = apiCode;
        Category = category;
    }

    public string ApiCode { get; }

    public ErrorCategory Category { get; }

    public static InspectionException RequestInvalid(string message) =>
        new(ErrorCodes.RequestInvalid, ErrorCategory.Validation, message);

    public static InspectionException ImageTooLarge(string message) =>
        new(ErrorCodes.ImageTooLarge, ErrorCategory.Validation, message);

    public static InspectionException BatchTooLarge(string message) =>
        new(ErrorCodes.BatchTooLarge, ErrorCategory.Validation, message);

    /// <summary>Thông điệp chỉ để ghi log: có thể chứa tên slot, id bước.</summary>
    public static InspectionException ProfileMisconfigured(string message) =>
        new(ErrorCodes.ProfileMisconfigured, ErrorCategory.Configuration, message);
}
