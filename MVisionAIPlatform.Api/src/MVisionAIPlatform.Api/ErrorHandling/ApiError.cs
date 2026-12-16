using MVisionAIPlatform.Application.Exceptions;
using MVisionAIPlatform.Shared.Enums;

namespace MVisionAIPlatform.Api.ErrorHandling;

/// <summary>Lỗi đã phân loại để trả cho Web (plan mục 6).</summary>
/// <param name="Detail">Thông điệp an toàn để lộ ra Web.</param>
public sealed record ApiError(
    int Status,
    string Code,
    ErrorCategory Category,
    bool Retryable,
    string Detail,
    string? EngineRequestId = null)
{
    private static readonly Dictionary<string, int> StatusByCode = new()
    {
        [ErrorCodes.RequestInvalid] = StatusCodes.Status400BadRequest,
        [ErrorCodes.ProfileNotFound] = StatusCodes.Status404NotFound,
        [ErrorCodes.ImageTooLarge] = StatusCodes.Status413PayloadTooLarge,
        [ErrorCodes.BatchTooLarge] = StatusCodes.Status413PayloadTooLarge,
        ["IMAGE_INVALID"] = StatusCodes.Status422UnprocessableEntity,
        [ErrorCodes.ProfileMisconfigured] = StatusCodes.Status500InternalServerError,
        [ErrorCodes.InternalError] = StatusCodes.Status500InternalServerError,
        [ErrorCodes.EngineProcessingFailed] = StatusCodes.Status502BadGateway,
        [ErrorCodes.EngineUnavailable] = StatusCodes.Status503ServiceUnavailable,
        [ErrorCodes.EngineTimeout] = StatusCodes.Status504GatewayTimeout,
        [ErrorCodes.EngineUnreachable] = StatusCodes.Status503ServiceUnavailable,
        [ErrorCodes.EngineBadResponse] = StatusCodes.Status502BadGateway,
    };

    // Thông điệp cố định: không chuyển `detail` của engine ra Web (có thể chứa đường dẫn, tên bước).
    private static readonly Dictionary<string, string> DetailByCode = new()
    {
        ["IMAGE_INVALID"] = "The image could not be decoded.",
        [ErrorCodes.ImageTooLarge] = "The image is too large.",
        [ErrorCodes.BatchTooLarge] = "The batch is too large.",
        [ErrorCodes.ProfileMisconfigured] = "The inspection profile is misconfigured. Contact the administrator.",
        [ErrorCodes.EngineProcessingFailed] = "The vision engine failed to process the image.",
        [ErrorCodes.EngineUnavailable] = "The vision engine is busy or unavailable. Try again shortly.",
        [ErrorCodes.EngineTimeout] = "The vision engine did not answer in time.",
        [ErrorCodes.EngineUnreachable] = "The vision engine cannot be reached.",
        [ErrorCodes.EngineBadResponse] = "The vision engine returned an unexpected response.",
        [ErrorCodes.InternalError] = "An unexpected error occurred.",
    };

    public static ApiError FromCode(string code, ErrorCategory category, bool retryable, string? detail = null, string? engineRequestId = null) =>
        new(
            StatusByCode.GetValueOrDefault(code, StatusCodes.Status500InternalServerError),
            code,
            category,
            retryable,
            detail ?? DetailByCode.GetValueOrDefault(code, "The request failed."),
            engineRequestId);

    /// <returns><c>null</c> khi không phải lỗi đã biết (xử lý như lỗi nội bộ).</returns>
    public static ApiError? From(Exception exception) => exception switch
    {
        VisionEngineException e => FromCode(e.ApiCode, e.Category, e.Retryable, engineRequestId: e.EngineRequestId),
        ProfileNotFoundException e => FromCode(ErrorCodes.ProfileNotFound, ErrorCategory.Validation, false, e.Message),
        InspectionException { Category: ErrorCategory.Validation } e => FromCode(e.ApiCode, e.Category, false, e.Message),
        InspectionException e => FromCode(e.ApiCode, e.Category, false),
        _ => null,
    };

    public static ApiError Internal() => FromCode(ErrorCodes.InternalError, ErrorCategory.Internal, false);
}
