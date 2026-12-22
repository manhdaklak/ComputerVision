using System.Net;
using MVisionAIPlatform.Application.Exceptions;
using MVisionAIPlatform.Infrastructure.VisionEngine.Contracts;
using MVisionAIPlatform.Shared.Enums;

namespace MVisionAIPlatform.Infrastructure.VisionEngine;

/// <summary>Đổi (HTTP status, code) của engine sang <see cref="VisionEngineException"/> theo bảng mục 6.</summary>
internal static class EngineErrorMapper
{
    public const string BusyCode = "BUSY";
    public const string NotFoundCode = "NOT_FOUND";

    public static VisionEngineException Map(int status, ProblemDetailsDto problem)
    {
        var code = problem.Code;
        var message = $"Engine trả {status} {code}: {problem.Detail ?? problem.Title ?? "(không có mô tả)"}";

        return (status, code) switch
        {
            (422, VisionEngineException.ImageQualityCode or VisionEngineException.TrayNotFoundCode
                or "IMAGE_INVALID") or (413, "IMAGE_TOO_LARGE")
                => Create(code, ErrorCategory.Validation, retryable: false),
            (422, "REQUEST_INVALID") or (404, NotFoundCode) or (500, "CONFIGURATION_INVALID")
                => Create(ErrorCodes.ProfileMisconfigured, ErrorCategory.Configuration, retryable: false),
            (411, "HTTP_411")
                => Create(ErrorCodes.InternalError, ErrorCategory.Internal, retryable: false),
            (500, "OPERATION_FAILED" or "INTERNAL_ERROR")
                => Create(ErrorCodes.EngineProcessingFailed, ErrorCategory.Processing, retryable: false),
            (503, BusyCode or "MODEL_UNAVAILABLE")
                => Create(ErrorCodes.EngineUnavailable, ErrorCategory.Unavailable, retryable: true),
            (504, "TIMEOUT")
                => Create(ErrorCodes.EngineTimeout, ErrorCategory.Timeout, retryable: true),
            _ => BadResponse(
                $"Engine trả status/code không biết: {status} {code}.", status, problem.RequestId),
        };

        VisionEngineException Create(string apiCode, ErrorCategory category, bool retryable) =>
            new(apiCode, category, retryable, message, code, status, problem.RequestId, problem.Details);
    }

    public static VisionEngineException BadResponse(
        string message, int? status, string? engineRequestId = null, Exception? inner = null) =>
        new(ErrorCodes.EngineBadResponse, ErrorCategory.Communication, retryable: false, message,
            engineStatus: status, engineRequestId: engineRequestId, innerException: inner);

    public static VisionEngineException Unreachable(Exception inner) =>
        new(ErrorCodes.EngineUnreachable, ErrorCategory.Communication, retryable: true,
            "Không kết nối được engine.", innerException: inner);

    public static VisionEngineException Timeout(TimeSpan timeout, Exception inner) =>
        new(ErrorCodes.EngineTimeout, ErrorCategory.Timeout, retryable: true,
            $"Engine không trả lời trong {timeout.TotalSeconds:0.#} giây.", innerException: inner);

    public static bool IsBusy(VisionEngineException ex) =>
        ex.EngineStatus == (int)HttpStatusCode.ServiceUnavailable && ex.EngineCode == BusyCode;
}
