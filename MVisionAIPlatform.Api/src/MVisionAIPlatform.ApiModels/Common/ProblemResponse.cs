namespace MVisionAIPlatform.ApiModels.Common;

/// <summary>
/// Mô tả body lỗi <c>application/problem+json</c> cho tài liệu OpenAPI: ProblemDetails (RFC 9457) cùng các key extension
/// được liệt kê ở <see cref="ApiProblem"/>. Server ghi trực tiếp ProblemDetails; record này chỉ để sinh contract cho Web.
/// </summary>
/// <param name="Code">Mã lỗi ổn định, ví dụ <c>PROFILE_NOT_FOUND</c>, <c>ENGINE_TIMEOUT</c>.</param>
/// <param name="Category">validation, configuration, processing, unavailable, timeout, communication hoặc internal.</param>
/// <param name="Retryable">Gửi lại cùng request có thể thành công.</param>
/// <param name="EngineRequestId">Chỉ có khi lỗi đến từ engine.</param>
public sealed record ProblemResponse(
    string? Type,
    string Title,
    int Status,
    string Detail,
    string Code,
    string Category,
    bool Retryable,
    string RequestId,
    string? CorrelationId,
    string? EngineRequestId);
