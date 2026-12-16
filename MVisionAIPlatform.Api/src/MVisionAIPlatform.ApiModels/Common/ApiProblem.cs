namespace MVisionAIPlatform.ApiModels.Common;

/// <summary>
/// Tên các key extension của ProblemDetails trả cho Web. Viết camelCase trực tiếp
/// vì extensions không đi qua naming policy.
/// </summary>
public static class ApiProblem
{
    public const string Code = "code";
    public const string Category = "category";
    public const string Retryable = "retryable";
    public const string RequestId = "requestId";
    public const string CorrelationId = "correlationId";
    public const string EngineRequestId = "engineRequestId";
}
