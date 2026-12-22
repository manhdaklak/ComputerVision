namespace MVisionAIPlatform.ApiModels.Common;

/// <param name="Status">Luôn là <c>ok</c>; khi không sẵn sàng /health/ready trả ProblemDetails thay vì body này.</param>
public sealed record HealthResponse(string Status);
