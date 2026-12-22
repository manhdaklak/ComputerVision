using Microsoft.AspNetCore.Mvc;
using Microsoft.AspNetCore.WebUtilities;
using MVisionAIPlatform.ApiModels.Common;
using MVisionAIPlatform.Api.Middleware;

namespace MVisionAIPlatform.Api.ErrorHandling;

public static class ProblemWriter
{
    public static async Task WriteAsync(HttpContext context, ApiError error, int? statusOverride = null)
    {
        var status = statusOverride ?? error.Status;
        var problem = new ProblemDetails
        {
            Type = "about:blank",
            Title = ReasonPhrases.GetReasonPhrase(status),
            Status = status,
            Detail = error.Detail,
        };

        // Key extension viết camelCase trực tiếp: extensions không đi qua naming policy.
        problem.Extensions[ApiProblem.Code] = error.Code;
        problem.Extensions[ApiProblem.Category] = error.Category.ToString().ToLowerInvariant();
        problem.Extensions[ApiProblem.Retryable] = error.Retryable;
        problem.Extensions[ApiProblem.RequestId] = context.TraceIdentifier;
        problem.Extensions[ApiProblem.CorrelationId] = context.Items[CorrelationIdMiddleware.ItemKey];
        if (error.EngineRequestId is not null)
        {
            problem.Extensions[ApiProblem.EngineRequestId] = error.EngineRequestId;
        }

        context.Response.Clear();
        context.Response.StatusCode = status;
        await context.Response.WriteAsJsonAsync(problem, options: null, contentType: "application/problem+json");
    }
}

/// <summary>Kết quả minimal API ghi ProblemDetails theo <see cref="ApiError"/>.</summary>
public sealed class ProblemResult(ApiError error, int? statusOverride = null) : IResult
{
    public Task ExecuteAsync(HttpContext httpContext) => ProblemWriter.WriteAsync(httpContext, error, statusOverride);
}
