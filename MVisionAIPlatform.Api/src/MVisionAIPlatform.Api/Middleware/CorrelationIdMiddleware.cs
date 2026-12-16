using MVisionAIPlatform.Shared.Constants;

namespace MVisionAIPlatform.Api.Middleware;

public sealed class CorrelationIdMiddleware(RequestDelegate next, ILogger<CorrelationIdMiddleware> logger)
{
    public const string ItemKey = "CorrelationId";

    public async Task InvokeAsync(HttpContext context)
    {
        var correlationId = ResolveCorrelationId(context.Request);
        context.Items[ItemKey] = correlationId;
        context.Response.OnStarting(() =>
        {
            context.Response.Headers[HeaderNames.CorrelationId] = correlationId;
            return Task.CompletedTask;
        });

        using var scope = logger.BeginScope(new Dictionary<string, object>
        {
            ["CorrelationId"] = correlationId,
            ["RequestId"] = context.TraceIdentifier,
        });
        await next(context);
    }

    private static string ResolveCorrelationId(HttpRequest request)
    {
        var values = request.Headers[HeaderNames.CorrelationId];
        // Nhiều giá trị là đầu vào mơ hồ: bỏ và sinh id mới.
        var supplied = values.Count == 1 ? values[0] : null;
        return CorrelationIdFormat.IsValid(supplied) ? supplied! : Guid.NewGuid().ToString("N");
    }
}
