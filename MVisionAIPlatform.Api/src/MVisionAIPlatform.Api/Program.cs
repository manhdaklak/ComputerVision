using MVisionAIPlatform.Api.Middleware;
using MVisionAIPlatform.Application;
using MVisionAIPlatform.Application.Abstractions;
using MVisionAIPlatform.Application.Exceptions;
using MVisionAIPlatform.Infrastructure;

var builder = WebApplication.CreateBuilder(args);

builder.Services.AddApplication();
builder.Services.AddInfrastructure(builder.Configuration);

var app = builder.Build();

app.UseMiddleware<CorrelationIdMiddleware>();

app.MapGet("/health/live", () => Results.Ok(new { status = "ok" }));

app.MapGet("/health/ready", async (IVisionEngine engine, HttpContext context) =>
{
    try
    {
        await engine.CheckReadyAsync(context.RequestAborted);
        return Results.Ok(new { status = "ok" });
    }
    catch (VisionEngineException ex)
    {
        // Phản hồi ProblemDetails đầy đủ (code, category, requestId...) thuộc B2.
        return Results.Json(
            new { status = "unavailable", code = ex.ApiCode, category = ex.Category.ToString().ToLowerInvariant() },
            statusCode: StatusCodes.Status503ServiceUnavailable);
    }
});

app.Run();

public partial class Program;
