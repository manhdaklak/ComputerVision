using MVisionAIPlatform.Api.ErrorHandling;
using MVisionAIPlatform.ApiModels.Common;
using MVisionAIPlatform.Application.Abstractions;
using MVisionAIPlatform.Application.Exceptions;
using MVisionAIPlatform.Application.Features.Profiles;
using MVisionAIPlatform.Shared.Enums;

namespace MVisionAIPlatform.Api.Endpoints;

public static partial class HealthEndpoints
{
    public static IEndpointRouteBuilder MapHealthEndpoints(this IEndpointRouteBuilder app)
    {
        app.MapGet("/health/live", () => Results.Ok(new HealthResponse("ok")))
            .WithName("getHealthLive")
            .WithTags("Health")
            .WithSummary("The process is running.")
            .Produces<HealthResponse>();
        app.MapGet("/health/ready", ReadyAsync)
            .WithName("getHealthReady")
            .WithTags("Health")
            .WithSummary("The vision engine answers and every inspection profile matches an engine pipeline.")
            .Produces<HealthResponse>()
            .ProducesProblemResponses(StatusCodes.Status503ServiceUnavailable);
        return app;
    }

    private static async Task<IResult> ReadyAsync(
        IVisionEngine engine,
        InspectionProfileChecker checker,
        ILoggerFactory loggers,
        CancellationToken cancellationToken)
    {
        try
        {
            await engine.CheckReadyAsync(cancellationToken);
            var issues = await checker.CheckAsync(cancellationToken);
            if (issues.Count == 0)
            {
                return Results.Ok(new HealthResponse("ok"));
            }

            var logger = loggers.CreateLogger("MVisionAIPlatform.Api.Health");
            foreach (var issue in issues)
            {
                LogProfileIssue(logger, issue.ProfileId, issue.Message);
            }

            return new ProblemResult(
                ApiError.FromCode(ErrorCodes.ProfileMisconfigured, ErrorCategory.Configuration, retryable: false),
                StatusCodes.Status503ServiceUnavailable);
        }
        catch (VisionEngineException ex)
        {
            return new ProblemResult(ApiError.From(ex)!, StatusCodes.Status503ServiceUnavailable);
        }
    }

    [LoggerMessage(EventId = 30, Level = LogLevel.Error, Message = "Readiness: inspection profile {ProfileId} is invalid: {Issue}")]
    private static partial void LogProfileIssue(ILogger logger, string profileId, string issue);
}
