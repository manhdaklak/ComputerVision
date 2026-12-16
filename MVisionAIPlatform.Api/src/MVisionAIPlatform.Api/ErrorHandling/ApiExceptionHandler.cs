using Microsoft.AspNetCore.Diagnostics;
using MVisionAIPlatform.Application.Exceptions;

namespace MVisionAIPlatform.Api.ErrorHandling;

public sealed partial class ApiExceptionHandler(ILogger<ApiExceptionHandler> logger) : IExceptionHandler
{
    public async ValueTask<bool> TryHandleAsync(HttpContext httpContext, Exception exception, CancellationToken cancellationToken)
    {
        if (exception is OperationCanceledException && httpContext.RequestAborted.IsCancellationRequested)
        {
            LogCancelled();
            httpContext.Response.StatusCode = 499;
            return true;
        }

        var error = ApiError.From(exception);
        if (error is null)
        {
            LogUnhandled(exception);
            error = ApiError.Internal();
        }
        else
        {
            var engineCode = (exception as VisionEngineException)?.EngineCode;
            if (error.Status >= StatusCodes.Status500InternalServerError)
            {
                LogServerError(exception, error.Code, engineCode, error.EngineRequestId);
            }
            else
            {
                LogClientError(error.Code, engineCode, exception.Message);
            }
        }

        await ProblemWriter.WriteAsync(httpContext, error);
        return true;
    }

    [LoggerMessage(EventId = 20, Level = LogLevel.Information, Message = "Request cancelled by the caller.")]
    private partial void LogCancelled();

    [LoggerMessage(EventId = 21, Level = LogLevel.Error, Message = "Unhandled exception.")]
    private partial void LogUnhandled(Exception exception);

    [LoggerMessage(EventId = 22, Level = LogLevel.Error, Message = "Request failed: {Code} (engine code {EngineCode}, engine request {EngineRequestId}).")]
    private partial void LogServerError(Exception exception, string code, string? engineCode, string? engineRequestId);

    [LoggerMessage(EventId = 23, Level = LogLevel.Warning, Message = "Request rejected: {Code} (engine code {EngineCode}): {Reason}")]
    private partial void LogClientError(string code, string? engineCode, string reason);
}
