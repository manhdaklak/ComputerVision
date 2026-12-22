using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using MVisionAIPlatform.Application.Exceptions;
using MVisionAIPlatform.Application.Features.Profiles;

namespace MVisionAIPlatform.Infrastructure.InspectionProfiles;

/// <summary>
/// Kiểm profile với engine lúc khởi động mà không chặn việc khởi động. Engine chưa chạy thì ghi cảnh báo và thử lại sau.
/// </summary>
internal sealed partial class ProfileCheckHostedService(
    IServiceScopeFactory scopes,
    TimeProvider time,
    ILogger<ProfileCheckHostedService> logger) : BackgroundService
{
    private static readonly TimeSpan RetryInterval = TimeSpan.FromSeconds(30);

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        try
        {
            while (!stoppingToken.IsCancellationRequested)
            {
                if (await TryCheckAsync(stoppingToken))
                {
                    return;
                }

                await Task.Delay(RetryInterval, time, stoppingToken);
            }
        }
        catch (OperationCanceledException) when (stoppingToken.IsCancellationRequested)
        {
            // Dừng ứng dụng.
        }
    }

    private async Task<bool> TryCheckAsync(CancellationToken cancellationToken)
    {
        try
        {
            using var scope = scopes.CreateScope();
            var issues = await scope.ServiceProvider.GetRequiredService<InspectionProfileChecker>().CheckAsync(cancellationToken);
            foreach (var issue in issues)
            {
                LogProfileIssue(issue.ProfileId, issue.Message);
            }

            if (issues.Count == 0)
            {
                LogProfilesChecked();
            }

            return true;
        }
        catch (VisionEngineException ex)
        {
            LogEngineUnavailable(ex.ApiCode, ex.Message, RetryInterval.TotalSeconds);
            return false;
        }
        catch (Exception ex) when (ex is not OperationCanceledException || !cancellationToken.IsCancellationRequested)
        {
            // Lỗi không lường trước không được làm dừng host (BackgroundService mặc định StopHost): ghi log và thử lại.
            LogCheckCrashed(ex, RetryInterval.TotalSeconds);
            return false;
        }
    }

    [LoggerMessage(EventId = 10, Level = LogLevel.Error, Message = "Inspection profile {ProfileId} is invalid: {Issue}")]
    private partial void LogProfileIssue(string profileId, string issue);

    [LoggerMessage(EventId = 11, Level = LogLevel.Information, Message = "All inspection profiles match the engine pipelines.")]
    private partial void LogProfilesChecked();

    [LoggerMessage(EventId = 13, Level = LogLevel.Error, Message = "Checking inspection profiles failed unexpectedly; retrying in {RetrySeconds} s.")]
    private partial void LogCheckCrashed(Exception exception, double retrySeconds);

    [LoggerMessage(EventId = 12, Level = LogLevel.Warning, Message = "Cannot check inspection profiles against the engine ({Code}: {Reason}); retrying in {RetrySeconds} s.")]
    private partial void LogEngineUnavailable(string code, string reason, double retrySeconds);
}
