using Microsoft.Extensions.Logging;

namespace MVisionAIPlatform.IntegrationTests;

public class CancellationTests
{
    [Fact]
    public async Task Client_cancellation_is_answered_with_499_by_the_framework_without_errors()
    {
        using var host = new ApiTestHost(new() { ["Logging:LogLevel:Microsoft.AspNetCore.Diagnostics.ExceptionHandlerMiddleware"] = "Debug" });
        var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var engineSawCancel = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        host.Engine.AsyncHandler = async ct =>
        {
            started.SetResult();
            try
            {
                await Task.Delay(Timeout.Infinite, ct);
            }
            catch (OperationCanceledException)
            {
                engineSawCancel.SetResult();
                throw;
            }

            return FakeVisionEngine.Result(30);
        };
        using var client = host.CreateClient();
        using var cts = new CancellationTokenSource();

        var call = client.PostAsync("/api/v1/inspections", ApiTestHost.Form(), cts.Token);
        await started.Task.WaitAsync(TimeSpan.FromSeconds(10));
        await cts.CancelAsync();
        await engineSawCancel.Task.WaitAsync(TimeSpan.FromSeconds(10));

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => call);
        await WaitForAsync(() => host.Logs.Snapshot().Any(e => e.Message.Contains("Request finished", StringComparison.Ordinal)));

        // ExceptionHandlerMiddleware của framework bắt huỷ do client trước IExceptionHandler của ta: đặt 499 và ghi log
        // mức Debug; ta không ghi thêm gì và không có lỗi.
        var entries = host.Logs.Snapshot();
        Assert.Contains(entries, e => e.Message.Contains("Request finished", StringComparison.Ordinal) && e.Message.Contains(" 499 ", StringComparison.Ordinal));
        Assert.Contains(entries, e => e.Category.EndsWith("ExceptionHandlerMiddleware", StringComparison.Ordinal)
            && e.Level == LogLevel.Debug && e.Message.Contains("aborted", StringComparison.OrdinalIgnoreCase));
        Assert.DoesNotContain(entries, e => e.Level >= LogLevel.Error);
        Assert.DoesNotContain(entries, e => e.Category.EndsWith("ApiExceptionHandler", StringComparison.Ordinal));
    }

    private static async Task WaitForAsync(Func<bool> condition)
    {
        var deadline = DateTime.UtcNow.AddSeconds(5);
        while (!condition() && DateTime.UtcNow < deadline)
        {
            await Task.Delay(20);
        }
    }
}
