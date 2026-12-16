using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging.Abstractions;
using MVisionAIPlatform.Api.ErrorHandling;

namespace MVisionAIPlatform.IntegrationTests;

public class ApiExceptionHandlerTests
{
    [Fact]
    public async Task Caller_cancellation_writes_no_body_and_is_not_an_error()
    {
        using var cts = new CancellationTokenSource();
        await cts.CancelAsync();
        var context = new DefaultHttpContext { RequestAborted = cts.Token };
        context.Response.Body = new MemoryStream();
        var handler = new ApiExceptionHandler(NullLogger<ApiExceptionHandler>.Instance);

        var handled = await handler.TryHandleAsync(context, new OperationCanceledException(cts.Token), CancellationToken.None);

        Assert.True(handled);
        Assert.Equal(0, context.Response.Body.Length);
        Assert.Equal(499, context.Response.StatusCode);
    }
}
