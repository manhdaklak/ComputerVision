using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.Extensions.DependencyInjection;
using MVisionAIPlatform.Application.Abstractions;
using MVisionAIPlatform.Application.Exceptions;
using MVisionAIPlatform.Shared.Enums;

namespace MVisionAIPlatform.IntegrationTests;

public class HealthReadyTests(WebApplicationFactory<Program> factory)
    : IClassFixture<WebApplicationFactory<Program>>
{
    private HttpClient CreateClient(IVisionEngine engine) =>
        factory.WithWebHostBuilder(builder => builder.ConfigureServices(services =>
            services.AddSingleton(engine))).CreateClient();

    [Fact]
    public async Task Ready_returns_200_when_engine_is_ready()
    {
        using var client = CreateClient(new StubEngine(null));

        using var response = await client.GetAsync("/health/ready");

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        var body = await response.Content.ReadFromJsonAsync<JsonElement>();
        Assert.Equal("ok", body.GetProperty("status").GetString());
    }

    [Fact]
    public async Task Ready_returns_503_with_code_and_category_when_engine_is_down()
    {
        var failure = new VisionEngineException(
            ErrorCodes.EngineUnreachable, ErrorCategory.Communication, retryable: true, "refused");
        using var client = CreateClient(new StubEngine(failure));

        using var response = await client.GetAsync("/health/ready");

        Assert.Equal(HttpStatusCode.ServiceUnavailable, response.StatusCode);
        var body = await response.Content.ReadFromJsonAsync<JsonElement>();
        Assert.Equal("ENGINE_UNREACHABLE", body.GetProperty("code").GetString());
        Assert.Equal("communication", body.GetProperty("category").GetString());
    }

    [Fact]
    public async Task Ready_returns_503_when_real_client_cannot_connect()
    {
        // Cổng 1 không có dịch vụ nào lắng nghe: kiểm đường DI thật (HttpClient, options) đến /health/ready.
        using var client = factory.WithWebHostBuilder(builder => builder.UseSetting("VisionEngine:BaseUrl", "http://127.0.0.1:1"))
            .CreateClient();

        using var response = await client.GetAsync("/health/ready");

        Assert.Equal(HttpStatusCode.ServiceUnavailable, response.StatusCode);
        var body = await response.Content.ReadFromJsonAsync<JsonElement>();
        Assert.Equal("ENGINE_UNREACHABLE", body.GetProperty("code").GetString());
    }

    private sealed class StubEngine(VisionEngineException? readyFailure) : IVisionEngine
    {
        public Task CheckReadyAsync(CancellationToken cancellationToken) =>
            readyFailure is null ? Task.CompletedTask : Task.FromException(readyFailure);

        public Task<VisionPipeline?> GetPipelineAsync(string pipelineId, CancellationToken cancellationToken) =>
            throw new NotSupportedException();

        public Task<VisionResult> ProcessAsync(
            VisionRequest request, Stream image, string fileName, string contentType, CancellationToken cancellationToken) =>
            throw new NotSupportedException();
    }
}
