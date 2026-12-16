using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using MVisionAIPlatform.Application.Exceptions;
using MVisionAIPlatform.Shared.Enums;

namespace MVisionAIPlatform.IntegrationTests;

public class HealthReadyTests
{
    [Fact]
    public async Task Ready_returns_200_when_engine_and_profiles_are_fine()
    {
        using var host = new ApiTestHost();
        using var client = host.CreateClient();

        using var response = await client.GetAsync("/health/ready");

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Equal("ok", (await response.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("status").GetString());
    }

    [Fact]
    public async Task Ready_returns_503_problem_details_when_engine_is_down()
    {
        using var host = new ApiTestHost();
        host.Engine.ReadyFailure = FakeVisionEngine.Failure(ErrorCodes.EngineUnreachable, ErrorCategory.Communication, true);
        using var client = host.CreateClient();

        using var response = await client.GetAsync("/health/ready");

        Assert.Equal(HttpStatusCode.ServiceUnavailable, response.StatusCode);
        Assert.Equal("application/problem+json", response.Content.Headers.ContentType?.MediaType);
        var body = await response.Content.ReadFromJsonAsync<JsonElement>();
        Assert.Equal("ENGINE_UNREACHABLE", body.GetProperty("code").GetString());
        Assert.Equal("communication", body.GetProperty("category").GetString());
        Assert.True(body.GetProperty("retryable").GetBoolean());
    }

    [Fact]
    public async Task Ready_returns_503_when_a_profile_points_to_a_missing_pipeline()
    {
        using var host = new ApiTestHost();
        host.Engine.Pipelines.Remove("count-tray");
        using var client = host.CreateClient();

        using var response = await client.GetAsync("/health/ready");

        Assert.Equal(HttpStatusCode.ServiceUnavailable, response.StatusCode);
        var body = await response.Content.ReadFromJsonAsync<JsonElement>();
        Assert.Equal("PROFILE_MISCONFIGURED", body.GetProperty("code").GetString());
        Assert.Equal("configuration", body.GetProperty("category").GetString());
    }

    [Fact]
    public async Task Ready_returns_503_when_real_client_cannot_connect()
    {
        // Cổng 1 không có dịch vụ nào lắng nghe: kiểm đường DI thật (HttpClient, options) đến /health/ready.
        var settings = new Dictionary<string, string?> { ["VisionEngine:BaseUrl"] = "http://127.0.0.1:1" };
        using var factory = new Microsoft.AspNetCore.Mvc.Testing.WebApplicationFactory<Program>()
            .WithWebHostBuilder(builder => builder.UseSetting("VisionEngine:BaseUrl", settings["VisionEngine:BaseUrl"]));
        using var client = factory.CreateClient();

        using var response = await client.GetAsync("/health/ready");

        Assert.Equal(HttpStatusCode.ServiceUnavailable, response.StatusCode);
        var body = await response.Content.ReadFromJsonAsync<JsonElement>();
        Assert.Equal("ENGINE_UNREACHABLE", body.GetProperty("code").GetString());
    }
}
