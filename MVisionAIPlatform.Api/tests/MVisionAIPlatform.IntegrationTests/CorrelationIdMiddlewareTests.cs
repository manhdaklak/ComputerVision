using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.AspNetCore.Mvc.Testing;
using MVisionAIPlatform.Shared.Constants;

namespace MVisionAIPlatform.IntegrationTests;

public class CorrelationIdMiddlewareTests(WebApplicationFactory<Program> factory)
    : IClassFixture<WebApplicationFactory<Program>>
{
    private const string LivePath = "/health/live";

    private static string SingleHeader(HttpResponseMessage response) =>
        Assert.Single(response.Headers.GetValues(HeaderNames.CorrelationId));

    [Fact]
    public async Task Health_live_returns_200_with_status_ok()
    {
        using var client = factory.CreateClient();

        using var response = await client.GetAsync(LivePath);

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        var body = await response.Content.ReadFromJsonAsync<JsonElement>();
        Assert.Equal("ok", body.GetProperty("status").GetString());
    }

    [Fact]
    public async Task Valid_correlation_id_is_echoed()
    {
        using var client = factory.CreateClient();
        using var request = new HttpRequestMessage(HttpMethod.Get, LivePath);
        request.Headers.Add(HeaderNames.CorrelationId, "line1-tray-000123");

        using var response = await client.SendAsync(request);

        Assert.Equal("line1-tray-000123", SingleHeader(response));
    }

    [Fact]
    public async Task Invalid_correlation_id_is_replaced_with_generated_one()
    {
        using var client = factory.CreateClient();
        using var request = new HttpRequestMessage(HttpMethod.Get, LivePath);
        request.Headers.Add(HeaderNames.CorrelationId, "has space;bad");

        using var response = await client.SendAsync(request);

        var id = SingleHeader(response);
        Assert.NotEqual("has space;bad", id);
        Assert.True(CorrelationIdFormat.IsValid(id));
        Assert.Equal(32, id.Length);
    }

    [Fact]
    public async Task Missing_correlation_id_is_generated_and_differs_per_request()
    {
        using var client = factory.CreateClient();

        using var first = await client.GetAsync(LivePath);
        using var second = await client.GetAsync(LivePath);

        Assert.Equal(32, SingleHeader(first).Length);
        Assert.NotEqual(SingleHeader(first), SingleHeader(second));
    }
}
