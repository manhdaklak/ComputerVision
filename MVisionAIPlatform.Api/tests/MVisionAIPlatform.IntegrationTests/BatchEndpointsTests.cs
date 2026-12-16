using System.Net;
using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Text.Json;
using MVisionAIPlatform.Application.Exceptions;
using MVisionAIPlatform.Shared.Enums;

namespace MVisionAIPlatform.IntegrationTests;

public class BatchEndpointsTests
{
    private const string Url = "/api/v1/inspections/batch";

    private static string[] Names(JsonElement element) =>
        [.. element.EnumerateObject().Select(p => p.Name).Order(StringComparer.Ordinal)];

    private static async Task<JsonElement> Json(HttpResponseMessage response) =>
        await response.Content.ReadFromJsonAsync<JsonElement>();

    private static MultipartFormDataContent BatchForm(string? profileId, params (string Name, string ContentType, int Size)[] files)
    {
        var form = new MultipartFormDataContent();
        if (profileId is not null)
        {
            form.Add(new StringContent(profileId), "profileId");
        }

        foreach (var (name, contentType, size) in files)
        {
            var content = new ByteArrayContent(new byte[size]);
            content.Headers.ContentType = MediaTypeHeaderValue.Parse(contentType);
            form.Add(content, "images", name);
        }

        return form;
    }

    [Fact]
    public async Task Batch_returns_ordered_items_summary_and_stripped_images()
    {
        using var host = new ApiTestHost();
        host.Engine.Handler = request => request.PipelineId == "count-tray" ? FakeVisionEngine.Result(30) : throw new InvalidOperationException();
        using var client = host.CreateClient();
        using var request = new HttpRequestMessage(HttpMethod.Post, Url)
        {
            Content = BatchForm("tray-screw-a", ("a.png", "image/png", 10), ("b.jpg", "image/jpeg", 10)),
        };
        request.Headers.Add("X-Correlation-ID", "line1-batch-0007");

        using var response = await client.SendAsync(request);

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        var body = await Json(response);
        Assert.Equal(["correlationId", "items", "profileId", "summary"], Names(body));
        Assert.Equal("line1-batch-0007", body.GetProperty("correlationId").GetString());
        Assert.Equal("tray-screw-a", body.GetProperty("profileId").GetString());
        Assert.Equal(["failed", "ng", "ok", "retake", "total"], Names(body.GetProperty("summary")));
        Assert.Equal(2, body.GetProperty("summary").GetProperty("total").GetInt32());
        Assert.Equal(2, body.GetProperty("summary").GetProperty("ok").GetInt32());
        var items = body.GetProperty("items");
        Assert.Equal(["fileName", "index", "problem", "result"], Names(items[0]));
        Assert.Equal([0, 1], items.EnumerateArray().Select(i => i.GetProperty("index").GetInt32()));
        Assert.Equal(["a.png", "b.jpg"], items.EnumerateArray().Select(i => i.GetProperty("fileName").GetString()));
        Assert.Equal(JsonValueKind.Null, items[0].GetProperty("problem").ValueKind);
        Assert.Equal("OK", items[0].GetProperty("result").GetProperty("verdict").GetString());
        Assert.Empty(items[0].GetProperty("result").GetProperty("images").EnumerateArray());
        Assert.All(host.Engine.Sent, s => Assert.Empty(s.Request.ReturnImageSlots!));
        Assert.Equal(2, host.Engine.Sent.Count);
    }

    [Fact]
    public async Task Hostile_file_names_do_not_break_the_batch_and_are_echoed_as_plain_json()
    {
        using var host = new ApiTestHost();
        using var client = host.CreateClient();
        using var form = new MultipartFormDataContent();
        form.Add(new StringContent("tray-screw-a"), "profileId");
        foreach (var name in new[] { "a\\\"b.png", "x%0D%0Ay.png" })
        {
            var file = new ByteArrayContent([1, 2, 3]);
            file.Headers.ContentType = MediaTypeHeaderValue.Parse("image/png");
            file.Headers.TryAddWithoutValidation("Content-Disposition", $"form-data; name=\"images\"; filename=\"{name}\"");
            form.Add(file);
        }

        using var response = await client.PostAsync(Url, form);

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        var body = await Json(response);
        Assert.Equal(2, body.GetProperty("summary").GetProperty("ok").GetInt32());
        Assert.Equal(2, host.Engine.Sent.Count);
    }

    [Fact]
    public async Task One_bad_file_becomes_an_item_problem_and_the_batch_still_returns_200()
    {
        using var host = new ApiTestHost();
        using var client = host.CreateClient();
        using var form = BatchForm("tray-screw-a", ("a.png", "image/png", 10), ("c.gif", "image/gif", 10), ("d.png", "image/png", 10));

        using var response = await client.PostAsync(Url, form);

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        var body = await Json(response);
        var summary = body.GetProperty("summary");
        Assert.Equal(3, summary.GetProperty("total").GetInt32());
        Assert.Equal(1, summary.GetProperty("failed").GetInt32());
        var bad = body.GetProperty("items")[1];
        Assert.Equal(JsonValueKind.Null, bad.GetProperty("result").ValueKind);
        var problem = bad.GetProperty("problem");
        Assert.Equal(["category", "code", "retryable", "title"], Names(problem));
        Assert.Equal("REQUEST_INVALID", problem.GetProperty("code").GetString());
        Assert.Equal("validation", problem.GetProperty("category").GetString());
        Assert.False(problem.GetProperty("retryable").GetBoolean());
        Assert.Equal(2, host.Engine.Sent.Count);
    }

    [Fact]
    public async Task Engine_failure_on_one_item_is_reported_in_that_item_only()
    {
        using var host = new ApiTestHost();
        var calls = 0;
        host.Engine.Handler = _ => Interlocked.Increment(ref calls) == 1
            ? throw FakeVisionEngine.Failure(ErrorCodes.EngineTimeout, ErrorCategory.Timeout, true)
            : FakeVisionEngine.Result(27);
        using var client = host.CreateClient();
        using var form = BatchForm("tray-screw-a", ("a.png", "image/png", 10), ("b.png", "image/png", 10));

        var body = await Json(await client.PostAsync(Url, form));

        var items = body.GetProperty("items").EnumerateArray().ToArray();
        var failed = items.Single(i => i.GetProperty("problem").ValueKind == JsonValueKind.Object);
        var succeeded = items.Single(i => i.GetProperty("result").ValueKind == JsonValueKind.Object);
        Assert.Equal("ENGINE_TIMEOUT", failed.GetProperty("problem").GetProperty("code").GetString());
        Assert.True(failed.GetProperty("problem").GetProperty("retryable").GetBoolean());
        Assert.DoesNotContain("SECRET", failed.GetProperty("problem").GetProperty("title").GetString(), StringComparison.Ordinal);
        Assert.Equal("NG", succeeded.GetProperty("result").GetProperty("verdict").GetString());
        Assert.Equal(1, body.GetProperty("summary").GetProperty("ng").GetInt32());
    }

    [Fact]
    public async Task Too_many_images_is_400_REQUEST_INVALID()
    {
        using var host = new ApiTestHost(new() { ["Inspection:MaxBatchImages"] = "2" });
        using var client = host.CreateClient();
        using var form = BatchForm("tray-screw-a", ("a.png", "image/png", 1), ("b.png", "image/png", 1), ("c.png", "image/png", 1));

        using var response = await client.PostAsync(Url, form);

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Equal("REQUEST_INVALID", (await Json(response)).GetProperty("code").GetString());
        Assert.Empty(host.Engine.Sent);
    }

    [Fact]
    public async Task Images_together_over_MaxBatchBytes_is_413_BATCH_TOO_LARGE()
    {
        using var host = new ApiTestHost(new() { ["Inspection:MaxBatchBytes"] = "100" });
        using var client = host.CreateClient();
        using var form = BatchForm("tray-screw-a", ("a.png", "image/png", 60), ("b.png", "image/png", 60));

        using var response = await client.PostAsync(Url, form);

        Assert.Equal(HttpStatusCode.RequestEntityTooLarge, response.StatusCode);
        Assert.Equal("BATCH_TOO_LARGE", (await Json(response)).GetProperty("code").GetString());
        Assert.Empty(host.Engine.Sent);
    }

    [Fact]
    public async Task Request_body_over_the_limit_is_413_before_it_is_read()
    {
        using var host = new ApiTestHost(new() { ["Inspection:MaxBatchBytes"] = "100" });
        using var client = host.CreateClient();
        using var form = BatchForm("tray-screw-a", ("a.png", "image/png", 2 * 1024 * 1024));

        using var response = await client.PostAsync(Url, form);

        Assert.Equal(HttpStatusCode.RequestEntityTooLarge, response.StatusCode);
        Assert.Equal("BATCH_TOO_LARGE", (await Json(response)).GetProperty("code").GetString());
    }

    [Fact]
    public async Task A_file_over_MaxImageBytes_is_an_item_problem_not_a_request_error()
    {
        using var host = new ApiTestHost(new() { ["VisionEngine:MaxImageBytes"] = "1000" });
        using var client = host.CreateClient();
        using var form = BatchForm("tray-screw-a", ("a.png", "image/png", 10), ("big.png", "image/png", 2000));

        using var response = await client.PostAsync(Url, form);

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        var problem = (await Json(response)).GetProperty("items")[1].GetProperty("problem");
        Assert.Equal("IMAGE_TOO_LARGE", problem.GetProperty("code").GetString());
    }

    [Fact]
    public async Task Unknown_profile_is_404_PROFILE_NOT_FOUND()
    {
        using var host = new ApiTestHost();
        using var client = host.CreateClient();
        using var form = BatchForm("nope", ("a.png", "image/png", 10));

        using var response = await client.PostAsync(Url, form);

        Assert.Equal(HttpStatusCode.NotFound, response.StatusCode);
        Assert.Equal("PROFILE_NOT_FOUND", (await Json(response)).GetProperty("code").GetString());
        Assert.Empty(host.Engine.Sent);
    }

    [Fact]
    public async Task No_images_is_400()
    {
        using var host = new ApiTestHost();
        using var client = host.CreateClient();
        using var form = BatchForm("tray-screw-a");
        form.Add(new StringContent("x"), "other");

        using var response = await client.PostAsync(Url, form);

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Equal("REQUEST_INVALID", (await Json(response)).GetProperty("code").GetString());
    }

    [Fact]
    public async Task Missing_profile_id_is_400()
    {
        using var host = new ApiTestHost();
        using var client = host.CreateClient();
        using var form = BatchForm(null, ("a.png", "image/png", 10));

        using var response = await client.PostAsync(Url, form);

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
    }

    [Fact]
    public async Task OpenApi_lists_the_batch_endpoint()
    {
        using var host = new ApiTestHost();
        using var client = host.CreateClient();

        var paths = (await Json(await client.GetAsync("/openapi/v1.json"))).GetProperty("paths");

        Assert.True(paths.TryGetProperty(Url, out _));
    }
}
