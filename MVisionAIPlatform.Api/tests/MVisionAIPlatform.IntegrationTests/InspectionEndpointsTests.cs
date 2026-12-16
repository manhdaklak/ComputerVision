using System.Net;
using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Text.Json;
using MVisionAIPlatform.Application.Exceptions;
using MVisionAIPlatform.Shared.Enums;

namespace MVisionAIPlatform.IntegrationTests;

public class InspectionEndpointsTests
{
    private const string Url = "/api/v1/inspections";

    private static readonly string[] FailedChecks = ["blur"];
    private static readonly string[] TimingNames = ["engineDecodeMs", "enginePipelineMs", "engineTotalMs", "totalMs"];

    private static string[] Names(JsonElement element) =>
        [.. element.EnumerateObject().Select(p => p.Name).Order(StringComparer.Ordinal)];

    private static async Task<JsonElement> Json(HttpResponseMessage response) =>
        await response.Content.ReadFromJsonAsync<JsonElement>();

    [Fact]
    public async Task Profiles_lists_id_displayName_and_expectedCount()
    {
        using var host = new ApiTestHost();
        using var client = host.CreateClient();

        var body = await Json(await client.GetAsync("/api/v1/inspection-profiles"));

        Assert.Equal(["displayName", "expectedCount", "id"], Names(body[0]));
        Assert.Equal("tray-screw-a", body[0].GetProperty("id").GetString());
        Assert.Equal(30, body[0].GetProperty("expectedCount").GetInt32());
        Assert.Equal(JsonValueKind.Null, body[1].GetProperty("expectedCount").ValueKind);
    }

    [Fact]
    public async Task Limits_expose_sizes_and_formats()
    {
        using var host = new ApiTestHost();
        using var client = host.CreateClient();

        var body = await Json(await client.GetAsync("/api/v1/inspection-limits"));

        Assert.Equal(["acceptedFormats", "maxBatchBytes", "maxBatchImages", "maxImageBytes"], Names(body));
        Assert.Equal(52428800, body.GetProperty("maxImageBytes").GetInt64());
        Assert.Equal(20, body.GetProperty("maxBatchImages").GetInt32());
        Assert.Equal(209715200, body.GetProperty("maxBatchBytes").GetInt64());
        Assert.Equal(["JPEG", "PNG", "BMP", "TIFF"], body.GetProperty("acceptedFormats").EnumerateArray().Select(e => e.GetString()));
    }

    [Fact]
    public async Task Matching_count_returns_ok_with_the_documented_json_shape()
    {
        using var host = new ApiTestHost();
        using var client = host.CreateClient();
        using var request = new HttpRequestMessage(HttpMethod.Post, Url) { Content = ApiTestHost.Form() };
        request.Headers.Add("X-Correlation-ID", "line1-tray-000123");

        using var response = await client.SendAsync(request);

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Equal("line1-tray-000123", Assert.Single(response.Headers.GetValues("X-Correlation-ID")));
        var body = await Json(response);
        Assert.Equal(
            ["actualCount", "correlationId", "counts", "engineRequestId", "expectedCount", "image", "images", "objects",
                "pipeline", "profileId", "quality", "requestId", "timing", "verdict", "verdictReason"],
            Names(body));
        Assert.Equal("OK", body.GetProperty("verdict").GetString());
        Assert.Equal("COUNT_MATCH", body.GetProperty("verdictReason").GetString());
        Assert.Equal(30, body.GetProperty("actualCount").GetInt32());
        Assert.Equal(30, body.GetProperty("expectedCount").GetInt32());
        Assert.Equal("tray-screw-a", body.GetProperty("profileId").GetString());
        Assert.Equal("engine-req-1", body.GetProperty("engineRequestId").GetString());
        Assert.Equal("line1-tray-000123", body.GetProperty("correlationId").GetString());
        Assert.False(string.IsNullOrEmpty(body.GetProperty("requestId").GetString()));
        Assert.Equal(JsonValueKind.Null, body.GetProperty("quality").ValueKind);
        Assert.Equal(["height", "width"], Names(body.GetProperty("image")));
        Assert.Equal(["id", "version"], Names(body.GetProperty("pipeline")));
        Assert.Equal(["label", "method", "slot", "value"], Names(body.GetProperty("counts")[0]));
        Assert.Equal(
            ["area", "attributes", "bbox", "centroid", "confidence", "id", "kind", "label", "polygon", "slot"],
            Names(body.GetProperty("objects")[0]));
        Assert.Equal(["height", "width", "x", "y"], Names(body.GetProperty("objects")[0].GetProperty("bbox")));
        Assert.Equal(["x", "y"], Names(body.GetProperty("objects")[0].GetProperty("centroid")));
        Assert.Equal(
            TimingNames,
            Names(body.GetProperty("timing")));
        Assert.Equal(0.9, body.GetProperty("objects")[0].GetProperty("attributes").GetProperty("circularity").GetDouble());

        var sent = Assert.Single(host.Engine.Sent);
        Assert.Equal("count-tray", sent.Request.PipelineId);
        Assert.Equal("line1-tray-000123", sent.Request.CorrelationId);
        Assert.Equal("tray-screw-a", sent.Request.ProfileId);
        Assert.Equal("tray.png", sent.FileName);
        Assert.Equal("image/png", sent.ContentType);
        Assert.Equal([1, 2, 3, 4, 5], sent.Bytes);
    }

    [Fact]
    public async Task Different_count_returns_ng()
    {
        using var host = new ApiTestHost();
        host.Engine.Handler = _ => FakeVisionEngine.Result(27);
        using var client = host.CreateClient();

        var body = await Json(await client.PostAsync(Url, ApiTestHost.Form()));

        Assert.Equal("NG", body.GetProperty("verdict").GetString());
        Assert.Equal("COUNT_MISMATCH", body.GetProperty("verdictReason").GetString());
        Assert.Equal(27, body.GetProperty("actualCount").GetInt32());
    }

    [Fact]
    public async Task Profile_without_expected_count_returns_null_verdict()
    {
        using var host = new ApiTestHost();
        using var client = host.CreateClient();

        var body = await Json(await client.PostAsync(Url, ApiTestHost.Form("parts-loose")));

        Assert.Equal(JsonValueKind.Null, body.GetProperty("verdict").ValueKind);
        Assert.Equal(JsonValueKind.Null, body.GetProperty("verdictReason").ValueKind);
        Assert.Equal(JsonValueKind.Null, body.GetProperty("expectedCount").ValueKind);
        Assert.Equal(30, body.GetProperty("actualCount").GetInt32());
    }

    [Fact]
    public async Task Image_quality_failure_returns_200_retake_with_quality()
    {
        using var host = new ApiTestHost();
        host.Engine.Handler = _ => throw FakeVisionEngine.Failure(
            ErrorCodes.EngineBadResponse, ErrorCategory.Validation, engineCode: "IMAGE_QUALITY", status: 422,
            engineRequestId: "engine-req-9",
            details: new Dictionary<string, JsonElement>
            {
                ["failed"] = JsonSerializer.SerializeToElement(FailedChecks),
                ["metrics"] = JsonSerializer.SerializeToElement(new Dictionary<string, double> { ["blur"] = 3.5 }),
            });
        using var client = host.CreateClient();

        using var response = await client.PostAsync(Url, ApiTestHost.Form());

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        var body = await Json(response);
        Assert.Equal("Retake", body.GetProperty("verdict").GetString());
        Assert.Equal("IMAGE_QUALITY", body.GetProperty("verdictReason").GetString());
        Assert.Equal(["blur"], body.GetProperty("quality").GetProperty("failed").EnumerateArray().Select(e => e.GetString()));
        Assert.Equal(3.5, body.GetProperty("quality").GetProperty("metrics").GetProperty("blur").GetDouble());
        Assert.Equal(["failed", "metrics"], Names(body.GetProperty("quality")));
        Assert.Empty(body.GetProperty("counts").EnumerateArray());
        Assert.Empty(body.GetProperty("objects").EnumerateArray());
        Assert.Empty(body.GetProperty("images").EnumerateArray());
        Assert.Equal(JsonValueKind.Null, body.GetProperty("actualCount").ValueKind);
        Assert.Equal("engine-req-9", body.GetProperty("engineRequestId").GetString());
    }

    [Fact]
    public async Task Tray_not_found_returns_200_retake_without_quality()
    {
        using var host = new ApiTestHost();
        host.Engine.Handler = _ => throw FakeVisionEngine.Failure(
            ErrorCodes.EngineBadResponse, ErrorCategory.Validation, engineCode: "TRAY_NOT_FOUND", status: 422);
        using var client = host.CreateClient();

        var body = await Json(await client.PostAsync(Url, ApiTestHost.Form()));

        Assert.Equal("TRAY_NOT_FOUND", body.GetProperty("verdictReason").GetString());
        Assert.Equal(JsonValueKind.Null, body.GetProperty("quality").ValueKind);
    }

    [Theory]
    [InlineData("IMAGE_INVALID", ErrorCategory.Validation, false, "IMAGE_INVALID", 422)]
    [InlineData("IMAGE_TOO_LARGE", ErrorCategory.Validation, false, "IMAGE_TOO_LARGE", 413)]
    [InlineData("PROFILE_MISCONFIGURED", ErrorCategory.Configuration, false, "NOT_FOUND", 500)]
    [InlineData("INTERNAL_ERROR", ErrorCategory.Internal, false, "HTTP_411", 500)]
    [InlineData("ENGINE_PROCESSING_FAILED", ErrorCategory.Processing, false, "OPERATION_FAILED", 502)]
    [InlineData("ENGINE_UNAVAILABLE", ErrorCategory.Unavailable, true, "BUSY", 503)]
    [InlineData("ENGINE_TIMEOUT", ErrorCategory.Timeout, true, "TIMEOUT", 504)]
    [InlineData("ENGINE_UNREACHABLE", ErrorCategory.Communication, true, null, 503)]
    [InlineData("ENGINE_BAD_RESPONSE", ErrorCategory.Communication, false, null, 502)]
    public async Task Engine_errors_become_problem_details_per_plan_table(
        string apiCode, ErrorCategory category, bool retryable, string? engineCode, int expectedStatus)
    {
        using var host = new ApiTestHost();
        host.Engine.Handler = _ => throw FakeVisionEngine.Failure(
            apiCode, category, retryable, engineCode, engineCode is null ? null : 500, engineRequestId: "engine-req-7");
        using var client = host.CreateClient();
        using var request = new HttpRequestMessage(HttpMethod.Post, Url) { Content = ApiTestHost.Form() };
        request.Headers.Add("X-Correlation-ID", "corr-42");

        using var response = await client.SendAsync(request);

        Assert.Equal(expectedStatus, (int)response.StatusCode);
        Assert.Equal("application/problem+json", response.Content.Headers.ContentType?.MediaType);
        Assert.Equal("corr-42", Assert.Single(response.Headers.GetValues("X-Correlation-ID")));
        var body = await Json(response);
        Assert.Equal(
            ["category", "code", "correlationId", "detail", "engineRequestId", "requestId", "retryable", "status", "title", "type"],
            Names(body));
        Assert.Equal(apiCode, body.GetProperty("code").GetString());
        Assert.Equal(category.ToString().ToLowerInvariant(), body.GetProperty("category").GetString());
        Assert.Equal(retryable, body.GetProperty("retryable").GetBoolean());
        Assert.Equal(expectedStatus, body.GetProperty("status").GetInt32());
        Assert.Equal("corr-42", body.GetProperty("correlationId").GetString());
        Assert.Equal("engine-req-7", body.GetProperty("engineRequestId").GetString());
        Assert.False(string.IsNullOrEmpty(body.GetProperty("requestId").GetString()));
        Assert.DoesNotContain("SECRET", body.GetProperty("detail").GetString(), StringComparison.Ordinal);
    }

    [Fact]
    public async Task Problem_without_engine_request_id_omits_that_key()
    {
        using var host = new ApiTestHost();
        host.Engine.Handler = _ => throw FakeVisionEngine.Failure(ErrorCodes.EngineUnreachable, ErrorCategory.Communication, true);
        using var client = host.CreateClient();

        var body = await Json(await client.PostAsync(Url, ApiTestHost.Form()));

        Assert.DoesNotContain("engineRequestId", Names(body));
    }

    [Fact]
    public async Task Unexpected_exception_is_a_500_without_stack_trace()
    {
        using var host = new ApiTestHost();
        host.Engine.Handler = _ => throw new InvalidOperationException("boom at Some.Secret.Class.Method");
        using var client = host.CreateClient();

        using var response = await client.PostAsync(Url, ApiTestHost.Form());

        Assert.Equal(HttpStatusCode.InternalServerError, response.StatusCode);
        var text = await response.Content.ReadAsStringAsync();
        Assert.DoesNotContain("boom", text, StringComparison.Ordinal);
        Assert.DoesNotContain("Secret", text, StringComparison.Ordinal);
        using var body = JsonDocument.Parse(text);
        Assert.Equal("INTERNAL_ERROR", body.RootElement.GetProperty("code").GetString());
        Assert.Equal("internal", body.RootElement.GetProperty("category").GetString());
    }

    [Fact]
    public async Task Unknown_profile_is_404_PROFILE_NOT_FOUND()
    {
        using var host = new ApiTestHost();
        using var client = host.CreateClient();

        using var response = await client.PostAsync(Url, ApiTestHost.Form("nope"));

        Assert.Equal(HttpStatusCode.NotFound, response.StatusCode);
        var body = await Json(response);
        Assert.Equal("PROFILE_NOT_FOUND", body.GetProperty("code").GetString());
        Assert.Equal("validation", body.GetProperty("category").GetString());
        Assert.Empty(host.Engine.Sent);
    }

    [Fact]
    public async Task Missing_count_slot_is_500_PROFILE_MISCONFIGURED_without_slot_names()
    {
        using var host = new ApiTestHost(new() { ["InspectionProfiles:1:CountSlot"] = "nonexistent-slot" });
        using var client = host.CreateClient();

        using var response = await client.PostAsync(Url, ApiTestHost.Form("parts-loose"));

        Assert.Equal(HttpStatusCode.InternalServerError, response.StatusCode);
        var text = await response.Content.ReadAsStringAsync();
        Assert.Contains("PROFILE_MISCONFIGURED", text, StringComparison.Ordinal);
        Assert.DoesNotContain("nonexistent-slot", text, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Missing_image_is_400_REQUEST_INVALID() =>
        await AssertRequestInvalid(ApiTestHost.Form(fileName: null));

    [Fact]
    public async Task Missing_profile_id_is_400_REQUEST_INVALID() =>
        await AssertRequestInvalid(ApiTestHost.Form(profileId: null));

    [Fact]
    public async Task Image_in_a_differently_named_field_is_400() =>
        await AssertRequestInvalid(ApiTestHost.Form(imageField: "file"));

    [Fact]
    public async Task Empty_image_is_400() =>
        await AssertRequestInvalid(ApiTestHost.Form(image: []));

    [Theory]
    [InlineData("tray.gif", "image/gif")]
    [InlineData("tray.png", "image/gif")]
    [InlineData("tray.gif", "image/png")]
    [InlineData("tray", "image/png")]
    [InlineData("tray.png", "application/octet-stream")]
    public async Task Unsupported_format_is_400(string fileName, string contentType) =>
        await AssertRequestInvalid(ApiTestHost.Form(fileName: fileName, contentType: contentType));

    [Theory]
    [InlineData("a.JPG", "image/jpeg")]
    [InlineData("a.jpeg", "image/jpeg")]
    [InlineData("a.PNG", "IMAGE/PNG")]
    [InlineData("a.bmp", "image/bmp")]
    [InlineData("a.tif", "image/tiff")]
    [InlineData("a.tiff", "image/tiff")]
    public async Task Supported_formats_are_accepted(string fileName, string contentType)
    {
        using var host = new ApiTestHost();
        using var client = host.CreateClient();

        using var response = await client.PostAsync(Url, ApiTestHost.Form(fileName: fileName, contentType: contentType));

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
    }

    [Fact]
    public async Task Two_images_are_400()
    {
        var form = ApiTestHost.Form();
        form.Add(new ByteArrayContent([1]), "image", "second.png");
        await AssertRequestInvalid(form);
    }

    [Fact]
    public async Task Non_multipart_request_is_400()
    {
        using var host = new ApiTestHost();
        using var client = host.CreateClient();

        using var response = await client.PostAsync(Url, JsonContent.Create(new { profileId = "tray-screw-a" }));

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Equal("REQUEST_INVALID", (await Json(response)).GetProperty("code").GetString());
    }

    [Fact]
    public async Task Image_over_MaxImageBytes_is_413_IMAGE_TOO_LARGE()
    {
        using var host = new ApiTestHost(new() { ["VisionEngine:MaxImageBytes"] = "1000" });
        using var client = host.CreateClient();

        using var response = await client.PostAsync(Url, ApiTestHost.Form(image: new byte[2000]));

        Assert.Equal(HttpStatusCode.RequestEntityTooLarge, response.StatusCode);
        Assert.Equal("IMAGE_TOO_LARGE", (await Json(response)).GetProperty("code").GetString());
        Assert.Empty(host.Engine.Sent);
    }

    [Fact]
    public async Task Request_body_over_the_limit_is_413_before_it_is_read()
    {
        using var host = new ApiTestHost(new() { ["VisionEngine:MaxImageBytes"] = "1000" });
        using var client = host.CreateClient();

        using var response = await client.PostAsync(Url, ApiTestHost.Form(image: new byte[2 * 1024 * 1024]));

        Assert.Equal(HttpStatusCode.RequestEntityTooLarge, response.StatusCode);
        Assert.Equal("IMAGE_TOO_LARGE", (await Json(response)).GetProperty("code").GetString());
        Assert.Empty(host.Engine.Sent);
    }

    [Fact]
    public async Task Chunked_body_over_the_multipart_limit_is_413_even_without_content_length()
    {
        using var host = new ApiTestHost(new() { ["VisionEngine:MaxImageBytes"] = "1000" });
        using var client = host.CreateClient();
        using var form = ApiTestHost.Form(image: new byte[2 * 1024 * 1024]);
        using var content = new UnknownLengthContent(await form.ReadAsByteArrayAsync(), form.Headers.ContentType!);

        using var response = await client.PostAsync(Url, content);

        Assert.Equal(HttpStatusCode.RequestEntityTooLarge, response.StatusCode);
        Assert.Equal("IMAGE_TOO_LARGE", (await Json(response)).GetProperty("code").GetString());
        Assert.Empty(host.Engine.Sent);
    }

    [Fact]
    public async Task Boundary_over_the_framework_limit_is_400_not_413()
    {
        using var host = new ApiTestHost();
        using var client = host.CreateClient();
        var boundary = new string('b', 200);
        var body = $"--{boundary}\r\nContent-Disposition: form-data; name=\"profileId\"\r\n\r\ntray-screw-a\r\n--{boundary}--\r\n";
        using var content = new ByteArrayContent(System.Text.Encoding.ASCII.GetBytes(body));
        content.Headers.ContentType = MediaTypeHeaderValue.Parse($"multipart/form-data; boundary={boundary}");

        using var response = await client.PostAsync(Url, content);

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        var problem = await Json(response);
        Assert.Equal("REQUEST_INVALID", problem.GetProperty("code").GetString());
    }

    [Fact]
    public async Task Hostile_quoted_file_name_is_accepted()
    {
        using var host = new ApiTestHost();
        using var client = host.CreateClient();
        using var form = new MultipartFormDataContent();
        form.Add(new StringContent("tray-screw-a"), "profileId");
        var file = new ByteArrayContent([1, 2, 3]);
        file.Headers.ContentType = MediaTypeHeaderValue.Parse("image/png");
        file.Headers.TryAddWithoutValidation("Content-Disposition", "form-data; name=\"image\"; filename=\"a\\\"b.png\"");
        form.Add(file);

        using var response = await client.PostAsync(Url, form);

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
    }

    [Fact]
    public async Task Image_exactly_at_MaxImageBytes_is_accepted()
    {
        using var host = new ApiTestHost(new() { ["VisionEngine:MaxImageBytes"] = "1000" });
        using var client = host.CreateClient();

        using var response = await client.PostAsync(Url, ApiTestHost.Form(image: new byte[1000]));

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
    }

    [Fact]
    public async Task Errors_without_a_correlation_header_get_a_generated_id_in_header_and_body()
    {
        using var host = new ApiTestHost();
        using var client = host.CreateClient();

        using var response = await client.PostAsync(Url, ApiTestHost.Form(fileName: null));

        var header = Assert.Single(response.Headers.GetValues("X-Correlation-ID"));
        Assert.Equal(header, (await Json(response)).GetProperty("correlationId").GetString());
    }

    [Fact]
    public async Task Cors_allows_configured_origin_and_exposes_correlation_header()
    {
        using var host = new ApiTestHost(new() { ["Cors:AllowedOrigins:0"] = "http://localhost:5173" }, environment: "Production");
        using var client = host.CreateClient();
        using var request = new HttpRequestMessage(HttpMethod.Get, "/api/v1/inspection-limits");
        request.Headers.Add("Origin", "http://localhost:5173");

        using var response = await client.SendAsync(request);

        Assert.Equal("http://localhost:5173", Assert.Single(response.Headers.GetValues("Access-Control-Allow-Origin")));
        Assert.Contains("X-Correlation-ID", Assert.Single(response.Headers.GetValues("Access-Control-Expose-Headers")), StringComparison.Ordinal);
    }

    [Fact]
    public async Task Cors_preflight_is_answered_for_allowed_origin_only()
    {
        using var host = new ApiTestHost(new() { ["Cors:AllowedOrigins:0"] = "http://localhost:5173" }, environment: "Production");
        using var client = host.CreateClient();

        using var allowed = Preflight("http://localhost:5173");
        using var allowedResponse = await client.SendAsync(allowed);
        using var denied = Preflight("http://evil.example");
        using var deniedResponse = await client.SendAsync(denied);

        Assert.True(allowedResponse.IsSuccessStatusCode);
        Assert.Equal("http://localhost:5173", Assert.Single(allowedResponse.Headers.GetValues("Access-Control-Allow-Origin")));
        Assert.False(deniedResponse.Headers.Contains("Access-Control-Allow-Origin"));
    }

    [Fact]
    public async Task Cors_is_off_when_no_origin_is_configured()
    {
        using var host = new ApiTestHost(environment: "Production");
        using var client = host.CreateClient();
        using var request = new HttpRequestMessage(HttpMethod.Get, "/health/live");
        request.Headers.Add("Origin", "http://localhost:5173");

        using var response = await client.SendAsync(request);

        Assert.False(response.Headers.Contains("Access-Control-Allow-Origin"));
    }

    [Fact]
    public async Task OpenApi_document_is_served_in_development_only()
    {
        using var development = new ApiTestHost();
        using var production = new ApiTestHost(environment: "Production");
        using var devClient = development.CreateClient();
        using var prodClient = production.CreateClient();

        using var devResponse = await devClient.GetAsync("/openapi/v1.json");
        using var prodResponse = await prodClient.GetAsync("/openapi/v1.json");

        Assert.Equal(HttpStatusCode.OK, devResponse.StatusCode);
        var paths = (await Json(devResponse)).GetProperty("paths");
        Assert.True(paths.TryGetProperty("/api/v1/inspections", out _));
        Assert.True(paths.TryGetProperty("/api/v1/inspection-profiles", out _));
        Assert.True(paths.TryGetProperty("/api/v1/inspection-limits", out _));
        Assert.Equal(HttpStatusCode.NotFound, prodResponse.StatusCode);
    }

    [Fact]
    public void Invalid_profile_configuration_stops_startup()
    {
        using var host = new ApiTestHost(new() { ["InspectionProfiles:1:Id"] = "tray-screw-a" });

        var ex = Assert.ThrowsAny<Exception>(host.CreateClient);

        Assert.Contains("used 2 times", ex.ToString(), StringComparison.Ordinal);
    }

    private static HttpRequestMessage Preflight(string origin)
    {
        var request = new HttpRequestMessage(HttpMethod.Options, "/api/v1/inspections");
        request.Headers.Add("Origin", origin);
        request.Headers.Add("Access-Control-Request-Method", "POST");
        return request;
    }

    private static async Task AssertRequestInvalid(MultipartFormDataContent form)
    {
        using var host = new ApiTestHost();
        using var client = host.CreateClient();
        using (form)
        {
            using var response = await client.PostAsync(Url, form);

            Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
            Assert.Equal("application/problem+json", response.Content.Headers.ContentType?.MediaType);
            var body = await Json(response);
            Assert.Equal("REQUEST_INVALID", body.GetProperty("code").GetString());
            Assert.Equal("validation", body.GetProperty("category").GetString());
            Assert.False(body.GetProperty("retryable").GetBoolean());
        }

        Assert.Empty(host.Engine.Sent);
    }

    /// <summary>Body có độ dài không biết trước: HttpClient gửi chunked, không có Content-Length.</summary>
    private sealed class UnknownLengthContent : HttpContent
    {
        private readonly byte[] _bytes;

        public UnknownLengthContent(byte[] bytes, MediaTypeHeaderValue contentType)
        {
            _bytes = bytes;
            Headers.ContentType = contentType;
        }

        protected override Task SerializeToStreamAsync(Stream stream, System.Net.TransportContext? context) =>
            stream.WriteAsync(_bytes, 0, _bytes.Length);

        protected override bool TryComputeLength(out long length)
        {
            length = -1;
            return false;
        }
    }
}
