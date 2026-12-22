using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using MVisionAIPlatform.Application.Abstractions;
using MVisionAIPlatform.Application.Exceptions;
using MVisionAIPlatform.Infrastructure.VisionEngine;
using MVisionAIPlatform.Shared.Enums;

namespace MVisionAIPlatform.UnitTests.VisionEngine;

public class VisionEngineClientTests
{
    private const string SuccessJson = """
        {
          "request_id": "9f3a1c", "correlation_id": "line1-tray-000123", "status": "succeeded",
          "image": {"format": "png", "width": 1920, "height": 1080, "channels": 3, "size_bytes": 5000},
          "pipeline": {"id": "count-tray", "version": 2, "source": "catalog", "overridden": false},
          "steps": [{"id": "tray", "index": 0, "operation": "tray.detect@1", "duration_ms": 4.5}],
          "timing": {"decode_ms": 12.0, "pipeline_ms": 120.1, "total_ms": 135.2},
          "counts": [{"slot": "objects", "label": "part", "value": 27, "method": "count.distance_peaks@1"}],
          "objects": [
            {"id": 1, "slot": "objects", "label": "part", "kind": "object", "confidence": null,
             "bbox": {"x": 10, "y": 20, "width": 30, "height": 30}, "centroid": {"x": 24.5, "y": 34.5},
             "area": 640.0, "polygon": [{"x": 10, "y": 20}, {"x": 40, "y": 20}], "attributes": {"circularity": 0.9}},
            {"id": 2, "slot": "objects", "label": "part", "kind": "object", "confidence": 0.75,
             "bbox": {"x": 50, "y": 60, "width": 5, "height": 6}, "centroid": {"x": 52, "y": 63},
             "area": 20, "attributes": {}}
          ],
          "images": [{"slot": "tray", "width": 4, "height": 3, "media_type": "image/png", "data": "AAEC"}],
          "future_field": {"ignored": true}
        }
        """;

    private static readonly byte[] ImageBytes = MakeImage();

    private static byte[] MakeImage()
    {
        var bytes = new byte[5000];
        new Random(42).NextBytes(bytes);
        // Chuỗi CRLF và byte cao trong dữ liệu ảnh không được làm hỏng multipart.
        bytes[10] = 13;
        bytes[11] = 10;
        return bytes;
    }

    private static VisionRequest Request(string? correlationId = "line1-tray-000123") => new(
        "count-tray",
        new Dictionary<string, IReadOnlyDictionary<string, JsonElement>>
        {
            ["tray"] = new Dictionary<string, JsonElement> { ["mode"] = JsonSerializer.SerializeToElement("fixed") },
        },
        ["tray"],
        IncludePolygons: true,
        CorrelationId: correlationId,
        ProfileId: "tray-screw-a");

    private static (VisionEngineClient Client, FakeTimeProvider Time) Create(
        FakeEngineHandler handler,
        VisionEngineOptions? options = null,
        ILogger<VisionEngineClient>? logger = null)
    {
        options ??= new VisionEngineOptions { BaseUrl = "http://engine.test:8000" };
        var time = new FakeTimeProvider(TimeSpan.FromSeconds(options.TimeoutSeconds));
        var http = new HttpClient(handler)
        {
            BaseAddress = new Uri(options.BaseUrl.TrimEnd('/') + "/"),
            Timeout = Timeout.InfiniteTimeSpan,
        };
        var client = new VisionEngineClient(
            http,
            Options.Create(options),
            new VisionEngineGate(options.MaxConcurrentRequests),
            time,
            logger ?? NullLogger<VisionEngineClient>.Instance);
        return (client, time);
    }

    private static Task<VisionResult> Process(
        VisionEngineClient client, VisionRequest? request = null, Stream? image = null, CancellationToken ct = default) =>
        client.ProcessAsync(request ?? Request(), image ?? new MemoryStream(ImageBytes), "tray.png", "image/png", ct);

    private static async Task<VisionEngineException> Fails(Task<VisionResult> task) =>
        await Assert.ThrowsAsync<VisionEngineException>(() => task);

    private static HttpResponseMessage Ok() => FakeEngineHandler.Json(HttpStatusCode.OK, SuccessJson);

    private static Func<CapturedRequest, CancellationToken, Task<HttpResponseMessage>> Always(int status, string code) =>
        (_, _) => Task.FromResult(FakeEngineHandler.Problem(status, code));

    [Fact]
    public async Task Process_maps_a_successful_response()
    {
        var handler = new FakeEngineHandler().Enqueue(Ok());
        var (client, _) = Create(handler);

        var result = await Process(client);

        Assert.Equal("9f3a1c", result.EngineRequestId);
        Assert.Equal("line1-tray-000123", result.CorrelationId);
        Assert.Equal(new VisionImageInfo(1920, 1080), result.Image);
        Assert.Equal(new VisionPipelineRef("count-tray", 2), result.Pipeline);
        Assert.Equal(new VisionTiming(12.0, 120.1, 135.2), result.Timing);
        Assert.Equal(new VisionCount("objects", "part", 27, "count.distance_peaks@1"), Assert.Single(result.Counts));
        Assert.Equal(2, result.Objects.Count);
        var first = result.Objects[0];
        Assert.Null(first.Confidence);
        Assert.Equal(new VisionBox(10, 20, 30, 30), first.Bbox);
        Assert.Equal(new VisionPoint(24.5, 34.5), first.Centroid);
        Assert.Equal(2, first.Polygon!.Count);
        Assert.Equal(0.9, first.Attributes["circularity"].GetDouble());
        Assert.Equal(0.75, result.Objects[1].Confidence);
        Assert.Null(result.Objects[1].Polygon);
        Assert.Empty(result.Objects[1].Attributes);
        Assert.Equal(new VisionImage("tray", 4, 3, "image/png", "AAEC"), Assert.Single(result.Images));
    }

    [Fact]
    public async Task Process_sends_multipart_with_named_parts_types_and_content_length()
    {
        var handler = new FakeEngineHandler().Enqueue(Ok());
        var (client, _) = Create(handler);

        await Process(client);

        var sent = Assert.Single(handler.Requests);
        Assert.Equal(HttpMethod.Post, sent.Method);
        Assert.Equal("/v1/process", sent.PathAndQuery);
        Assert.Equal(sent.Body.Length, sent.ContentLength);

        var request = Assert.Single(sent.Parts, p => p.Name == "request");
        Assert.StartsWith("application/json", request.ContentType, StringComparison.Ordinal);
        Assert.Null(request.FileName);
        using var json = JsonDocument.Parse(request.Body);
        var root = json.RootElement;
        Assert.Equal("count-tray", root.GetProperty("pipeline_id").GetString());
        Assert.Equal("fixed", root.GetProperty("overrides").GetProperty("tray").GetProperty("mode").GetString());
        Assert.Equal("tray", root.GetProperty("options").GetProperty("return_images")[0].GetString());
        Assert.True(root.GetProperty("options").GetProperty("include_polygons").GetBoolean());

        var image = Assert.Single(sent.Parts, p => p.Name == "image");
        Assert.Equal("image/png", image.ContentType);
        Assert.Equal("image.png", image.FileName);
        Assert.Equal(ImageBytes, image.Body);
    }

    [Theory]
    [InlineData("a\"b.png", "image.png")]
    [InlineData("line1\r\nInjected: yes.jpg", "image.jpg")]
    [InlineData("C:\\dir\\photo.PNG", "image.PNG")]
    [InlineData("noextension", "image")]
    [InlineData("weird.p\"ng", "image")]
    [InlineData("tiếng-việt.tiff", "image.tiff")]
    [InlineData("", "image")]
    public async Task Process_never_sends_the_users_file_name_to_the_engine(string fileName, string expectedSent)
    {
        var handler = new FakeEngineHandler().Enqueue(Ok());
        var (client, _) = Create(handler);

        await client.ProcessAsync(Request(), new MemoryStream(ImageBytes), fileName, "image/png", CancellationToken.None);

        var image = Assert.Single(Assert.Single(handler.Requests).Parts, p => p.Name == "image");
        Assert.Equal(expectedSent, image.FileName);
    }

    [Fact]
    public async Task Process_sends_correlation_header_and_never_request_id()
    {
        var handler = new FakeEngineHandler().Enqueue(Ok());
        var (client, _) = Create(handler);

        await Process(client);

        var sent = Assert.Single(handler.Requests);
        Assert.Equal("line1-tray-000123", sent.Headers["X-Correlation-ID"]);
        Assert.DoesNotContain(sent.HeaderNames, n => n.Equals("X-Request-ID", StringComparison.OrdinalIgnoreCase));
    }

    [Theory]
    [InlineData(null)]
    [InlineData("has space")]
    public async Task Process_omits_missing_or_invalid_correlation_id(string? correlationId)
    {
        var handler = new FakeEngineHandler().Enqueue(Ok());
        var (client, _) = Create(handler);

        await Process(client, Request(correlationId));

        Assert.DoesNotContain(Assert.Single(handler.Requests).HeaderNames, n => n == "X-Correlation-ID");
    }

    [Fact]
    public async Task Process_rejects_a_non_seekable_stream()
    {
        var (client, _) = Create(new FakeEngineHandler());
        using var stream = new NonSeekableStream();

        await Assert.ThrowsAsync<ArgumentException>(() => Process(client, image: stream));
    }

    [Theory]
    [InlineData(422, "IMAGE_QUALITY", "IMAGE_QUALITY", ErrorCategory.Validation, false, true)]
    [InlineData(422, "TRAY_NOT_FOUND", "TRAY_NOT_FOUND", ErrorCategory.Validation, false, true)]
    [InlineData(422, "IMAGE_INVALID", "IMAGE_INVALID", ErrorCategory.Validation, false, false)]
    [InlineData(413, "IMAGE_TOO_LARGE", "IMAGE_TOO_LARGE", ErrorCategory.Validation, false, false)]
    [InlineData(422, "REQUEST_INVALID", "PROFILE_MISCONFIGURED", ErrorCategory.Configuration, false, false)]
    [InlineData(404, "NOT_FOUND", "PROFILE_MISCONFIGURED", ErrorCategory.Configuration, false, false)]
    [InlineData(500, "CONFIGURATION_INVALID", "PROFILE_MISCONFIGURED", ErrorCategory.Configuration, false, false)]
    [InlineData(411, "HTTP_411", "INTERNAL_ERROR", ErrorCategory.Internal, false, false)]
    [InlineData(500, "OPERATION_FAILED", "ENGINE_PROCESSING_FAILED", ErrorCategory.Processing, false, false)]
    [InlineData(500, "INTERNAL_ERROR", "ENGINE_PROCESSING_FAILED", ErrorCategory.Processing, false, false)]
    [InlineData(503, "MODEL_UNAVAILABLE", "ENGINE_UNAVAILABLE", ErrorCategory.Unavailable, true, false)]
    [InlineData(503, "BUSY", "ENGINE_UNAVAILABLE", ErrorCategory.Unavailable, true, false)]
    [InlineData(504, "TIMEOUT", "ENGINE_TIMEOUT", ErrorCategory.Timeout, true, false)]
    [InlineData(500, "SOMETHING_NEW", "ENGINE_BAD_RESPONSE", ErrorCategory.Communication, false, false)]
    [InlineData(418, "HTTP_418", "ENGINE_BAD_RESPONSE", ErrorCategory.Communication, false, false)]
    [InlineData(405, "HTTP_405", "ENGINE_BAD_RESPONSE", ErrorCategory.Communication, false, false)]
    [InlineData(404, "HTTP_404", "ENGINE_BAD_RESPONSE", ErrorCategory.Communication, false, false)]
    [InlineData(422, "TIMEOUT", "ENGINE_BAD_RESPONSE", ErrorCategory.Communication, false, false)]
    public async Task Process_maps_engine_errors_per_plan_table(
        int status, string code, string apiCode, ErrorCategory category, bool retryable, bool isRetake)
    {
        var handler = new FakeEngineHandler { Fallback = Always(status, code) };
        var (client, _) = Create(handler, new VisionEngineOptions { BaseUrl = "http://engine.test", BusyRetryCount = 0 });

        var ex = await Fails(Process(client));

        Assert.Equal(apiCode, ex.ApiCode);
        Assert.Equal(category, ex.Category);
        Assert.Equal(retryable, ex.Retryable);
        Assert.Equal(isRetake, ex.IsRetake);
        Assert.Equal(status, ex.EngineStatus);
        if (apiCode != ErrorCodes.EngineBadResponse)
        {
            Assert.Equal(code, ex.EngineCode);
            Assert.Equal("engine-req-1", ex.EngineRequestId);
        }
    }

    [Fact]
    public async Task Image_quality_keeps_details_for_the_retake_result()
    {
        var handler = new FakeEngineHandler().Enqueue(FakeEngineHandler.Problem(
            422, "IMAGE_QUALITY", detailsJson: """{"failed":["blur"],"metrics":{"blur":3.5}}"""));
        var (client, _) = Create(handler);

        var ex = await Fails(Process(client));

        Assert.Equal("blur", ex.Details!["failed"][0].GetString());
        Assert.Equal(3.5, ex.Details["metrics"].GetProperty("blur").GetDouble());
    }

    [Theory]
    [InlineData(500, "not json at all")]
    [InlineData(500, "")]
    [InlineData(500, "null")]
    [InlineData(502, "{\"detail\":\"no code field\"}")]
    [InlineData(200, "{ broken")]
    [InlineData(200, "{\"request_id\":\"x\"}")]
    public async Task Process_treats_invalid_json_as_bad_response(int status, string body)
    {
        var handler = new FakeEngineHandler().Enqueue(FakeEngineHandler.Json((HttpStatusCode)status, body));
        var (client, _) = Create(handler);

        var ex = await Fails(Process(client));

        Assert.Equal(ErrorCodes.EngineBadResponse, ex.ApiCode);
        Assert.Equal(ErrorCategory.Communication, ex.Category);
        Assert.False(ex.Retryable);
        Assert.Single(handler.Requests);
    }

    [Theory]
    [InlineData("image")]
    [InlineData("pipeline")]
    [InlineData("timing")]
    [InlineData("counts")]
    [InlineData("objects")]
    [InlineData("images")]
    [InlineData("steps")]
    [InlineData("request_id")]
    public async Task Process_treats_null_required_fields_as_bad_response(string field)
    {
        var node = System.Text.Json.Nodes.JsonNode.Parse(SuccessJson)!.AsObject();
        node[field] = null;
        var handler = new FakeEngineHandler().Enqueue(FakeEngineHandler.Json(HttpStatusCode.OK, node.ToJsonString()));
        var (client, _) = Create(handler);

        var ex = await Fails(Process(client));

        Assert.Equal(ErrorCodes.EngineBadResponse, ex.ApiCode);
        Assert.Equal(ErrorCategory.Communication, ex.Category);
    }

    [Theory]
    [InlineData("""{"id":1,"slot":"o","label":"l","kind":"object","bbox":null,"centroid":{"x":1,"y":1},"area":1}""")]
    [InlineData("""{"id":1,"slot":"o","label":"l","kind":"object","bbox":{"x":1,"y":1,"width":1,"height":1},"centroid":null,"area":1}""")]
    [InlineData("""null""")]
    public async Task Process_treats_null_inside_objects_as_bad_response(string objectJson)
    {
        var node = System.Text.Json.Nodes.JsonNode.Parse(SuccessJson)!.AsObject();
        node["objects"] = new System.Text.Json.Nodes.JsonArray(System.Text.Json.Nodes.JsonNode.Parse(objectJson));
        var handler = new FakeEngineHandler().Enqueue(FakeEngineHandler.Json(HttpStatusCode.OK, node.ToJsonString()));
        var (client, _) = Create(handler);

        var ex = await Fails(Process(client));

        Assert.Equal(ErrorCodes.EngineBadResponse, ex.ApiCode);
    }

    [Theory]
    [InlineData("""{"id":"p","steps":null}""")]
    [InlineData("""{"id":"p","steps":[null]}""")]
    [InlineData("""{"id":null,"steps":[]}""")]
    public async Task GetPipeline_treats_null_required_fields_as_bad_response(string json)
    {
        var handler = new FakeEngineHandler().Enqueue(FakeEngineHandler.Json(HttpStatusCode.OK, json));
        var (client, _) = Create(handler);

        var ex = await Assert.ThrowsAsync<VisionEngineException>(() => client.GetPipelineAsync("p", CancellationToken.None));

        Assert.Equal(ErrorCodes.EngineBadResponse, ex.ApiCode);
    }

    [Fact]
    public async Task CheckReady_treats_null_status_as_bad_response()
    {
        var handler = new FakeEngineHandler().Enqueue(FakeEngineHandler.Json(HttpStatusCode.OK, """{"status":null,"version":"1"}"""));
        var (client, _) = Create(handler);

        var ex = await Assert.ThrowsAsync<VisionEngineException>(() => client.CheckReadyAsync(CancellationToken.None));

        Assert.Equal(ErrorCodes.EngineBadResponse, ex.ApiCode);
    }

    [Fact]
    public async Task Busy_is_retried_and_second_attempt_carries_full_image_and_request()
    {
        var busy = FakeEngineHandler.Problem(503, "BUSY");
        busy.Headers.RetryAfter = new RetryConditionHeaderValue(TimeSpan.FromSeconds(3));
        var handler = new FakeEngineHandler().Enqueue(busy).Enqueue(Ok());
        var (client, time) = Create(handler);

        var result = await Process(client);

        Assert.Equal("9f3a1c", result.EngineRequestId);
        Assert.Equal(2, handler.Requests.Count);
        Assert.Equal([TimeSpan.FromSeconds(3)], time.Delays);
        var (first, second) = (handler.Requests[0], handler.Requests[1]);
        Assert.Equal(first.ContentLength, second.ContentLength);
        foreach (var attempt in new[] { first, second })
        {
            Assert.Equal(ImageBytes, Assert.Single(attempt.Parts, p => p.Name == "image").Body);
            Assert.Equal(
                Encoding.UTF8.GetString(Assert.Single(first.Parts, p => p.Name == "request").Body),
                Encoding.UTF8.GetString(Assert.Single(attempt.Parts, p => p.Name == "request").Body));
        }
    }

    [Fact]
    public async Task Busy_without_retry_after_waits_one_second()
    {
        var handler = new FakeEngineHandler().Enqueue(FakeEngineHandler.Problem(503, "BUSY")).Enqueue(Ok());
        var (client, time) = Create(handler);

        await Process(client);

        Assert.Equal([TimeSpan.FromSeconds(1)], time.Delays);
    }

    [Fact]
    public async Task Busy_gives_up_after_BusyRetryCount_retries()
    {
        var handler = new FakeEngineHandler { Fallback = Always(503, "BUSY") };
        var (client, _) = Create(handler);

        var ex = await Fails(Process(client));

        Assert.Equal(ErrorCodes.EngineUnavailable, ex.ApiCode);
        Assert.Equal(3, handler.Requests.Count);
    }

    [Theory]
    [InlineData(500, "OPERATION_FAILED")]
    [InlineData(504, "TIMEOUT")]
    [InlineData(422, "IMAGE_INVALID")]
    [InlineData(503, "MODEL_UNAVAILABLE")]
    public async Task Other_errors_are_not_retried(int status, string code)
    {
        var handler = new FakeEngineHandler { Fallback = Always(status, code) };
        var (client, time) = Create(handler);

        await Fails(Process(client));

        Assert.Single(handler.Requests);
        Assert.Empty(time.Delays);
    }

    [Fact]
    public async Task Connection_failure_is_retried_then_succeeds()
    {
        var handler = new FakeEngineHandler()
            .EnqueueThrow(new HttpRequestException("refused"))
            .Enqueue(Ok());
        var (client, _) = Create(handler);

        await Process(client);

        Assert.Equal(2, handler.Requests.Count);
        Assert.Equal(ImageBytes, Assert.Single(handler.Requests[1].Parts, p => p.Name == "image").Body);
    }

    [Fact]
    public async Task Connection_failure_reports_unreachable_when_retries_run_out()
    {
        var handler = new FakeEngineHandler { Fallback = (_, _) => throw new HttpRequestException("refused") };
        var (client, _) = Create(handler);

        var ex = await Fails(Process(client));

        Assert.Equal(ErrorCodes.EngineUnreachable, ex.ApiCode);
        Assert.Equal(ErrorCategory.Communication, ex.Category);
        Assert.True(ex.Retryable);
        Assert.IsType<HttpRequestException>(ex.InnerException);
        Assert.Equal(3, handler.Requests.Count);
    }

    [Fact]
    public async Task Caller_cancellation_is_rethrown_not_reported_as_timeout()
    {
        using var cts = new CancellationTokenSource();
        var handler = new FakeEngineHandler().Enqueue(async (_, ct) =>
        {
            await cts.CancelAsync();
            await Task.Delay(Timeout.Infinite, ct);
            return Ok();
        });
        var (client, _) = Create(handler);

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Process(client, ct: cts.Token));

        Assert.Single(handler.Requests);
    }

    [Fact]
    public async Task Per_attempt_timeout_is_reported_as_engine_timeout_without_retry()
    {
        FakeTimeProvider? time = null;
        var handler = new FakeEngineHandler().Enqueue(async (_, ct) =>
        {
            time!.FireTimeoutsNow();
            await Task.Delay(Timeout.Infinite, ct);
            return Ok();
        });
        VisionEngineClient client;
        (client, time) = Create(handler);

        var ex = await Fails(Process(client));

        Assert.Equal(ErrorCodes.EngineTimeout, ex.ApiCode);
        Assert.Equal(ErrorCategory.Timeout, ex.Category);
        Assert.True(ex.Retryable);
        Assert.Null(ex.EngineStatus);
        Assert.Single(handler.Requests);
    }

    [Fact]
    public async Task Concurrent_calls_never_exceed_MaxConcurrentRequests()
    {
        var release = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var current = 0;
        var max = 0;
        var handler = new FakeEngineHandler
        {
            Fallback = async (_, _) =>
            {
                var now = Interlocked.Increment(ref current);
                InterlockedMax(ref max, now);
                await release.Task;
                Interlocked.Decrement(ref current);
                return Ok();
            },
        };
        var (client, _) = Create(handler, new VisionEngineOptions { BaseUrl = "http://engine.test", MaxConcurrentRequests = 2 });

        var calls = Enumerable.Range(0, 6).Select(_ => Process(client)).ToArray();
        await WaitUntil(() => Volatile.Read(ref current) == 2);
        for (var i = 0; i < 50; i++)
        {
            await Task.Yield();
        }

        Assert.Equal(2, Volatile.Read(ref current));
        release.SetResult();
        await Task.WhenAll(calls);

        Assert.Equal(2, max);
        Assert.Equal(6, handler.Requests.Count);
    }

    [Fact]
    public async Task Gate_is_released_while_waiting_for_retry_after()
    {
        var handler = new FakeEngineHandler()
            .Enqueue(FakeEngineHandler.Problem(503, "BUSY"))
            .Enqueue(Ok())
            .Enqueue(Ok());
        var (client, time) = Create(
            handler, new VisionEngineOptions { BaseUrl = "http://engine.test", MaxConcurrentRequests = 1 });
        time.HoldDelays = true;

        var first = Process(client);
        await WaitUntil(() => time.HeldCount == 1);
        // Với MaxConcurrentRequests = 1, lời gọi này chỉ chạy được nếu lời gọi đầu đã nhả chỗ lúc chờ Retry-After.
        var second = await Process(client).WaitAsync(TimeSpan.FromSeconds(10));

        Assert.NotNull(second);
        Assert.False(first.IsCompleted);
        time.ReleaseHeld();
        Assert.NotNull(await first);
    }

    [Fact]
    public async Task Each_attempt_logs_structured_fields_and_never_the_image()
    {
        var logger = new ListLogger<VisionEngineClient>();
        var handler = new FakeEngineHandler().Enqueue(FakeEngineHandler.Problem(503, "BUSY")).Enqueue(Ok());
        var (client, _) = Create(handler, logger: logger);

        await Process(client);

        Assert.Equal(2, logger.Entries.Count);
        var failed = logger.Entries[0];
        Assert.Equal(1, failed["Attempt"]);
        Assert.Equal("BUSY", failed["EngineCode"]);
        Assert.Equal(503, failed["EngineStatus"]);
        Assert.Equal("tray-screw-a", failed["ProfileId"]);
        Assert.Equal("count-tray", failed["PipelineId"]);
        Assert.Equal((long)ImageBytes.Length, failed["ImageBytes"]);
        var ok = logger.Entries[1];
        Assert.Equal(2, ok["Attempt"]);
        Assert.Equal("9f3a1c", ok["EngineRequestId"]);
    }

    [Fact]
    public async Task GetPipeline_returns_step_ids_using_index_when_id_is_missing()
    {
        var handler = new FakeEngineHandler().Enqueue(FakeEngineHandler.Json(
            HttpStatusCode.OK,
            """{"id":"count-tray","version":1,"description":"d","steps":[{"op":"image.crop@1","id":"tray"},{"op":"x"}]}"""));
        var (client, _) = Create(handler);

        var pipeline = await client.GetPipelineAsync("count-tray", CancellationToken.None);

        Assert.Equal(["tray", "1"], pipeline!.StepIds);
        Assert.Equal("/v1/pipelines/count-tray", handler.Requests[0].PathAndQuery);
    }

    [Fact]
    public async Task GetPipeline_returns_null_when_engine_has_no_such_pipeline()
    {
        var handler = new FakeEngineHandler().Enqueue(FakeEngineHandler.Problem(404, "NOT_FOUND"));
        var (client, _) = Create(handler);

        Assert.Null(await client.GetPipelineAsync("missing", CancellationToken.None));
    }

    [Fact]
    public async Task GetPipeline_throws_on_other_errors()
    {
        var handler = new FakeEngineHandler().Enqueue(FakeEngineHandler.Problem(500, "INTERNAL_ERROR"));
        var (client, _) = Create(handler);

        var ex = await Assert.ThrowsAsync<VisionEngineException>(
            () => client.GetPipelineAsync("p", CancellationToken.None));

        Assert.Equal(ErrorCodes.EngineProcessingFailed, ex.ApiCode);
    }

    [Fact]
    public async Task CheckReady_succeeds_when_engine_reports_ok()
    {
        var handler = new FakeEngineHandler().Enqueue(
            FakeEngineHandler.Json(HttpStatusCode.OK, """{"status":"ok","version":"0.1.0"}"""));
        var (client, _) = Create(handler);

        await client.CheckReadyAsync(CancellationToken.None);

        Assert.Equal("/health/ready", handler.Requests[0].PathAndQuery);
    }

    [Fact]
    public async Task CheckReady_reports_unreachable_engine()
    {
        var handler = new FakeEngineHandler().EnqueueThrow(new HttpRequestException("refused"));
        var (client, _) = Create(handler);

        var ex = await Assert.ThrowsAsync<VisionEngineException>(() => client.CheckReadyAsync(CancellationToken.None));

        Assert.Equal(ErrorCodes.EngineUnreachable, ex.ApiCode);
    }

    private static void InterlockedMax(ref int target, int value)
    {
        int seen;
        do
        {
            seen = Volatile.Read(ref target);
        }
        while (value > seen && Interlocked.CompareExchange(ref target, value, seen) != seen);
    }

    private static async Task WaitUntil(Func<bool> condition)
    {
        var deadline = DateTime.UtcNow.AddSeconds(10);
        while (!condition())
        {
            Assert.True(DateTime.UtcNow < deadline, "Điều kiện không đạt trong 10 giây.");
            await Task.Yield();
        }
    }

    private sealed class NonSeekableStream : Stream
    {
        public override bool CanRead => true;

        public override bool CanSeek => false;

        public override bool CanWrite => false;

        public override long Length => throw new NotSupportedException();

        public override long Position
        {
            get => throw new NotSupportedException();
            set => throw new NotSupportedException();
        }

        public override void Flush()
        {
        }

        public override int Read(byte[] buffer, int offset, int count) => 0;

        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();

        public override void SetLength(long value) => throw new NotSupportedException();

        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }
}
