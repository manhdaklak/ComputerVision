using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using MVisionAIPlatform.Application.Abstractions;
using MVisionAIPlatform.Application.Exceptions;
using MVisionAIPlatform.Infrastructure.VisionEngine.Contracts;
using MVisionAIPlatform.Shared.Constants;

namespace MVisionAIPlatform.Infrastructure.VisionEngine;

/// <summary>Client HTTP gọi engine Python (plan mục 8).</summary>
internal sealed partial class VisionEngineClient(
    HttpClient http,
    IOptions<VisionEngineOptions> options,
    VisionEngineGate gate,
    TimeProvider time,
    ILogger<VisionEngineClient> logger) : IVisionEngine
{
    private static readonly TimeSpan DefaultRetryAfter = TimeSpan.FromSeconds(1);
    private static readonly TimeSpan MaxRetryAfter = TimeSpan.FromSeconds(30);

    private static readonly JsonSerializerOptions Json = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        DefaultIgnoreCondition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull,
        // Trường không-nullable của DTO mà engine gửi null thì là JsonException (thành ENGINE_BAD_RESPONSE), không phải NRE về sau.
        RespectNullableAnnotations = true,
    };

    private readonly VisionEngineOptions _options = options.Value;

    public async Task<VisionResult> ProcessAsync(
        VisionRequest request,
        Stream image,
        string fileName,
        string contentType,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(image);
        if (!image.CanSeek)
        {
            throw new ArgumentException("Stream ảnh phải seekable để gửi lại khi retry.", nameof(image));
        }

        var maxAttempts = _options.BusyRetryCount + 1;
        for (var attempt = 1; ; attempt++)
        {
            var started = time.GetTimestamp();
            EngineResponse? response = null;
            VisionEngineException failure;
            try
            {
                response = await SendProcessAttemptAsync(
                    request, image, fileName, contentType, cancellationToken);
                if (response.Status == (int)HttpStatusCode.OK)
                {
                    var result = ParseResult(response);
                    LogSuccess(request, result, image.Length, attempt, time.GetElapsedTime(started));
                    return result;
                }

                failure = ParseError(response);
            }
            catch (VisionEngineException ex)
            {
                failure = ex;
            }

            LogFailure(request, failure, image.Length, attempt, time.GetElapsedTime(started));

            var busy = EngineErrorMapper.IsBusy(failure);
            var unreachable = failure.ApiCode == ErrorCodes.EngineUnreachable;
            if (attempt >= maxAttempts || !(busy || unreachable))
            {
                throw failure;
            }

            // Cổng đã được nhả trong SendProcessAttemptAsync nên lúc chờ không giữ chỗ của request khác.
            var delay = busy ? response?.RetryAfter ?? DefaultRetryAfter : DefaultRetryAfter;
            await Task.Delay(
                delay > MaxRetryAfter ? MaxRetryAfter : delay, time, cancellationToken);
        }
    }

    public async Task<VisionPipeline?> GetPipelineAsync(string pipelineId, CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(pipelineId);

        using var message = new HttpRequestMessage(
            HttpMethod.Get, "v1/pipelines/" + Uri.EscapeDataString(pipelineId));
        var response = await SendAsync(message, cancellationToken);
        if (response.Status != (int)HttpStatusCode.OK)
        {
            var error = ParseError(response);
            return error is { EngineCode: EngineErrorMapper.NotFoundCode, EngineStatus: 404 } ? null : throw error;
        }

        var definition = Deserialize<PipelineDefinitionDto>(response);
        NoNullItems(definition.Steps, "steps", response.Status);
        return new VisionPipeline(
            definition.Id,
            [.. definition.Steps.Select((step, index) => step.Id ?? index.ToString(System.Globalization.CultureInfo.InvariantCulture))]);
    }

    public async Task CheckReadyAsync(CancellationToken cancellationToken)
    {
        using var message = new HttpRequestMessage(HttpMethod.Get, "health/ready");
        var response = await SendAsync(message, cancellationToken);
        if (response.Status != (int)HttpStatusCode.OK)
        {
            throw ParseError(response);
        }

        var health = Deserialize<HealthResponseDto>(response);
        if (health.Status != "ok")
        {
            throw EngineErrorMapper.BadResponse(
                $"Engine báo health status '{health.Status}'.", response.Status);
        }
    }

    private async Task<EngineResponse> SendProcessAttemptAsync(
        VisionRequest request,
        Stream image,
        string fileName,
        string contentType,
        CancellationToken cancellationToken)
    {
        await gate.WaitAsync(cancellationToken);
        try
        {
            using var message = BuildProcessMessage(request, image, fileName, contentType);
            return await SendAsync(message, cancellationToken);
        }
        finally
        {
            gate.Release();
        }
    }

    private static HttpRequestMessage BuildProcessMessage(
        VisionRequest request, Stream image, string fileName, string contentType)
    {
        image.Position = 0;

        var dto = new ProcessRequestDto
        {
            PipelineId = request.PipelineId,
            Overrides = request.Overrides?.ToDictionary(
                step => step.Key, step => step.Value.ToDictionary(p => p.Key, p => p.Value)),
            Options = new ProcessOptionsDto
            {
                ReturnImages = request.ReturnImageSlots,
                IncludePolygons = request.IncludePolygons,
            },
        };

        var form = new MultipartFormDataContent();
        form.Add(new StringContent(JsonSerializer.Serialize(dto, Json), Encoding.UTF8, "application/json"), "request");

        var imageContent = new StreamContent(new LeaveOpenStream(image));
        imageContent.Headers.ContentType = MediaTypeHeaderValue.TryParse(contentType, out var parsed)
            ? parsed
            : new MediaTypeHeaderValue("application/octet-stream");
        form.Add(imageContent, "image", EngineFileName(fileName));

        var message = new HttpRequestMessage(HttpMethod.Post, "v1/process") { Content = form };
        if (CorrelationIdFormat.IsValid(request.CorrelationId))
        {
            message.Headers.TryAddWithoutValidation(HeaderNames.CorrelationId, request.CorrelationId);
        }

        return message;
    }

    /// <summary>
    /// Tên file người dùng không được gửi sang engine: ký tự <c>"</c> hoặc CR/LF làm hỏng header Content-Disposition
    /// và engine không cần tên. Chỉ giữ phần mở rộng an toàn để engine còn đoán được định dạng.
    /// </summary>
    internal static string EngineFileName(string? fileName)
    {
        var match = fileName is null ? null : SafeExtension().Match(fileName);
        return match is { Success: true } ? "image" + match.Value : "image";
    }

    [GeneratedRegex(@"\.[A-Za-z0-9]{1,5}\z", RegexOptions.CultureInvariant)]
    private static partial Regex SafeExtension();

    private async Task<EngineResponse> SendAsync(HttpRequestMessage message, CancellationToken cancellationToken)
    {
        var timeout = TimeSpan.FromSeconds(_options.TimeoutSeconds);
        using var timeoutSource = new CancellationTokenSource(timeout, time);
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(
            cancellationToken, timeoutSource.Token);
        try
        {
            using var response = await http.SendAsync(message, HttpCompletionOption.ResponseContentRead, linked.Token);
            var body = await response.Content.ReadAsStringAsync(linked.Token);
            return new EngineResponse((int)response.StatusCode, body, response.Headers.RetryAfter?.Delta);
        }
        catch (OperationCanceledException ex)
            when (!cancellationToken.IsCancellationRequested && timeoutSource.IsCancellationRequested)
        {
            throw EngineErrorMapper.Timeout(timeout, ex);
        }
        catch (HttpRequestException ex)
        {
            throw EngineErrorMapper.Unreachable(ex);
        }
    }

    private static VisionEngineException ParseError(EngineResponse response)
    {
        ProblemDetailsDto? problem;
        try
        {
            problem = JsonSerializer.Deserialize<ProblemDetailsDto>(response.Body, Json);
        }
        catch (JsonException ex)
        {
            return EngineErrorMapper.BadResponse(
                $"Engine trả {response.Status} với body không phải ProblemDetails.", response.Status, inner: ex);
        }

        return problem is null
            ? EngineErrorMapper.BadResponse($"Engine trả {response.Status} với body rỗng.", response.Status)
            : EngineErrorMapper.Map(response.Status, problem);
    }

    private static T Deserialize<T>(EngineResponse response)
        where T : class
    {
        try
        {
            return JsonSerializer.Deserialize<T>(response.Body, Json)
                ?? throw EngineErrorMapper.BadResponse("Engine trả body JSON rỗng.", response.Status);
        }
        catch (JsonException ex)
        {
            throw EngineErrorMapper.BadResponse(
                $"Engine trả JSON không đúng contract ({typeof(T).Name}).", response.Status, inner: ex);
        }
    }

    private static VisionResult ParseResult(EngineResponse response)
    {
        var dto = Deserialize<ProcessResponseDto>(response);
        // RespectNullableAnnotations kiểm cả thuộc tính nhưng không kiểm phần tử null trong danh sách.
        NoNullItems(dto.Steps, "steps", response.Status);
        NoNullItems(dto.Counts, "counts", response.Status);
        NoNullItems(dto.Objects, "objects", response.Status);
        NoNullItems(dto.Images, "images", response.Status);
        foreach (var o in dto.Objects.Where(o => o.Polygon is not null))
        {
            NoNullItems(o.Polygon!, "objects[].polygon", response.Status);
        }

        return new VisionResult(
            dto.RequestId,
            dto.CorrelationId,
            new VisionImageInfo(dto.Image.Width, dto.Image.Height),
            new VisionPipelineRef(dto.Pipeline.Id, dto.Pipeline.Version),
            new VisionTiming(dto.Timing.DecodeMs, dto.Timing.PipelineMs, dto.Timing.TotalMs),
            [.. dto.Counts.Select(c => new VisionCount(c.Slot, c.Label, c.Value, c.Method))],
            [.. dto.Objects.Select(ToObject)],
            [.. dto.Images.Select(i => new VisionImage(i.Slot, i.Width, i.Height, i.MediaType ?? "image/png", i.Data))]);
    }

    private static void NoNullItems<T>(IReadOnlyList<T?> items, string field, int status)
        where T : class
    {
        if (items.Any(item => item is null))
        {
            throw EngineErrorMapper.BadResponse($"Engine returned null inside '{field}'.", status);
        }
    }

    private static VisionObject ToObject(ObjectResultDto o) => new(
        o.Id,
        o.Slot,
        o.Label,
        o.Kind,
        o.Confidence,
        new VisionBox(o.Bbox.X, o.Bbox.Y, o.Bbox.Width, o.Bbox.Height),
        new VisionPoint(o.Centroid.X, o.Centroid.Y),
        o.Area,
        o.Polygon?.Select(p => new VisionPoint(p.X, p.Y)).ToArray(),
        o.Attributes ?? []);

    private void LogSuccess(VisionRequest request, VisionResult result, long imageBytes, int attempt, TimeSpan elapsed) =>
        LogAttemptSucceeded(
            result.EngineRequestId, result.CorrelationId, request.ProfileId, request.PipelineId,
            200, elapsed.TotalMilliseconds, imageBytes, attempt);

    private void LogFailure(VisionRequest request, VisionEngineException ex, long imageBytes, int attempt, TimeSpan elapsed) =>
        LogAttemptFailed(
            ex.EngineRequestId, request.CorrelationId, request.ProfileId, request.PipelineId,
            ex.EngineStatus, ex.EngineCode, ex.Category.ToString(), elapsed.TotalMilliseconds,
            imageBytes, attempt, ex.Message);

    [LoggerMessage(EventId = 1, Level = LogLevel.Information,
        Message = "Engine call succeeded: EngineRequestId={EngineRequestId} CorrelationId={CorrelationId} ProfileId={ProfileId} PipelineId={PipelineId} EngineStatus={EngineStatus} DurationMs={DurationMs} ImageBytes={ImageBytes} Attempt={Attempt}")]
    private partial void LogAttemptSucceeded(
        string? engineRequestId, string? correlationId, string? profileId, string pipelineId,
        int engineStatus, double durationMs, long imageBytes, int attempt);

    [LoggerMessage(EventId = 2, Level = LogLevel.Warning,
        Message = "Engine call failed: EngineRequestId={EngineRequestId} CorrelationId={CorrelationId} ProfileId={ProfileId} PipelineId={PipelineId} EngineStatus={EngineStatus} EngineCode={EngineCode} Category={Category} DurationMs={DurationMs} ImageBytes={ImageBytes} Attempt={Attempt} Reason={Reason}")]
    private partial void LogAttemptFailed(
        string? engineRequestId, string? correlationId, string? profileId, string pipelineId,
        int? engineStatus, string? engineCode, string category, double durationMs, long imageBytes,
        int attempt, string reason);

    private sealed record EngineResponse(int Status, string Body, TimeSpan? RetryAfter);
}
