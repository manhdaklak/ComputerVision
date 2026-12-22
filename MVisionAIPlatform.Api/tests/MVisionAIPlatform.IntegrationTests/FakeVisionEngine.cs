using System.Text.Json;
using MVisionAIPlatform.Application.Abstractions;
using MVisionAIPlatform.Application.Exceptions;
using MVisionAIPlatform.Shared.Enums;

namespace MVisionAIPlatform.IntegrationTests;

public sealed record SentImage(VisionRequest Request, byte[] Bytes, string FileName, string ContentType);

/// <summary>IVisionEngine giả cho integration test: trả kết quả hoặc ném lỗi tuỳ test đặt.</summary>
public sealed class FakeVisionEngine : IVisionEngine
{
    private readonly object _lock = new();

    public List<SentImage> Sent { get; } = [];

    public Func<VisionRequest, VisionResult> Handler { get; set; } = _ => Result(30);

    public Exception? ReadyFailure { get; set; }

    /// <summary>Khi đặt, ProcessAsync chờ nó (kèm token của request) thay vì dùng <see cref="Handler"/>.</summary>
    public Func<CancellationToken, Task<VisionResult>>? AsyncHandler { get; set; }

    public Dictionary<string, VisionPipeline> Pipelines { get; } = new()
    {
        ["count-tray"] = new("count-tray", ["tray", "count"]),
        ["count-parts"] = new("count-parts", ["gray", "count"]),
    };

    public static VisionResult Result(int count) => new(
        "engine-req-1", "echo", new VisionImageInfo(1920, 1080), new VisionPipelineRef("count-tray", 1),
        new VisionTiming(12.0, 120.1, 135.2),
        [new VisionCount("objects", "part", count, "count.distance_peaks@1")],
        [new VisionObject(
            1, "objects", "part", "object", null, new VisionBox(10, 20, 30, 30), new VisionPoint(24.5, 34.5), 640.0,
            null, new Dictionary<string, JsonElement> { ["circularity"] = JsonSerializer.SerializeToElement(0.9) })],
        []);

    public static VisionEngineException Failure(
        string apiCode, ErrorCategory category, bool retryable = false, string? engineCode = null, int? status = null,
        string? engineRequestId = null, IReadOnlyDictionary<string, JsonElement>? details = null) =>
        new(apiCode, category, retryable, "SECRET engine detail: C:\\engine\\path", engineCode, status, engineRequestId, details);

    public Task<VisionResult> ProcessAsync(
        VisionRequest request, Stream image, string fileName, string contentType, CancellationToken cancellationToken)
    {
        using var copy = new MemoryStream();
        image.CopyTo(copy);
        lock (_lock)
        {
            Sent.Add(new SentImage(request, copy.ToArray(), fileName, contentType));
        }

        if (AsyncHandler is not null)
        {
            return AsyncHandler(cancellationToken);
        }

        try
        {
            return Task.FromResult(Handler(request));
        }
        catch (Exception ex)
        {
            return Task.FromException<VisionResult>(ex);
        }
    }

    public Task<VisionPipeline?> GetPipelineAsync(string pipelineId, CancellationToken cancellationToken) =>
        ReadyFailure is not null
            ? Task.FromException<VisionPipeline?>(ReadyFailure)
            : Task.FromResult(Pipelines.GetValueOrDefault(pipelineId));

    public Task CheckReadyAsync(CancellationToken cancellationToken) =>
        ReadyFailure is null ? Task.CompletedTask : Task.FromException(ReadyFailure);
}
