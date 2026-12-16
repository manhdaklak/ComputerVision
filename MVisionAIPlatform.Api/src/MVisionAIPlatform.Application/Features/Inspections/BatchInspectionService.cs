using Microsoft.Extensions.Logging;
using MVisionAIPlatform.Application.Abstractions;
using MVisionAIPlatform.Application.Exceptions;
using MVisionAIPlatform.Domain.Inspections;
using MVisionAIPlatform.Shared.Enums;

namespace MVisionAIPlatform.Application.Features.Inspections;

/// <summary>Một ảnh trong batch. <paramref name="Rejection"/> khác null khi ảnh đã bị loại trước khi gọi engine (sai định dạng, quá lớn).</summary>
public sealed record BatchImage(string FileName, string ContentType, Stream? Image, BatchItemProblem? Rejection = null);

/// <param name="Title">Thông điệp an toàn cho Web; <c>null</c> thì lớp trình bày tự chọn theo <paramref name="Code"/>.</param>
public sealed record BatchItemProblem(string Code, ErrorCategory Category, bool Retryable, string? Title = null);

public sealed record BatchItem(int Index, string FileName, InspectionResult? Result, BatchItemProblem? Problem);

/// <param name="Total">Số ảnh gửi lên. Ảnh có verdict null (profile không có quy tắc) chỉ được tính vào Total.</param>
public sealed record BatchSummary(int Total, int Ok, int Ng, int Retake, int Failed);

public sealed record BatchInspectionResult(
    string? CorrelationId, string ProfileId, BatchSummary Summary, IReadOnlyList<BatchItem> Items);

/// <summary>
/// Kiểm nhiều ảnh bằng cách chạy <see cref="InspectionService"/> cho từng ảnh. Các ảnh chạy đồng thời; số request tới
/// engine do cổng của client engine giới hạn nên ở đây không có bộ giới hạn thứ hai.
/// </summary>
public sealed partial class BatchInspectionService(
    InspectionService inspections,
    IInspectionProfileProvider profiles,
    ILogger<BatchInspectionService> logger)
{
    public async Task<BatchInspectionResult> InspectAsync(
        string profileId,
        IReadOnlyList<BatchImage> images,
        string? correlationId,
        CancellationToken cancellationToken)
    {
        // Kiểm profile trước để lỗi của cả request không bị lẫn vào từng ảnh.
        _ = profiles.Find(profileId) ?? throw new ProfileNotFoundException(profileId);

        var tasks = new List<Task<BatchItem>>(images.Count);
        for (var index = 0; index < images.Count; index++)
        {
            tasks.Add(InspectOneAsync(profileId, index, images[index], correlationId, cancellationToken));
        }

        var items = await Task.WhenAll(tasks);
        return new BatchInspectionResult(correlationId, profileId, Summarize(items), items);
    }

    private async Task<BatchItem> InspectOneAsync(
        string profileId, int index, BatchImage image, string? correlationId, CancellationToken cancellationToken)
    {
        if (image.Rejection is not null)
        {
            return new BatchItem(index, image.FileName, null, image.Rejection);
        }

        // Huỷ request thì các ảnh chưa gọi engine không được gọi nữa.
        cancellationToken.ThrowIfCancellationRequested();
        try
        {
            var result = await inspections.InspectAsync(
                profileId, image.Image!, image.FileName, image.ContentType, correlationId, cancellationToken,
                returnImages: false);
            return new BatchItem(index, image.FileName, result, null);
        }
        catch (VisionEngineException ex)
        {
            LogItemFailed(index, ex.ApiCode, ex.EngineCode, ex.EngineRequestId);
            return Failed(index, image, new BatchItemProblem(ex.ApiCode, ex.Category, ex.Retryable));
        }
        catch (InspectionException ex)
        {
            LogItemFailed(index, ex.ApiCode, null, null);
            return Failed(index, image, new BatchItemProblem(ex.ApiCode, ex.Category, false));
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            LogItemCrashed(ex, index);
            return Failed(index, image, new BatchItemProblem(ErrorCodes.InternalError, ErrorCategory.Internal, false));
        }
    }

    private static BatchItem Failed(int index, BatchImage image, BatchItemProblem problem) =>
        new(index, image.FileName, null, problem);

    private static BatchSummary Summarize(BatchItem[] items) => new(
        items.Length,
        items.Count(i => i.Result?.Verdict == Verdict.Ok),
        items.Count(i => i.Result?.Verdict == Verdict.Ng),
        items.Count(i => i.Result?.Verdict == Verdict.Retake),
        items.Count(i => i.Problem is not null));

    [LoggerMessage(EventId = 40, Level = LogLevel.Warning,
        Message = "Batch item {Index} failed: {Code} (engine code {EngineCode}, engine request {EngineRequestId}).")]
    private partial void LogItemFailed(int index, string code, string? engineCode, string? engineRequestId);

    [LoggerMessage(EventId = 41, Level = LogLevel.Error, Message = "Batch item {Index} crashed.")]
    private partial void LogItemCrashed(Exception exception, int index);
}
