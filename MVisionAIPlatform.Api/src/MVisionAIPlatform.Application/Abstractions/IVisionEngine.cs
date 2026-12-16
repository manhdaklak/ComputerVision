namespace MVisionAIPlatform.Application.Abstractions;

/// <summary>Cổng gọi engine xử lý ảnh. Mọi lỗi từ engine được báo bằng <see cref="Exceptions.VisionEngineException"/>.</summary>
public interface IVisionEngine
{
    /// <param name="image">Stream phải seekable (client tua về đầu mỗi lần thử) và không bị client đóng.</param>
    Task<VisionResult> ProcessAsync(
        VisionRequest request,
        Stream image,
        string fileName,
        string contentType,
        CancellationToken cancellationToken);

    /// <returns><c>null</c> khi engine không có pipeline này.</returns>
    Task<VisionPipeline?> GetPipelineAsync(string pipelineId, CancellationToken cancellationToken);

    /// <summary>Không ném gì khi engine sẵn sàng; ném <see cref="Exceptions.VisionEngineException"/> nếu không.</summary>
    Task CheckReadyAsync(CancellationToken cancellationToken);
}
