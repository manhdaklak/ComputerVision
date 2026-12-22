namespace MVisionAIPlatform.Infrastructure.VisionEngine;

/// <summary>Giới hạn số request đồng thời tới engine, dùng chung cho cả ứng dụng (singleton).</summary>
internal sealed class VisionEngineGate(int maxConcurrentRequests) : IDisposable
{
    private readonly SemaphoreSlim _semaphore = new(maxConcurrentRequests, maxConcurrentRequests);

    public Task WaitAsync(CancellationToken cancellationToken) => _semaphore.WaitAsync(cancellationToken);

    public void Release() => _semaphore.Release();

    public void Dispose() => _semaphore.Dispose();
}
