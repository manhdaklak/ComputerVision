using System.Text.Json;
using MVisionAIPlatform.Application.Abstractions;
using MVisionAIPlatform.Application.Exceptions;
using MVisionAIPlatform.Domain.Inspections;

namespace MVisionAIPlatform.Application.Features.Inspections;

public sealed class InspectionService(IVisionEngine engine, IInspectionProfileProvider profiles, TimeProvider time)
{
    public async Task<InspectionResult> InspectAsync(
        string profileId,
        Stream image,
        string fileName,
        string contentType,
        string? correlationId,
        CancellationToken cancellationToken,
        bool returnImages = true)
    {
        var profile = profiles.Find(profileId) ?? throw new ProfileNotFoundException(profileId);
        var started = time.GetTimestamp();
        var request = new VisionRequest(
            profile.PipelineId,
            profile.Overrides,
            returnImages ? profile.ReturnImageSlots : [],
            profile.IncludePolygons,
            correlationId,
            profile.Id);

        VisionResult result;
        try
        {
            result = await engine.ProcessAsync(request, image, fileName, contentType, cancellationToken);
        }
        catch (VisionEngineException ex) when (ex.IsRetake)
        {
            return Retake(profile, ex, correlationId, time.GetElapsedTime(started));
        }

        var count = result.Counts.FirstOrDefault(c => c.Slot == profile.CountSlot)
            ?? throw InspectionException.ProfileMisconfigured(
                $"Profile '{profile.Id}': engine returned no count for slot '{profile.CountSlot}' "
                + $"(slots: {string.Join(", ", result.Counts.Select(c => c.Slot))}).");

        var outcome = VerdictRule.Evaluate(profile.ExpectedCount, count.Value);
        return new InspectionResult(
            result.EngineRequestId,
            // Id của C# mới là id Web đã thấy; engine chỉ echo lại nên dùng làm dự phòng.
            correlationId ?? result.CorrelationId,
            profile.Id,
            result.Pipeline,
            outcome.Verdict,
            outcome.Reason,
            profile.ExpectedCount,
            count.Value,
            Quality: null,
            result.Image,
            result.Counts,
            result.Objects,
            returnImages ? result.Images : [],
            new InspectionTiming(
                result.Timing.TotalMs, result.Timing.DecodeMs, result.Timing.PipelineMs,
                time.GetElapsedTime(started).TotalMilliseconds));
    }

    private static InspectionResult Retake(
        InspectionProfile profile, VisionEngineException ex, string? correlationId, TimeSpan elapsed)
    {
        var reason = ex.EngineCode == VisionEngineException.ImageQualityCode
            ? VerdictReason.ImageQuality
            : VerdictReason.TrayNotFound;
        var outcome = VerdictRule.Retake(reason);
        return new InspectionResult(
            ex.EngineRequestId,
            correlationId,
            profile.Id,
            Pipeline: null,
            outcome.Verdict,
            outcome.Reason,
            profile.ExpectedCount,
            ActualCount: null,
            reason == VerdictReason.ImageQuality ? ReadQuality(ex.Details) : null,
            Image: null,
            Counts: [],
            Objects: [],
            Images: [],
            new InspectionTiming(null, null, null, elapsed.TotalMilliseconds));
    }

    // Engine ghi `failed` (mảng tên) và `metrics` (tên -> số). Sai dạng thì bỏ qua phần đó thay vì làm hỏng kết quả Retake.
    private static InspectionQuality ReadQuality(IReadOnlyDictionary<string, JsonElement>? details)
    {
        var failed = new List<string>();
        var metrics = new Dictionary<string, double>();
        if (details is not null)
        {
            if (details.TryGetValue("failed", out var failedElement) && failedElement.ValueKind == JsonValueKind.Array)
            {
                failed.AddRange(failedElement.EnumerateArray()
                    .Where(e => e.ValueKind == JsonValueKind.String)
                    .Select(e => e.GetString()!));
            }

            if (details.TryGetValue("metrics", out var metricsElement) && metricsElement.ValueKind == JsonValueKind.Object)
            {
                foreach (var metric in metricsElement.EnumerateObject().Where(p => p.Value.ValueKind == JsonValueKind.Number))
                {
                    metrics[metric.Name] = metric.Value.GetDouble();
                }
            }
        }

        return new InspectionQuality(failed, metrics);
    }
}
