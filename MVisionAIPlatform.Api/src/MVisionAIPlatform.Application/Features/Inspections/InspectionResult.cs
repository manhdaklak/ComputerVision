using MVisionAIPlatform.Application.Abstractions;
using MVisionAIPlatform.Domain.Inspections;

namespace MVisionAIPlatform.Application.Features.Inspections;

/// <param name="Quality">Chỉ có khi lý do là ImageQuality.</param>
/// <param name="Image">Các trường engine (Image, Pipeline, Timing) là <c>null</c> khi Retake vì engine không trả.</param>
public sealed record InspectionResult(
    string? EngineRequestId,
    string? CorrelationId,
    string ProfileId,
    VisionPipelineRef? Pipeline,
    Verdict? Verdict,
    VerdictReason? VerdictReason,
    int? ExpectedCount,
    int? ActualCount,
    InspectionQuality? Quality,
    VisionImageInfo? Image,
    IReadOnlyList<VisionCount> Counts,
    IReadOnlyList<VisionObject> Objects,
    IReadOnlyList<VisionImage> Images,
    InspectionTiming? Timing);

public sealed record InspectionQuality(IReadOnlyList<string> Failed, IReadOnlyDictionary<string, double> Metrics);

public sealed record InspectionTiming(double? EngineTotalMs, double? EngineDecodeMs, double? EnginePipelineMs, double TotalMs);
