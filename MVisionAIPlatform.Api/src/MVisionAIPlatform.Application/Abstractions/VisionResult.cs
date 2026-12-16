using System.Text.Json;

namespace MVisionAIPlatform.Application.Abstractions;

public sealed record VisionResult(
    string EngineRequestId,
    string CorrelationId,
    VisionImageInfo Image,
    VisionPipelineRef Pipeline,
    VisionTiming Timing,
    IReadOnlyList<VisionCount> Counts,
    IReadOnlyList<VisionObject> Objects,
    IReadOnlyList<VisionImage> Images);

public sealed record VisionImageInfo(int Width, int Height);

public sealed record VisionPipelineRef(string Id, int Version);

public sealed record VisionTiming(double DecodeMs, double PipelineMs, double TotalMs);

public sealed record VisionCount(string Slot, string Label, int Value, string Method);

public sealed record VisionPoint(double X, double Y);

public sealed record VisionBox(double X, double Y, double Width, double Height);

/// <param name="Confidence"><c>null</c> khi phương pháp không có điểm tin cậy.</param>
/// <param name="Polygon"><c>null</c> khi không yêu cầu polygon.</param>
public sealed record VisionObject(
    int Id,
    string Slot,
    string Label,
    string Kind,
    double? Confidence,
    VisionBox Bbox,
    VisionPoint Centroid,
    double Area,
    IReadOnlyList<VisionPoint>? Polygon,
    IReadOnlyDictionary<string, JsonElement> Attributes);

/// <param name="Data">PNG mã hoá base64.</param>
public sealed record VisionImage(string Slot, int Width, int Height, string MediaType, string Data);

/// <param name="StepIds">Id từng bước; bước không có id dùng chỉ số của bước (đúng quy ước override của engine).</param>
public sealed record VisionPipeline(string Id, IReadOnlyList<string> StepIds);
