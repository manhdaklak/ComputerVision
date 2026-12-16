using System.Text.Json;

namespace MVisionAIPlatform.ApiModels.Inspections;

/// <summary>Kết quả kiểm tra một ảnh (plan mục 5). Toạ độ là pixel của ảnh gốc sau khi xoay theo EXIF.</summary>
public sealed record InspectionResponse(
    string RequestId,
    string? EngineRequestId,
    string? CorrelationId,
    string ProfileId,
    PipelineRefResponse? Pipeline,
    VerdictValue? Verdict,
    VerdictReasonValue? VerdictReason,
    int? ExpectedCount,
    int? ActualCount,
    QualityResponse? Quality,
    ImageSizeResponse? Image,
    IReadOnlyList<CountResponse> Counts,
    IReadOnlyList<DetectedObjectResponse> Objects,
    IReadOnlyList<ResultImageResponse> Images,
    TimingResponse? Timing);

public sealed record PipelineRefResponse(string Id, int Version);

public sealed record QualityResponse(IReadOnlyList<string> Failed, IReadOnlyDictionary<string, double> Metrics);

public sealed record ImageSizeResponse(int Width, int Height);

public sealed record CountResponse(string Slot, string Label, int Value, string Method);

public sealed record BoxResponse(double X, double Y, double Width, double Height);

public sealed record PointResponse(double X, double Y);

public sealed record DetectedObjectResponse(
    int Id,
    string Slot,
    string Label,
    string Kind,
    double? Confidence,
    BoxResponse Bbox,
    PointResponse Centroid,
    double Area,
    IReadOnlyList<PointResponse>? Polygon,
    IReadOnlyDictionary<string, JsonElement> Attributes);

/// <param name="Data">PNG mã hoá base64.</param>
public sealed record ResultImageResponse(string Slot, int Width, int Height, string MediaType, string Data);

public sealed record TimingResponse(double? EngineTotalMs, double? EngineDecodeMs, double? EnginePipelineMs, double TotalMs);
