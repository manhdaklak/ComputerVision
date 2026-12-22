using System.Text.Json;

namespace MVisionAIPlatform.Infrastructure.VisionEngine.Contracts;

internal sealed record ProcessResponseDto
{
    public required string RequestId { get; init; }

    public required string CorrelationId { get; init; }

    public string? Status { get; init; }

    public required ImageInfoDto Image { get; init; }

    public required PipelineInfoDto Pipeline { get; init; }

    public required IReadOnlyList<StepResultDto> Steps { get; init; }

    public required TimingDto Timing { get; init; }

    public required IReadOnlyList<CountResultDto> Counts { get; init; }

    public required IReadOnlyList<ObjectResultDto> Objects { get; init; }

    public required IReadOnlyList<EncodedImageDto> Images { get; init; }
}

internal sealed record ImageInfoDto
{
    public required string Format { get; init; }

    public required int Width { get; init; }

    public required int Height { get; init; }

    public required int Channels { get; init; }

    public required long SizeBytes { get; init; }
}

internal sealed record PipelineInfoDto
{
    public required string Id { get; init; }

    public required int Version { get; init; }

    public required string Source { get; init; }

    public required bool Overridden { get; init; }
}

internal sealed record StepResultDto
{
    public required string Id { get; init; }

    public required int Index { get; init; }

    public required string Operation { get; init; }

    public required double DurationMs { get; init; }
}

internal sealed record TimingDto
{
    public required double DecodeMs { get; init; }

    public required double PipelineMs { get; init; }

    public required double TotalMs { get; init; }
}

internal sealed record CountResultDto
{
    public required string Slot { get; init; }

    public required string Label { get; init; }

    public required int Value { get; init; }

    public required string Method { get; init; }
}

internal sealed record ObjectResultDto
{
    public required int Id { get; init; }

    public required string Slot { get; init; }

    public required string Label { get; init; }

    public required string Kind { get; init; }

    public double? Confidence { get; init; }

    public required BoundingBoxResultDto Bbox { get; init; }

    public required PointResultDto Centroid { get; init; }

    public required double Area { get; init; }

    public IReadOnlyList<PointResultDto>? Polygon { get; init; }

    public Dictionary<string, JsonElement>? Attributes { get; init; }
}

internal sealed record BoundingBoxResultDto
{
    public required double X { get; init; }

    public required double Y { get; init; }

    public required double Width { get; init; }

    public required double Height { get; init; }
}

internal sealed record PointResultDto
{
    public required double X { get; init; }

    public required double Y { get; init; }
}

internal sealed record EncodedImageDto
{
    public required string Slot { get; init; }

    public required int Width { get; init; }

    public required int Height { get; init; }

    public string? MediaType { get; init; }

    public required string Data { get; init; }
}
