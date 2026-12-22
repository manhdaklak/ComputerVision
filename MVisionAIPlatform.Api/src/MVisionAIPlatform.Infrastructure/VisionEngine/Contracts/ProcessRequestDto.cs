using System.Text.Json;

namespace MVisionAIPlatform.Infrastructure.VisionEngine.Contracts;

// DTO viết tay theo contracts/openapi.json của engine; contract test so tên trường và trường bắt buộc.

internal sealed record ProcessRequestDto
{
    public string? PipelineId { get; init; }

    public Dictionary<string, Dictionary<string, JsonElement>>? Overrides { get; init; }

    public ProcessOptionsDto? Options { get; init; }
}

internal sealed record ProcessOptionsDto
{
    public IReadOnlyList<string>? ReturnImages { get; init; }

    public bool IncludePolygons { get; init; }
}
