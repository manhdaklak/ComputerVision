using System.Text.Json;

namespace MVisionAIPlatform.Infrastructure.VisionEngine.Contracts;

internal sealed record ProblemDetailsDto
{
    public string? Type { get; init; }

    public string? Title { get; init; }

    public int? Status { get; init; }

    public string? Detail { get; init; }

    public required string Code { get; init; }

    public string? RequestId { get; init; }

    public Dictionary<string, JsonElement>? Details { get; init; }

    public IReadOnlyList<JsonElement>? Errors { get; init; }
}

/// <summary>Chỉ phần C# đọc: id bước. Params, inputs, outputs không dùng nên không phản chiếu.</summary>
internal sealed record PipelineDefinitionDto
{
    public required string Id { get; init; }

    public int? Version { get; init; }

    public string? Description { get; init; }

    public required IReadOnlyList<StepDefinitionDto> Steps { get; init; }
}

internal sealed record StepDefinitionDto
{
    public required string Op { get; init; }

    public string? Id { get; init; }
}

internal sealed record HealthResponseDto
{
    public required string Status { get; init; }

    public required string Version { get; init; }
}
