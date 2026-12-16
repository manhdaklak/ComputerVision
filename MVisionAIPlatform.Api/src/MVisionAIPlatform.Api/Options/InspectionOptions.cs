using System.ComponentModel.DataAnnotations;

namespace MVisionAIPlatform.Api.Options;

public sealed class InspectionOptions
{
    public const string SectionName = "Inspection";

    [Range(1, 1000)]
    public int MaxBatchImages { get; set; } = 20;

    [Range(1, long.MaxValue)]
    public long MaxBatchBytes { get; set; } = 209_715_200;
}
