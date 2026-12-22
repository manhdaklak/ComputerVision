using System.ComponentModel.DataAnnotations;

namespace MVisionAIPlatform.Api.Options;

public sealed class InspectionOptions
{
    public const string SectionName = "Inspection";

    [Range(1, 1000)]
    public int MaxBatchImages { get; set; } = 20;

    /// <summary>Tối đa 2 GiB để <c>MaxBatchBytes</c> cộng phần dư multipart không tràn số.</summary>
    [Range(1d, 2_147_483_648d)]
    public long MaxBatchBytes { get; set; } = 209_715_200;
}
