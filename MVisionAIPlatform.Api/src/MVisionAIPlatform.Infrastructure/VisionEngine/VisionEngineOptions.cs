using System.ComponentModel.DataAnnotations;

namespace MVisionAIPlatform.Infrastructure.VisionEngine;

public sealed class VisionEngineOptions : IValidatableObject
{
    public const string SectionName = "VisionEngine";

    [Required]
    public string BaseUrl { get; set; } = "";

    /// <summary>Timeout của từng lần thử; phải lớn hơn <c>processing_timeout_seconds</c> của engine.</summary>
    [Range(1, 600)]
    public int TimeoutSeconds { get; set; } = 40;

    /// <summary>Không lớn hơn <c>max_image_bytes</c> của engine.</summary>
    // Tối đa 2 GiB để giới hạn body (MaxImageBytes cộng phần dư multipart) không tràn số.
    [Range(1d, 2_147_483_648d)]
    public long MaxImageBytes { get; set; } = 52_428_800;

    /// <summary>Bằng <c>max_concurrent_jobs</c> của engine.</summary>
    [Range(1, 64)]
    public int MaxConcurrentRequests { get; set; } = 2;

    [Range(0, 10)]
    public int BusyRetryCount { get; set; } = 2;

    public IEnumerable<ValidationResult> Validate(ValidationContext validationContext)
    {
        if (!string.IsNullOrWhiteSpace(BaseUrl)
            && !(Uri.TryCreate(BaseUrl, UriKind.Absolute, out var uri)
                && (uri.Scheme == Uri.UriSchemeHttp || uri.Scheme == Uri.UriSchemeHttps)))
        {
            yield return new ValidationResult(
                "BaseUrl phải là URL tuyệt đối http hoặc https.",
                [nameof(BaseUrl)]);
        }
    }
}
