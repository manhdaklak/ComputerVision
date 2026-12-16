namespace MVisionAIPlatform.ApiModels.Inspections;

public sealed record InspectionProfileResponse(string Id, string DisplayName, int? ExpectedCount);

public sealed record InspectionLimitsResponse(
    long MaxImageBytes,
    int MaxBatchImages,
    long MaxBatchBytes,
    IReadOnlyList<string> AcceptedFormats);
