using System.Text.Json.Serialization;

namespace MVisionAIPlatform.Api.Endpoints;

// Chỉ để mô tả body multipart trong OpenAPI: endpoint tự đọc form nên không bind vào các kiểu này.

/// <param name="ProfileId">Id của một profile trong <c>GET /api/v1/inspection-profiles</c>.</param>
/// <param name="Image">Một file JPEG, PNG, BMP hoặc TIFF, tối đa <c>maxImageBytes</c>.</param>
public sealed record InspectionUploadForm(
    [property: JsonPropertyName("profileId")] string ProfileId,
    [property: JsonPropertyName("image")] IFormFile Image);

/// <param name="ProfileId">Id của một profile trong <c>GET /api/v1/inspection-profiles</c>.</param>
/// <param name="Images">Lặp lại field <c>images</c> cho từng file; tối đa <c>maxBatchImages</c> file, tổng tối đa <c>maxBatchBytes</c>.</param>
public sealed record BatchUploadForm(
    [property: JsonPropertyName("profileId")] string ProfileId,
    [property: JsonPropertyName("images")] IReadOnlyList<IFormFile> Images);
