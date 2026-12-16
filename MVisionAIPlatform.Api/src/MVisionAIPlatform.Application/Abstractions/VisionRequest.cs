using System.Text.Json;

namespace MVisionAIPlatform.Application.Abstractions;

/// <param name="PipelineId">Pipeline trong catalog của engine.</param>
/// <param name="Overrides">Tham số ghi đè theo id bước.</param>
/// <param name="ReturnImageSlots">Tên slot ảnh cần trả về (engine giới hạn 8).</param>
/// <param name="CorrelationId">Truyền từ request của Web; Application không đọc HttpContext.</param>
/// <param name="ProfileId">Chỉ dùng cho log.</param>
public sealed record VisionRequest(
    string PipelineId,
    IReadOnlyDictionary<string, IReadOnlyDictionary<string, JsonElement>>? Overrides = null,
    IReadOnlyList<string>? ReturnImageSlots = null,
    bool IncludePolygons = false,
    string? CorrelationId = null,
    string? ProfileId = null);
