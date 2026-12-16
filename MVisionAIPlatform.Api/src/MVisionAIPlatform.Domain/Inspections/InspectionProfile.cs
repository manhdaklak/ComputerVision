using System.Text.Json;

namespace MVisionAIPlatform.Domain.Inspections;

/// <summary>Cách kiểm tra một mã hàng: pipeline của engine, tham số ghi đè và quy tắc kết luận.</summary>
/// <param name="Overrides">
/// Tham số ghi đè theo id bước. Dùng <see cref="JsonElement"/> vì giá trị là JSON tuỳ ý theo từng bước của engine;
/// kiểu này bất biến và không kéo theo phụ thuộc HTTP.
/// </param>
/// <param name="CountSlot">Slot đếm dùng để so với <paramref name="ExpectedCount"/>.</param>
/// <param name="ExpectedCount"><c>null</c> khi profile không có quy tắc OK/NG.</param>
public sealed record InspectionProfile(
    string Id,
    string DisplayName,
    string PipelineId,
    IReadOnlyDictionary<string, IReadOnlyDictionary<string, JsonElement>> Overrides,
    string CountSlot = InspectionProfile.DefaultCountSlot,
    int? ExpectedCount = null,
    IReadOnlyList<string>? ReturnImageSlots = null,
    bool IncludePolygons = false)
{
    public const string DefaultCountSlot = "objects";

    public const int MaxReturnImageSlots = 8;

    public IReadOnlyList<string> ReturnImageSlots { get; init; } = ReturnImageSlots ?? [];
}
