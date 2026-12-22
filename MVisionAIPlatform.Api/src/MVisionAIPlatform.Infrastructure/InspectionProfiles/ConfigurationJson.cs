using System.Globalization;
using System.Text.Json;
using Microsoft.Extensions.Configuration;

namespace MVisionAIPlatform.Infrastructure.InspectionProfiles;

/// <summary>
/// Đổi một nhánh cấu hình thành JSON để làm tham số ghi đè của engine. Cấu hình chỉ có chuỗi nên có các giới hạn:
/// <list type="bullet">
/// <item>Chuỗi "true"/"false" và chuỗi số bị đổi thành boolean và số (không phân biệt được với giá trị JSON gốc).</item>
/// <item>Object có các key liên tiếp 0, 1, 2... bị coi là mảng.</item>
/// <item>Provider JSON biến <c>[]</c> thành chuỗi rỗng và <c>{}</c> thành null, nên chuỗi rỗng, null, <c>[]</c> và
/// <c>{}</c> không phân biệt được. Các giá trị này bị từ chối (báo lỗi khởi động) thay vì đoán.</item>
/// </list>
/// </summary>
internal static class ConfigurationJson
{
    /// <param name="path">Đường dẫn hiển thị trong thông báo lỗi, ví dụ <c>Overrides.tray.points</c>.</param>
    /// <param name="errors">Nhận lỗi cho giá trị mơ hồ; phần tử đó được ghi là null trong kết quả (kết quả không được dùng khi có lỗi).</param>
    public static JsonElement ToJsonElement(IConfigurationSection section, string path, ICollection<string> errors)
    {
        using var stream = new MemoryStream();
        using (var writer = new Utf8JsonWriter(stream))
        {
            Write(writer, section, path, errors);
        }

        using var document = JsonDocument.Parse(stream.ToArray());
        return document.RootElement.Clone();
    }

    private static void Write(Utf8JsonWriter writer, IConfigurationSection section, string path, ICollection<string> errors)
    {
        var children = section.GetChildren().ToList();
        if (children.Count == 0)
        {
            if (string.IsNullOrEmpty(section.Value))
            {
                errors.Add(
                    $"{path} is empty or null. Empty strings, empty arrays, empty objects and null cannot be told apart in "
                    + "configuration; remove the key to use the engine default.");
            }

            WriteScalar(writer, section.Value);
        }
        else if (IsArray(children))
        {
            writer.WriteStartArray();
            foreach (var child in children.OrderBy(c => int.Parse(c.Key, CultureInfo.InvariantCulture)))
            {
                Write(writer, child, $"{path}[{child.Key}]", errors);
            }

            writer.WriteEndArray();
        }
        else
        {
            writer.WriteStartObject();
            foreach (var child in children)
            {
                writer.WritePropertyName(child.Key);
                Write(writer, child, $"{path}.{child.Key}", errors);
            }

            writer.WriteEndObject();
        }
    }

    private static bool IsArray(List<IConfigurationSection> children) =>
        children.Select(c => c.Key)
            .Order(StringComparer.Ordinal)
            .SequenceEqual(Enumerable.Range(0, children.Count).Select(i => i.ToString(CultureInfo.InvariantCulture)).Order(StringComparer.Ordinal));

    private static void WriteScalar(Utf8JsonWriter writer, string? value)
    {
        if (value is null)
        {
            writer.WriteNullValue();
        }
        else if (bool.TryParse(value, out var boolean))
        {
            writer.WriteBooleanValue(boolean);
        }
        else if (long.TryParse(value, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out var integer))
        {
            writer.WriteNumberValue(integer);
        }
        else if (double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out var number)
            && double.IsFinite(number))
        {
            writer.WriteNumberValue(number);
        }
        else
        {
            writer.WriteStringValue(value);
        }
    }
}
