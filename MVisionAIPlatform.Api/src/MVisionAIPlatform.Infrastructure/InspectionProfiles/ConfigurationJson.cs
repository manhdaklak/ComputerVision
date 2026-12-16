using System.Globalization;
using System.Text.Json;
using Microsoft.Extensions.Configuration;

namespace MVisionAIPlatform.Infrastructure.InspectionProfiles;

/// <summary>
/// Đổi một nhánh cấu hình thành JSON để làm tham số ghi đè của engine. Cấu hình chỉ có chuỗi nên giá trị
/// "true"/"false"/"null" và số được đổi về đúng kiểu; mảng là các key liên tiếp 0, 1, 2...
/// </summary>
internal static class ConfigurationJson
{
    public static JsonElement ToJsonElement(IConfigurationSection section)
    {
        using var stream = new MemoryStream();
        using (var writer = new Utf8JsonWriter(stream))
        {
            Write(writer, section);
        }

        using var document = JsonDocument.Parse(stream.ToArray());
        return document.RootElement.Clone();
    }

    private static void Write(Utf8JsonWriter writer, IConfigurationSection section)
    {
        var children = section.GetChildren().ToList();
        if (children.Count == 0)
        {
            WriteScalar(writer, section.Value);
        }
        else if (IsArray(children))
        {
            writer.WriteStartArray();
            foreach (var child in children.OrderBy(c => int.Parse(c.Key, CultureInfo.InvariantCulture)))
            {
                Write(writer, child);
            }

            writer.WriteEndArray();
        }
        else
        {
            writer.WriteStartObject();
            foreach (var child in children)
            {
                writer.WritePropertyName(child.Key);
                Write(writer, child);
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
        if (value is null || value == "null")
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
