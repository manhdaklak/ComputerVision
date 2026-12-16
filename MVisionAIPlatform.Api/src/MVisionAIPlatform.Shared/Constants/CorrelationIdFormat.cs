using System.Text.RegularExpressions;

namespace MVisionAIPlatform.Shared.Constants;

/// <summary>
/// Quy tắc id tương quan, giống engine (middleware.py): chỉ nhận ký tự an toàn vì id đi vào log và header.
/// </summary>
public static partial class CorrelationIdFormat
{
    public const string Pattern = @"^[A-Za-z0-9._:-]{1,128}\z";

    // \z thay cho $ để chuỗi kết thúc bằng '\n' không lọt qua (khớp fullmatch của Python).
    [GeneratedRegex(Pattern, RegexOptions.CultureInvariant)]
    private static partial Regex SafeId();

    public static bool IsValid(string? value) => value is not null && SafeId().IsMatch(value);
}
