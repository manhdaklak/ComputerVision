using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text.Json;
using MVisionAIPlatform.Infrastructure.VisionEngine.Contracts;

namespace MVisionAIPlatform.UnitTests.VisionEngine;

/// <summary>DTO viết tay phải khớp contracts/openapi.json của engine (plan D1).</summary>
public class EngineContractTests
{
    // Trường của schema mà C# cố ý không phản chiếu vì không đọc/ghi chúng.
    private static readonly Dictionary<string, string[]> NotMirrored = new()
    {
        ["ProcessRequest"] = ["pipeline"],
        ["StepDefinition"] = ["params", "inputs", "outputs"],
    };

    // Schema -> (DTO, true nếu DTO phải đánh dấu `required` đúng các trường bắt buộc của schema).
    private static readonly Dictionary<string, (Type Dto, bool EnforceRequired)> Mirrors = new()
    {
        ["ProcessRequest"] = (typeof(ProcessRequestDto), false),
        ["ProcessOptions"] = (typeof(ProcessOptionsDto), false),
        ["ProcessResponse"] = (typeof(ProcessResponseDto), true),
        ["ImageInfo"] = (typeof(ImageInfoDto), true),
        ["PipelineInfo"] = (typeof(PipelineInfoDto), true),
        ["StepResult"] = (typeof(StepResultDto), true),
        ["Timing"] = (typeof(TimingDto), true),
        ["CountResult"] = (typeof(CountResultDto), true),
        ["ObjectResult"] = (typeof(ObjectResultDto), true),
        ["BoundingBoxResult"] = (typeof(BoundingBoxResultDto), true),
        ["PointResult"] = (typeof(PointResultDto), true),
        ["EncodedImage"] = (typeof(EncodedImageDto), true),
        // C# chỉ đòi `code`: thiếu title/status/detail không đáng làm hỏng việc phân loại lỗi.
        ["ProblemDetails"] = (typeof(ProblemDetailsDto), false),
        ["PipelineDefinition"] = (typeof(PipelineDefinitionDto), false),
        ["StepDefinition"] = (typeof(StepDefinitionDto), true),
        ["HealthResponse"] = (typeof(HealthResponseDto), true),
    };

    public static TheoryData<string> SchemaNames => [.. Mirrors.Keys];

    private static JsonElement LoadSchemas()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null)
        {
            var candidate = Path.Combine(dir.FullName, "MVisionAIPlatform.VisionProcessing", "contracts", "openapi.json");
            if (File.Exists(candidate))
            {
                using var doc = JsonDocument.Parse(File.ReadAllBytes(candidate));
                return doc.RootElement.GetProperty("components").GetProperty("schemas").Clone();
            }

            dir = dir.Parent;
        }

        throw new FileNotFoundException(
            "Không tìm thấy MVisionAIPlatform.VisionProcessing/contracts/openapi.json từ thư mục chạy test.");
    }

    private static string JsonName(PropertyInfo p) => JsonNamingPolicy.SnakeCaseLower.ConvertName(p.Name);

    [Theory]
    [MemberData(nameof(SchemaNames))]
    public void Dto_matches_the_engine_schema(string schemaName)
    {
        var (dto, enforceRequired) = Mirrors[schemaName];
        var schema = LoadSchemas().GetProperty(schemaName);
        var schemaProps = schema.GetProperty("properties").EnumerateObject().Select(p => p.Name).ToHashSet();
        var required = schema.TryGetProperty("required", out var req)
            ? req.EnumerateArray().Select(e => e.GetString()!).ToHashSet()
            : [];
        var dtoProps = dto.GetProperties().ToDictionary(JsonName);
        var skipped = NotMirrored.GetValueOrDefault(schemaName, []);

        // DTO -> schema: DTO không được có trường mà engine không có.
        Assert.Empty(dtoProps.Keys.Except(schemaProps));

        // schema -> DTO: mọi trường phải được phản chiếu, trừ danh sách cố ý bỏ.
        Assert.Empty(schemaProps.Except(dtoProps.Keys).Except(skipped));

        // Trường bắt buộc của engine phải có trong DTO; với DTO nhận response, DTO cũng phải đánh dấu `required`.
        Assert.Empty(required.Except(dtoProps.Keys));
        if (enforceRequired)
        {
            var dtoRequired = dtoProps
                .Where(kv => kv.Value.GetCustomAttribute<RequiredMemberAttribute>() is not null)
                .Select(kv => kv.Key)
                .ToHashSet();
            Assert.Equal(required.Order(), dtoRequired.Order());
        }
    }
}
