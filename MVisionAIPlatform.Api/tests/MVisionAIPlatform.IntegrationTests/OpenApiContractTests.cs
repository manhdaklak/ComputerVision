using System.Text.Json;
using System.Text.Json.Nodes;

namespace MVisionAIPlatform.IntegrationTests;

/// <summary>
/// Contract OpenAPI của C# (<c>contracts/openapi.json</c>) phải bằng tài liệu mà app sinh ra. Cập nhật contract:
/// <c>UPDATE_OPENAPI_CONTRACT=1 dotnet test --filter OpenApiContractTests</c> (PowerShell: đặt <c>$env:UPDATE_OPENAPI_CONTRACT = "1"</c> trước),
/// rồi commit file đã đổi. Sửa contract chỉ được thêm, không đổi hay bỏ (Web đã sinh type từ file này).
/// </summary>
public class OpenApiContractTests
{
    private static readonly JsonSerializerOptions Indented = new() { WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    private static async Task<string> GenerateAsync()
    {
        using var host = new ApiTestHost();
        using var client = host.CreateClient();
        var json = await client.GetStringAsync("/openapi/v1.json");
        var document = JsonNode.Parse(json)!.AsObject();
        // `servers` là địa chỉ của máy chủ test, không thuộc contract.
        document.Remove("servers");
        return Normalize(document.ToJsonString(Indented));
    }

    private static string Normalize(string text) => text.Replace("\r\n", "\n", StringComparison.Ordinal).TrimEnd() + "\n";

    private static string ContractPath()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "MVisionAIPlatform.sln")))
        {
            dir = dir.Parent;
        }

        return Path.Combine(
            dir?.FullName ?? throw new InvalidOperationException("MVisionAIPlatform.sln not found."), "contracts", "openapi.json");
    }

    [Fact]
    public async Task Generated_document_matches_the_committed_contract()
    {
        var generated = await GenerateAsync();
        var path = ContractPath();

        if (Environment.GetEnvironmentVariable("UPDATE_OPENAPI_CONTRACT") == "1")
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            await File.WriteAllTextAsync(path, generated, new System.Text.UTF8Encoding(false));
            return;
        }

        Assert.True(File.Exists(path), "contracts/openapi.json is missing. Run: UPDATE_OPENAPI_CONTRACT=1 dotnet test --filter OpenApiContractTests");
        var committed = Normalize(await File.ReadAllTextAsync(path));
        Assert.True(
            committed == generated,
            "The API changed but contracts/openapi.json was not updated. Run: UPDATE_OPENAPI_CONTRACT=1 dotnet test --filter OpenApiContractTests, then commit the file.");
    }

    [Fact]
    public async Task Generation_is_deterministic()
    {
        Assert.Equal(await GenerateAsync(), await GenerateAsync());
    }

    [Fact]
    public async Task Contract_documents_operations_forms_problem_responses_and_enum_values()
    {
        var document = JsonNode.Parse(await GenerateAsync())!;
        var paths = document["paths"]!.AsObject();

        var operationIds = paths.SelectMany(p => p.Value!.AsObject().Select(m => (string)m.Value!["operationId"]!)).Order().ToArray();
        Assert.Equal(
            ["createBatchInspection", "createInspection", "getHealthLive", "getHealthReady", "getInspectionLimits", "getInspectionProfiles"],
            operationIds);

        foreach (var path in new[] { "/api/v1/inspections", "/api/v1/inspections/batch" })
        {
            Assert.NotNull(paths[path]!["post"]!["requestBody"]!["content"]!["multipart/form-data"]);
        }

        foreach (var operation in paths.SelectMany(p => p.Value!.AsObject().Select(m => m.Value!.AsObject())))
        {
            foreach (var (status, response) in operation["responses"]!.AsObject())
            {
                if (int.Parse(status, System.Globalization.CultureInfo.InvariantCulture) >= 400)
                {
                    Assert.NotNull(response!["content"]!["application/problem+json"]);
                }
            }
        }

        var schemas = document["components"]!["schemas"]!;
        Assert.Equal(["OK", "NG", "Retake"], schemas["VerdictValue"]!["enum"]!.AsArray().Select(v => (string)v!));
        Assert.Equal(
            ["COUNT_MATCH", "COUNT_MISMATCH", "IMAGE_QUALITY", "TRAY_NOT_FOUND"],
            schemas["VerdictReasonValue"]!["enum"]!.AsArray().Select(v => (string)v!));
        Assert.Contains(
            schemas["ProblemResponse"]!["required"]!.AsArray().Select(v => (string)v!), p => p == "code");
    }
}
