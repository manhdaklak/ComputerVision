using System.Reflection;
using System.Xml.Linq;
using MVisionAIPlatform.Api.Middleware;
using MVisionAIPlatform.ApiModels.Common;
using MVisionAIPlatform.Domain.Inspections;
using MVisionAIPlatform.Shared.Constants;

namespace MVisionAIPlatform.ArchitectureTests;

/// <summary>Kiểm bảng phụ thuộc mục 4.2 của docs/backend-plan.md.</summary>
public class DependencyRulesTests
{
    private const string Prefix = "MVisionAIPlatform.";

    private static readonly Dictionary<string, Assembly> Projects = new()
    {
        ["Domain"] = typeof(Verdict).Assembly,
        ["Shared"] = typeof(HeaderNames).Assembly,
        ["Application"] = typeof(MVisionAIPlatform.Application.DependencyInjection).Assembly,
        ["Infrastructure"] = typeof(MVisionAIPlatform.Infrastructure.DependencyInjection).Assembly,
        ["ApiModels"] = typeof(ApiProblem).Assembly,
        ["Api"] = typeof(CorrelationIdMiddleware).Assembly,
    };

    public static TheoryData<string, string[]> AllowedReferences => new()
    {
        { "Domain", [] },
        { "Shared", [] },
        { "Application", ["Domain", "Shared"] },
        { "Infrastructure", ["Application", "Domain", "Shared"] },
        { "ApiModels", ["Shared"] },
        { "Api", ["Application", "ApiModels", "Domain", "Infrastructure", "Shared"] },
    };

    private static string[] ReferencedProjects(Assembly assembly) =>
        [.. assembly.GetReferencedAssemblies()
            .Select(a => a.Name!)
            .Where(n => n.StartsWith(Prefix, StringComparison.Ordinal))
            .Select(n => n[Prefix.Length..])
            .Order(StringComparer.Ordinal)];

    // Trình biên dịch bỏ reference không dùng tới, nên reflection chỉ bắt được phụ thuộc đang có thật trong code.
    [Theory]
    [MemberData(nameof(AllowedReferences))]
    public void Compiled_assembly_only_references_allowed_projects(string project, string[] allowed)
    {
        var unexpected = ReferencedProjects(Projects[project]).Except(allowed).ToArray();

        Assert.Empty(unexpected);
    }

    // Phụ thuộc khai báo trong csproj phải đúng bảng, kể cả khi code chưa dùng tới.
    [Theory]
    [MemberData(nameof(AllowedReferences))]
    public void Csproj_declares_exactly_the_allowed_project_references(string project, string[] allowed)
    {
        var csproj = Path.Combine(
            FindApiRoot(), "src", Prefix + project, Prefix + project + ".csproj");
        var declared = XDocument.Load(csproj)
            .Descendants("ProjectReference")
            .Select(e => Path.GetFileNameWithoutExtension(((string)e.Attribute("Include")!).Replace('\\', '/')))
            .Select(n => n[Prefix.Length..])
            .Order(StringComparer.Ordinal)
            .ToArray();

        Assert.Equal(allowed.Order(StringComparer.Ordinal), declared);
    }

    private static string FindApiRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "MVisionAIPlatform.sln")))
        {
            dir = dir.Parent;
        }

        return dir?.FullName
            ?? throw new InvalidOperationException("Không tìm thấy MVisionAIPlatform.sln từ thư mục chạy test.");
    }

    [Theory]
    [InlineData("Domain")]
    [InlineData("Application")]
    public void Domain_and_Application_do_not_use_http_or_aspnetcore(string project)
    {
        var forbidden = Projects[project].GetReferencedAssemblies()
            .Select(a => a.Name!)
            .Where(n => n == "System.Net.Http"
                || n.StartsWith("Microsoft.AspNetCore", StringComparison.Ordinal))
            .ToArray();

        Assert.Empty(forbidden);
    }
}
