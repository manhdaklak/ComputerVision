using System.Text.Json;
using Microsoft.Extensions.Configuration;
using MVisionAIPlatform.Application.Abstractions;
using MVisionAIPlatform.Application.Exceptions;
using MVisionAIPlatform.Application.Features.Profiles;
using MVisionAIPlatform.Domain.Inspections;
using MVisionAIPlatform.Infrastructure.InspectionProfiles;
using MVisionAIPlatform.Shared.Enums;

namespace MVisionAIPlatform.UnitTests.Profiles;

public class InspectionProfilesTests
{
    private static IConfiguration Config(params (string Key, string? Value)[] values) =>
        new ConfigurationBuilder()
            .AddInMemoryCollection(values.Select(v => new KeyValuePair<string, string?>(v.Key, v.Value)))
            .Build();

    private static (string, string?)[] Valid(string prefix, string id) =>
    [
        ($"{prefix}:Id", id), ($"{prefix}:DisplayName", "Name"), ($"{prefix}:PipelineId", "count-tray"),
    ];

    private static string[] Errors(IConfiguration configuration)
    {
        var result = new InspectionProfilesValidator().Validate(null, InspectionProfilesOptions.Load(configuration));
        return result.Failures?.ToArray() ?? [];
    }

    [Fact]
    public void Valid_profile_is_loaded_with_defaults()
    {
        var options = InspectionProfilesOptions.Load(Config(Valid("InspectionProfiles:0", "a")));

        var profile = Assert.Single(options.Profiles);
        Assert.Equal("objects", profile.CountSlot);
        Assert.Null(profile.ExpectedCount);
        Assert.Empty(profile.ReturnImageSlots);
        Assert.False(profile.IncludePolygons);
        Assert.Empty(Errors(Config(Valid("InspectionProfiles:0", "a"))));
    }

    [Fact]
    public void Profiles_keep_numeric_order_with_more_than_ten_entries()
    {
        var values = Enumerable.Range(0, 12).SelectMany(i => Valid($"InspectionProfiles:{i}", $"p{i}")).ToArray();

        var options = InspectionProfilesOptions.Load(Config(values));

        Assert.Equal(Enumerable.Range(0, 12).Select(i => $"p{i}"), options.Profiles.Select(p => p.Id));
    }

    [Fact]
    public void Full_profile_binds_all_fields_and_typed_overrides()
    {
        var configuration = Config(
            ("InspectionProfiles:0:Id", "a"), ("InspectionProfiles:0:DisplayName", "A"),
            ("InspectionProfiles:0:PipelineId", "count-tray"), ("InspectionProfiles:0:CountSlot", "pockets"),
            ("InspectionProfiles:0:ExpectedCount", "30"), ("InspectionProfiles:0:IncludePolygons", "true"),
            ("InspectionProfiles:0:ReturnImageSlots:0", "tray"),
            ("InspectionProfiles:0:Overrides:tray:mode", "fixed"),
            ("InspectionProfiles:0:Overrides:tray:margin", "0.5"),
            ("InspectionProfiles:0:Overrides:tray:enabled", "true"),
            ("InspectionProfiles:0:Overrides:tray:points:0:0", "10"),
            ("InspectionProfiles:0:Overrides:tray:points:0:1", "20"),
            ("InspectionProfiles:0:Overrides:tray:points:1:0", "30"),
            ("InspectionProfiles:0:Overrides:tray:points:1:1", "40"));

        var profile = Assert.Single(InspectionProfilesOptions.Load(configuration).Profiles);

        Assert.Equal("pockets", profile.CountSlot);
        Assert.Equal(30, profile.ExpectedCount);
        Assert.True(profile.IncludePolygons);
        Assert.Equal(["tray"], profile.ReturnImageSlots);
        var tray = profile.Overrides["tray"];
        Assert.Equal("fixed", tray["mode"].GetString());
        Assert.Equal(0.5, tray["margin"].GetDouble());
        Assert.True(tray["enabled"].GetBoolean());
        Assert.Equal("[[10,20],[30,40]]", tray["points"].GetRawText());
        Assert.Equal(JsonValueKind.Number, tray["points"][0][0].ValueKind);
    }

    private static IConfiguration JsonConfig(string overridesJson)
    {
        var json = "{\"InspectionProfiles\":[{\"Id\":\"a\",\"DisplayName\":\"A\",\"PipelineId\":\"p\",\"Overrides\":" + overridesJson + "}]}";
        return new ConfigurationBuilder().AddJsonStream(new MemoryStream(System.Text.Encoding.UTF8.GetBytes(json))).Build();
    }

    // Provider JSON của .NET làm mất thông tin: [] thành chuỗi rỗng, {} thành null. Không đoán mà từ chối rõ ràng.
    [Theory]
    [InlineData("""{"s":{"p":[]}}""", "Overrides.s.p")]
    [InlineData("""{"s":{"p":{}}}""", "Overrides.s.p")]
    [InlineData("""{"s":{"p":""}}""", "Overrides.s.p")]
    [InlineData("""{"s":{"p":null}}""", "Overrides.s.p")]
    [InlineData("""{"s":{"p":[1,""]}}""", "Overrides.s.p")]
    [InlineData("""{"s":{}}""", "Overrides.s")]
    [InlineData("""{"s":{"q":1,"p":{"inner":[]}}}""", "Overrides.s.p.inner")]
    public void Ambiguous_empty_override_values_are_rejected_at_startup(string overridesJson, string path)
    {
        var errors = Errors(JsonConfig(overridesJson));

        Assert.Contains(errors, e => e.Contains(path, StringComparison.Ordinal));
    }

    [Fact]
    public void Absent_or_empty_overrides_object_means_no_overrides()
    {
        var profile = Assert.Single(InspectionProfilesOptions.Load(JsonConfig("{}")).Profiles);

        Assert.Empty(profile.Overrides);
        Assert.Empty(Errors(JsonConfig("{}")));
    }

    [Fact]
    public void Json_values_keep_their_types_except_for_the_documented_limits()
    {
        var configuration = JsonConfig("""{"s":{"num":1,"flag":true,"text":"abc","list":[1,2],"nested":{"a":0.5},"strNum":"1","strBool":"true","zeroOne":{"0":"x","1":"y"}}}""");

        var s = Assert.Single(InspectionProfilesOptions.Load(configuration).Profiles).Overrides["s"];

        Assert.Equal(1, s["num"].GetInt32());
        Assert.True(s["flag"].GetBoolean());
        Assert.Equal("abc", s["text"].GetString());
        Assert.Equal("[1,2]", s["list"].GetRawText());
        Assert.Equal("""{"a":0.5}""", s["nested"].GetRawText());
        // Giới hạn đã tài liệu hoá: chuỗi số/boolean thành số/boolean, object key 0,1 thành mảng.
        Assert.Equal(JsonValueKind.Number, s["strNum"].ValueKind);
        Assert.Equal(JsonValueKind.True, s["strBool"].ValueKind);
        Assert.Equal("""["x","y"]""", s["zeroOne"].GetRawText());
        Assert.Empty(Errors(configuration));
    }

    [Fact]
    public void Duplicate_ids_are_rejected()
    {
        var errors = Errors(Config([.. Valid("InspectionProfiles:0", "a"), .. Valid("InspectionProfiles:1", "a")]));

        Assert.Contains(errors, e => e.Contains("'a'", StringComparison.Ordinal) && e.Contains("2 times", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("Id")]
    [InlineData("DisplayName")]
    [InlineData("PipelineId")]
    public void Missing_required_fields_are_rejected(string field)
    {
        var values = Valid("InspectionProfiles:0", "a").Where(v => !v.Item1.EndsWith(":" + field, StringComparison.Ordinal)).ToArray();

        Assert.Contains(Errors(Config(values)), e => e.Contains(field + " is required", StringComparison.Ordinal));
    }

    [Fact]
    public void More_than_eight_return_image_slots_are_rejected()
    {
        var slots = Enumerable.Range(0, 9).Select(i => ($"InspectionProfiles:0:ReturnImageSlots:{i}", (string?)$"s{i}"));

        var errors = Errors(Config([.. Valid("InspectionProfiles:0", "a"), .. slots]));

        Assert.Contains(errors, e => e.Contains("ReturnImageSlots", StringComparison.Ordinal));
    }

    [Fact]
    public void Eight_return_image_slots_are_accepted()
    {
        var slots = Enumerable.Range(0, 8).Select(i => ($"InspectionProfiles:0:ReturnImageSlots:{i}", (string?)$"s{i}"));

        Assert.Empty(Errors(Config([.. Valid("InspectionProfiles:0", "a"), .. slots])));
    }

    [Theory]
    [InlineData("ExpectedCount", "-1")]
    [InlineData("ExpectedCount", "abc")]
    [InlineData("IncludePolygons", "maybe")]
    public void Unparseable_values_are_reported(string field, string value)
    {
        var errors = Errors(Config([.. Valid("InspectionProfiles:0", "a"), ($"InspectionProfiles:0:{field}", value)]));

        Assert.Contains(errors, e => e.Contains(field, StringComparison.Ordinal));
    }

    [Fact]
    public void Overrides_step_that_is_not_an_object_is_reported() =>
        Assert.Contains(
            Errors(Config([.. Valid("InspectionProfiles:0", "a"), ("InspectionProfiles:0:Overrides:tray", "oops")])),
            e => e.Contains("Overrides.tray", StringComparison.Ordinal));

    [Fact]
    public void Shipped_appsettings_profiles_are_valid()
    {
        var path = Path.Combine(FindApiProject(), "appsettings.json");
        var configuration = new ConfigurationBuilder().AddJsonFile(path).Build();

        Assert.Empty(Errors(configuration));
        Assert.NotEmpty(InspectionProfilesOptions.Load(configuration).Profiles);
    }

    private static string FindApiProject()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "MVisionAIPlatform.sln")))
        {
            dir = dir.Parent;
        }

        return Path.Combine(dir!.FullName, "src", "MVisionAIPlatform.Api");
    }

    [Fact]
    public async Task Checker_reports_missing_pipeline_and_unknown_override_steps()
    {
        var profiles = new[]
        {
            Profile("ok", "count-tray", "tray"),
            Profile("no-pipeline", "gone"),
            Profile("bad-step", "count-tray", "tray", "typo"),
        };
        var engine = new PipelineEngine(new Dictionary<string, VisionPipeline>
        {
            ["count-tray"] = new("count-tray", ["tray", "1"]),
        });

        var issues = await new InspectionProfileChecker(engine, new Profiles(profiles)).CheckAsync(CancellationToken.None);

        Assert.Equal(["no-pipeline", "bad-step"], issues.Select(i => i.ProfileId));
        Assert.Contains("typo", issues[1].Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Checker_propagates_engine_failures_so_the_check_can_be_retried()
    {
        var engine = new PipelineEngine(null);

        await Assert.ThrowsAsync<VisionEngineException>(() =>
            new InspectionProfileChecker(engine, new Profiles([Profile("a", "p")])).CheckAsync(CancellationToken.None));
    }

    private static InspectionProfile Profile(string id, string pipeline, params string[] overrideSteps) => new(
        id, id, pipeline,
        overrideSteps.ToDictionary(
            s => s,
            s => (IReadOnlyDictionary<string, JsonElement>)new Dictionary<string, JsonElement>()));

    private sealed class Profiles(InspectionProfile[] items) : IInspectionProfileProvider
    {
        public IReadOnlyList<InspectionProfile> GetAll() => items;

        public InspectionProfile? Find(string profileId) => items.FirstOrDefault(p => p.Id == profileId);
    }

    private sealed class PipelineEngine(Dictionary<string, VisionPipeline>? pipelines) : IVisionEngine
    {
        public Task<VisionPipeline?> GetPipelineAsync(string pipelineId, CancellationToken cancellationToken) =>
            pipelines is null
                ? throw new VisionEngineException(
                    ErrorCodes.EngineUnreachable, ErrorCategory.Communication, retryable: true, "down")
                : Task.FromResult(pipelines.GetValueOrDefault(pipelineId));

        public Task<VisionResult> ProcessAsync(
            VisionRequest request, Stream image, string fileName, string contentType, CancellationToken cancellationToken) =>
            throw new NotSupportedException();

        public Task CheckReadyAsync(CancellationToken cancellationToken) => throw new NotSupportedException();
    }
}
