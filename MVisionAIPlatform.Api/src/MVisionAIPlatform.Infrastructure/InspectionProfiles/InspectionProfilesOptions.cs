using System.Globalization;
using System.Text.Json;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.Options;
using MVisionAIPlatform.Domain.Inspections;

namespace MVisionAIPlatform.Infrastructure.InspectionProfiles;

/// <summary>Các profile đọc từ mục <c>InspectionProfiles</c> và lỗi gặp khi đọc (kiểm trong <see cref="InspectionProfilesValidator"/>).</summary>
public sealed class InspectionProfilesOptions
{
    public const string SectionName = "InspectionProfiles";

    public IReadOnlyList<InspectionProfile> Profiles { get; set; } = [];

    public IReadOnlyList<string> LoadErrors { get; set; } = [];

    public static InspectionProfilesOptions Load(IConfiguration configuration)
    {
        var profiles = new List<InspectionProfile>();
        var errors = new List<string>();
        var index = 0;
        foreach (var section in configuration.GetSection(SectionName).GetChildren())
        {
            var where = $"{SectionName}[{index++}]";
            var expectedText = section["ExpectedCount"];
            int? expected = null;
            if (!string.IsNullOrWhiteSpace(expectedText))
            {
                if (int.TryParse(expectedText, NumberStyles.None, CultureInfo.InvariantCulture, out var parsed))
                {
                    expected = parsed;
                }
                else
                {
                    errors.Add($"{where}: ExpectedCount '{expectedText}' is not a non-negative integer.");
                }
            }

            var polygonsText = section["IncludePolygons"];
            var includePolygons = false;
            if (!string.IsNullOrWhiteSpace(polygonsText) && !bool.TryParse(polygonsText, out includePolygons))
            {
                errors.Add($"{where}: IncludePolygons '{polygonsText}' is not true or false.");
            }

            profiles.Add(new InspectionProfile(
                section["Id"] ?? "",
                section["DisplayName"] ?? "",
                section["PipelineId"] ?? "",
                LoadOverrides(section.GetSection("Overrides"), where, errors),
                string.IsNullOrWhiteSpace(section["CountSlot"]) ? InspectionProfile.DefaultCountSlot : section["CountSlot"]!,
                expected,
                [.. section.GetSection("ReturnImageSlots").GetChildren().Select(c => c.Value ?? "")],
                includePolygons));
        }

        return new InspectionProfilesOptions { Profiles = profiles, LoadErrors = errors };
    }

    private static Dictionary<string, IReadOnlyDictionary<string, JsonElement>> LoadOverrides(
        IConfigurationSection overrides, string where, List<string> errors)
    {
        var result = new Dictionary<string, IReadOnlyDictionary<string, JsonElement>>();
        foreach (var step in overrides.GetChildren())
        {
            var parameters = step.GetChildren().ToList();
            if (parameters.Count == 0)
            {
                errors.Add($"{where}: Overrides.{step.Key} has no parameters (an empty object or a plain value); remove the step or give it parameters.");
                continue;
            }

            var stepErrors = new List<string>();
            result[step.Key] = parameters.ToDictionary(
                p => p.Key,
                p => ConfigurationJson.ToJsonElement(p, $"Overrides.{step.Key}.{p.Key}", stepErrors));
            errors.AddRange(stepErrors.Select(e => $"{where}: {e}"));
        }

        return result;
    }
}

public sealed class InspectionProfilesValidator : IValidateOptions<InspectionProfilesOptions>
{
    public ValidateOptionsResult Validate(string? name, InspectionProfilesOptions options)
    {
        var errors = new List<string>(options.LoadErrors);
        foreach (var duplicate in options.Profiles.GroupBy(p => p.Id, StringComparer.Ordinal).Where(g => g.Key != "" && g.Count() > 1))
        {
            errors.Add($"Profile id '{duplicate.Key}' is used {duplicate.Count()} times.");
        }

        foreach (var (profile, index) in options.Profiles.Select((p, i) => (p, i)))
        {
            var where = $"{InspectionProfilesOptions.SectionName}[{index}] ('{profile.Id}')";
            Require(profile.Id, "Id");
            Require(profile.DisplayName, "DisplayName");
            Require(profile.PipelineId, "PipelineId");
            Require(profile.CountSlot, "CountSlot");
            if (profile.ReturnImageSlots.Count > InspectionProfile.MaxReturnImageSlots)
            {
                errors.Add($"{where}: ReturnImageSlots has {profile.ReturnImageSlots.Count} items, the engine accepts at most {InspectionProfile.MaxReturnImageSlots}.");
            }

            if (profile.ReturnImageSlots.Any(string.IsNullOrWhiteSpace))
            {
                errors.Add($"{where}: ReturnImageSlots contains an empty slot name.");
            }

            void Require(string value, string field)
            {
                if (string.IsNullOrWhiteSpace(value))
                {
                    errors.Add($"{where}: {field} is required.");
                }
            }
        }

        return errors.Count == 0 ? ValidateOptionsResult.Success : ValidateOptionsResult.Fail(errors);
    }
}
