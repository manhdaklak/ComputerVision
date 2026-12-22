using MVisionAIPlatform.Application.Abstractions;

namespace MVisionAIPlatform.Application.Features.Profiles;

public sealed record ProfileIssue(string ProfileId, string Message);

/// <summary>Kiểm profile với engine: pipeline có thật và mọi key của Overrides là id bước. CountSlot chỉ kiểm được lúc chạy.</summary>
public sealed class InspectionProfileChecker(IVisionEngine engine, IInspectionProfileProvider profiles)
{
    /// <exception cref="Exceptions.VisionEngineException">Không hỏi được engine (engine tắt, lỗi giao tiếp).</exception>
    public async Task<IReadOnlyList<ProfileIssue>> CheckAsync(CancellationToken cancellationToken)
    {
        var issues = new List<ProfileIssue>();
        foreach (var profile in profiles.GetAll())
        {
            var pipeline = await engine.GetPipelineAsync(profile.PipelineId, cancellationToken);
            if (pipeline is null)
            {
                issues.Add(new ProfileIssue(profile.Id, $"Pipeline '{profile.PipelineId}' does not exist in the engine."));
                continue;
            }

            var unknown = profile.Overrides.Keys.Except(pipeline.StepIds).ToArray();
            if (unknown.Length > 0)
            {
                issues.Add(new ProfileIssue(
                    profile.Id,
                    $"Overrides refer to unknown steps of pipeline '{pipeline.Id}': {string.Join(", ", unknown)} "
                    + $"(steps: {string.Join(", ", pipeline.StepIds)})."));
            }
        }

        return issues;
    }
}
