using Microsoft.Extensions.Options;
using MVisionAIPlatform.Application.Abstractions;
using MVisionAIPlatform.Domain.Inspections;

namespace MVisionAIPlatform.Infrastructure.InspectionProfiles;

internal sealed class ConfigInspectionProfileProvider(IOptions<InspectionProfilesOptions> options) : IInspectionProfileProvider
{
    private readonly IReadOnlyList<InspectionProfile> _profiles = options.Value.Profiles;

    public IReadOnlyList<InspectionProfile> GetAll() => _profiles;

    public InspectionProfile? Find(string profileId) =>
        _profiles.FirstOrDefault(p => string.Equals(p.Id, profileId, StringComparison.Ordinal));
}
