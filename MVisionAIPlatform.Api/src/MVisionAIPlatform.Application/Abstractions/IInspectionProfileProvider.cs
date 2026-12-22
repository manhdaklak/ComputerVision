using MVisionAIPlatform.Domain.Inspections;

namespace MVisionAIPlatform.Application.Abstractions;

public interface IInspectionProfileProvider
{
    IReadOnlyList<InspectionProfile> GetAll();

    InspectionProfile? Find(string profileId);
}
