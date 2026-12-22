namespace MVisionAIPlatform.Application.Exceptions;

public sealed class ProfileNotFoundException(string profileId)
    : Exception($"Inspection profile '{profileId}' does not exist.")
{
    public string ProfileId { get; } = profileId;
}
