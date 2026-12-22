namespace MVisionAIPlatform.Application.Exceptions;

/// <summary>Mã lỗi trả cho Web (plan mục 6). Mã của engine nằm ở <see cref="VisionEngineException.EngineCode"/>.</summary>
public static class ErrorCodes
{
    public const string RequestInvalid = "REQUEST_INVALID";
    public const string ProfileNotFound = "PROFILE_NOT_FOUND";
    public const string ImageTooLarge = "IMAGE_TOO_LARGE";
    public const string BatchTooLarge = "BATCH_TOO_LARGE";
    public const string ProfileMisconfigured = "PROFILE_MISCONFIGURED";
    public const string InternalError = "INTERNAL_ERROR";
    public const string EngineProcessingFailed = "ENGINE_PROCESSING_FAILED";
    public const string EngineUnavailable = "ENGINE_UNAVAILABLE";
    public const string EngineTimeout = "ENGINE_TIMEOUT";
    public const string EngineUnreachable = "ENGINE_UNREACHABLE";
    public const string EngineBadResponse = "ENGINE_BAD_RESPONSE";
}
