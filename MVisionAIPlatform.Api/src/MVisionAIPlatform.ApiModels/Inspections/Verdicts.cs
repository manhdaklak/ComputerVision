using System.Text.Json.Serialization;

namespace MVisionAIPlatform.ApiModels.Inspections;

[JsonConverter(typeof(JsonStringEnumConverter<VerdictValue>))]
public enum VerdictValue
{
    [JsonStringEnumMemberName("OK")]
    Ok,

    [JsonStringEnumMemberName("NG")]
    Ng,

    [JsonStringEnumMemberName("Retake")]
    Retake,
}

[JsonConverter(typeof(JsonStringEnumConverter<VerdictReasonValue>))]
public enum VerdictReasonValue
{
    [JsonStringEnumMemberName("COUNT_MATCH")]
    CountMatch,

    [JsonStringEnumMemberName("COUNT_MISMATCH")]
    CountMismatch,

    [JsonStringEnumMemberName("IMAGE_QUALITY")]
    ImageQuality,

    [JsonStringEnumMemberName("TRAY_NOT_FOUND")]
    TrayNotFound,
}
