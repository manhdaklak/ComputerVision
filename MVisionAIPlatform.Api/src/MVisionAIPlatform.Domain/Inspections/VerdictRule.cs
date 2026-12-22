namespace MVisionAIPlatform.Domain.Inspections;

public static class VerdictRule
{
    public static VerdictOutcome Evaluate(int? expectedCount, int actualCount)
    {
        if (expectedCount is null)
        {
            return VerdictOutcome.None;
        }

        return actualCount == expectedCount
            ? new VerdictOutcome(Verdict.Ok, VerdictReason.CountMatch)
            : new VerdictOutcome(Verdict.Ng, VerdictReason.CountMismatch);
    }

    /// <summary>Ảnh không dùng được (chất lượng, không thấy khay): chụp lại chứ không phải NG.</summary>
    public static VerdictOutcome Retake(VerdictReason reason) => reason switch
    {
        VerdictReason.ImageQuality or VerdictReason.TrayNotFound => new VerdictOutcome(Verdict.Retake, reason),
        _ => throw new ArgumentOutOfRangeException(nameof(reason), reason, "Chỉ ImageQuality và TrayNotFound dẫn tới Retake."),
    };
}
