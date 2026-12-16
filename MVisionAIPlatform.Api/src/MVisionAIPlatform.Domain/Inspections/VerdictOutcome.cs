namespace MVisionAIPlatform.Domain.Inspections;

/// <summary>Kết luận và lý do; cả hai là <c>null</c> khi profile không có quy tắc.</summary>
public sealed record VerdictOutcome(Verdict? Verdict, VerdictReason? Reason)
{
    public static VerdictOutcome None { get; } = new(null, null);
}
