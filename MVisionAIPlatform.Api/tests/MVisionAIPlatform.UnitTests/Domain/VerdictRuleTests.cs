using MVisionAIPlatform.Domain.Inspections;

namespace MVisionAIPlatform.UnitTests.Domain;

public class VerdictRuleTests
{
    [Theory]
    [InlineData(0)]
    [InlineData(27)]
    public void No_expected_count_gives_no_verdict_and_no_reason(int actual)
    {
        var outcome = VerdictRule.Evaluate(null, actual);

        Assert.Null(outcome.Verdict);
        Assert.Null(outcome.Reason);
    }

    [Theory]
    [InlineData(30, 30)]
    [InlineData(0, 0)]
    public void Equal_count_is_ok(int expected, int actual)
    {
        var outcome = VerdictRule.Evaluate(expected, actual);

        Assert.Equal(Verdict.Ok, outcome.Verdict);
        Assert.Equal(VerdictReason.CountMatch, outcome.Reason);
    }

    [Theory]
    [InlineData(30, 27)]
    [InlineData(30, 31)]
    [InlineData(0, 1)]
    [InlineData(5, 0)]
    public void Different_count_is_ng(int expected, int actual)
    {
        var outcome = VerdictRule.Evaluate(expected, actual);

        Assert.Equal(Verdict.Ng, outcome.Verdict);
        Assert.Equal(VerdictReason.CountMismatch, outcome.Reason);
    }

    [Theory]
    [InlineData(VerdictReason.ImageQuality)]
    [InlineData(VerdictReason.TrayNotFound)]
    public void Quality_and_tray_reasons_give_retake(VerdictReason reason)
    {
        var outcome = VerdictRule.Retake(reason);

        Assert.Equal(Verdict.Retake, outcome.Verdict);
        Assert.Equal(reason, outcome.Reason);
    }

    [Theory]
    [InlineData(VerdictReason.CountMatch)]
    [InlineData(VerdictReason.CountMismatch)]
    public void Count_reasons_cannot_be_retake(VerdictReason reason) =>
        Assert.Throws<ArgumentOutOfRangeException>(() => VerdictRule.Retake(reason));
}
