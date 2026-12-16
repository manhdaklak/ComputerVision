using MVisionAIPlatform.Shared.Constants;

namespace MVisionAIPlatform.UnitTests;

public class CorrelationIdFormatTests
{
    [Theory]
    [InlineData("line1-tray-000123")]
    [InlineData("a")]
    [InlineData("A.b_c:d-9")]
    public void IsValid_returns_true_for_safe_ids(string value) =>
        Assert.True(CorrelationIdFormat.IsValid(value));

    [Fact]
    public void IsValid_accepts_128_chars_and_rejects_129()
    {
        Assert.True(CorrelationIdFormat.IsValid(new string('a', 128)));
        Assert.False(CorrelationIdFormat.IsValid(new string('a', 129)));
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("has space")]
    [InlineData("semi;colon")]
    [InlineData("tab\there")]
    [InlineData("id\n")]
    [InlineData("tiếng-việt")]
    public void IsValid_returns_false_for_missing_or_unsafe_ids(string? value) =>
        Assert.False(CorrelationIdFormat.IsValid(value));

    [Fact]
    public void Header_name_matches_engine() =>
        Assert.Equal("X-Correlation-ID", HeaderNames.CorrelationId);
}
