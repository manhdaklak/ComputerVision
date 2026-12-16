using System.ComponentModel.DataAnnotations;
using MVisionAIPlatform.Api.Options;
using MVisionAIPlatform.Infrastructure.VisionEngine;

namespace MVisionAIPlatform.IntegrationTests;

public class LimitOptionsTests
{
    private const long TwoGiB = 2L * 1024 * 1024 * 1024;

    private static bool IsValid(object options) =>
        Validator.TryValidateObject(options, new ValidationContext(options), [], validateAllProperties: true);

    [Theory]
    [InlineData(1L, true)]
    [InlineData(TwoGiB, true)]
    [InlineData(TwoGiB + 1, false)]
    [InlineData(long.MaxValue, false)]
    [InlineData(0L, false)]
    [InlineData(-1L, false)]
    public void MaxBatchBytes_is_capped(long value, bool valid) =>
        Assert.Equal(valid, IsValid(new InspectionOptions { MaxBatchBytes = value }));

    [Theory]
    [InlineData(1L, true)]
    [InlineData(TwoGiB, true)]
    [InlineData(TwoGiB + 1, false)]
    [InlineData(long.MaxValue, false)]
    [InlineData(0L, false)]
    public void MaxImageBytes_is_capped(long value, bool valid) =>
        Assert.Equal(valid, IsValid(new VisionEngineOptions { BaseUrl = "http://engine", MaxImageBytes = value }));

    [Theory]
    [InlineData("Inspection:MaxBatchBytes", "9223372036854775807")]
    [InlineData("VisionEngine:MaxImageBytes", "9223372036854775807")]
    public void Oversized_limits_stop_startup_instead_of_overflowing(string key, string value)
    {
        using var host = new ApiTestHost(new() { [key] = value });

        var ex = Assert.ThrowsAny<Exception>(host.CreateClient);

        Assert.Contains(key.Split(':')[1], ex.ToString(), StringComparison.Ordinal);
    }

    [Fact]
    public async Task Limits_at_the_cap_work_without_overflow()
    {
        using var host = new ApiTestHost(new() { ["Inspection:MaxBatchBytes"] = TwoGiB.ToString(), ["VisionEngine:MaxImageBytes"] = TwoGiB.ToString() });
        using var client = host.CreateClient();

        using var response = await client.PostAsync("/api/v1/inspections", ApiTestHost.Form());

        Assert.True(response.IsSuccessStatusCode);
    }
}
