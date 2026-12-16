using System.ComponentModel.DataAnnotations;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using MVisionAIPlatform.Infrastructure;
using MVisionAIPlatform.Infrastructure.VisionEngine;

namespace MVisionAIPlatform.UnitTests.VisionEngine;

public class VisionEngineOptionsTests
{
    private static List<ValidationResult> Validate(VisionEngineOptions options)
    {
        var results = new List<ValidationResult>();
        Validator.TryValidateObject(options, new ValidationContext(options), results, validateAllProperties: true);
        return results;
    }

    [Fact]
    public void Defaults_with_a_base_url_are_valid() =>
        Assert.Empty(Validate(new VisionEngineOptions { BaseUrl = "http://localhost:8000" }));

    [Theory]
    [InlineData("")]
    [InlineData("localhost:8000")]
    [InlineData("/relative")]
    [InlineData("ftp://engine/")]
    public void Invalid_base_url_is_rejected(string baseUrl) =>
        Assert.NotEmpty(Validate(new VisionEngineOptions { BaseUrl = baseUrl }));

    [Theory]
    [InlineData(0, 1, 2, 2)]
    [InlineData(40, 0, 2, 2)]
    [InlineData(40, 1, 0, 2)]
    [InlineData(40, 1, 65, 2)]
    [InlineData(40, 1, 2, -1)]
    [InlineData(601, 1, 2, 2)]
    public void Out_of_range_numbers_are_rejected(int timeout, long maxBytes, int concurrency, int retries) =>
        Assert.NotEmpty(Validate(new VisionEngineOptions
        {
            BaseUrl = "http://engine",
            TimeoutSeconds = timeout,
            MaxImageBytes = maxBytes,
            MaxConcurrentRequests = concurrency,
            BusyRetryCount = retries,
        }));

    [Fact]
    public void AddInfrastructure_binds_the_VisionEngine_section()
    {
        using var provider = BuildProvider(new Dictionary<string, string?>
        {
            ["VisionEngine:BaseUrl"] = "http://engine:9000",
            ["VisionEngine:MaxConcurrentRequests"] = "3",
        });

        var options = provider.GetRequiredService<IOptions<VisionEngineOptions>>().Value;

        Assert.Equal("http://engine:9000", options.BaseUrl);
        Assert.Equal(3, options.MaxConcurrentRequests);
        Assert.Equal(40, options.TimeoutSeconds);
    }

    [Fact]
    public void AddInfrastructure_rejects_invalid_configuration()
    {
        using var provider = BuildProvider(new Dictionary<string, string?> { ["VisionEngine:BaseUrl"] = "not a url" });

        Assert.Throws<OptionsValidationException>(() => provider.GetRequiredService<IOptions<VisionEngineOptions>>().Value);
    }

    private static ServiceProvider BuildProvider(Dictionary<string, string?> values)
    {
        var configuration = new ConfigurationBuilder().AddInMemoryCollection(values).Build();
        return new ServiceCollection().AddLogging().AddInfrastructure(configuration).BuildServiceProvider();
    }
}
