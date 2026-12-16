using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Options;
using MVisionAIPlatform.Application.Abstractions;
using MVisionAIPlatform.Infrastructure.VisionEngine;

namespace MVisionAIPlatform.Infrastructure;

public static class DependencyInjection
{
    public static IServiceCollection AddInfrastructure(
        this IServiceCollection services,
        IConfiguration configuration)
    {
        ArgumentNullException.ThrowIfNull(configuration);

        services.AddOptions<VisionEngineOptions>()
            .Bind(configuration.GetSection(VisionEngineOptions.SectionName))
            .ValidateDataAnnotations()
            .ValidateOnStart();

        services.TryAddSingleton(TimeProvider.System);
        services.AddSingleton(sp =>
            new VisionEngineGate(sp.GetRequiredService<IOptions<VisionEngineOptions>>().Value.MaxConcurrentRequests));

        services.AddHttpClient<IVisionEngine, VisionEngineClient>((sp, client) =>
        {
            var options = sp.GetRequiredService<IOptions<VisionEngineOptions>>().Value;
            client.BaseAddress = new Uri(options.BaseUrl.TrimEnd('/') + "/");
            // Timeout tính riêng cho từng lần thử trong client để phân biệt huỷ của người dùng với hết giờ.
            client.Timeout = Timeout.InfiniteTimeSpan;
        });

        return services;
    }
}
