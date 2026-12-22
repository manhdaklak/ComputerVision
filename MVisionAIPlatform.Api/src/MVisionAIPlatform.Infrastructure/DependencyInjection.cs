using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Options;
using MVisionAIPlatform.Application.Abstractions;
using MVisionAIPlatform.Infrastructure.InspectionProfiles;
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

        services.AddOptions<InspectionProfilesOptions>()
            .Configure(options =>
            {
                var loaded = InspectionProfilesOptions.Load(configuration);
                options.Profiles = loaded.Profiles;
                options.LoadErrors = loaded.LoadErrors;
            })
            .ValidateOnStart();
        services.AddSingleton<IValidateOptions<InspectionProfilesOptions>, InspectionProfilesValidator>();
        services.AddSingleton<IInspectionProfileProvider, ConfigInspectionProfileProvider>();
        services.AddHostedService<ProfileCheckHostedService>();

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
