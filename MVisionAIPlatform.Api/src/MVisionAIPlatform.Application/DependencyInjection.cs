using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using MVisionAIPlatform.Application.Features.Inspections;
using MVisionAIPlatform.Application.Features.Profiles;

namespace MVisionAIPlatform.Application;

public static class DependencyInjection
{
    public static IServiceCollection AddApplication(this IServiceCollection services)
    {
        services.TryAddSingleton(TimeProvider.System);
        services.AddScoped<InspectionService>();
        services.AddScoped<BatchInspectionService>();
        services.AddScoped<InspectionProfileChecker>();
        return services;
    }
}
