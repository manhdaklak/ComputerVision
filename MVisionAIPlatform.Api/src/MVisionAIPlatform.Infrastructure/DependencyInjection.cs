using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;

namespace MVisionAIPlatform.Infrastructure;

public static class DependencyInjection
{
    // Chưa có service nào ở B0; B1 đăng ký client engine và options tại đây.
    public static IServiceCollection AddInfrastructure(
        this IServiceCollection services,
        IConfiguration configuration)
    {
        ArgumentNullException.ThrowIfNull(configuration);
        return services;
    }
}
