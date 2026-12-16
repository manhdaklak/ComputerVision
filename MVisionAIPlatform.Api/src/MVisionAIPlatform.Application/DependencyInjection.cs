using Microsoft.Extensions.DependencyInjection;

namespace MVisionAIPlatform.Application;

public static class DependencyInjection
{
    // Chưa có service nào ở B0; B2 đăng ký InspectionService tại đây.
    public static IServiceCollection AddApplication(this IServiceCollection services) => services;
}
