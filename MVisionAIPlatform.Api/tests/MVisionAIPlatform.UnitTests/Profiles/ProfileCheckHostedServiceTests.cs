using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging.Abstractions;
using MVisionAIPlatform.Application.Abstractions;
using MVisionAIPlatform.Application.Exceptions;
using MVisionAIPlatform.Application.Features.Profiles;
using MVisionAIPlatform.Domain.Inspections;
using MVisionAIPlatform.Infrastructure.InspectionProfiles;
using MVisionAIPlatform.Shared.Enums;
using MVisionAIPlatform.UnitTests.VisionEngine;

namespace MVisionAIPlatform.UnitTests.Profiles;

public class ProfileCheckHostedServiceTests
{
    [Theory]
    [InlineData(typeof(InvalidOperationException))]
    [InlineData(typeof(NullReferenceException))]
    [InlineData(typeof(VisionEngineException))]
    public async Task Unexpected_failures_are_logged_and_retried_without_stopping_the_host(Type failure)
    {
        var engine = new FlakyEngine(failures: 2, failure);
        var services = new ServiceCollection()
            .AddSingleton<IVisionEngine>(engine)
            .AddSingleton<IInspectionProfileProvider>(new OneProfile())
            .AddScoped<InspectionProfileChecker>()
            .BuildServiceProvider();
        var time = new FakeTimeProvider(TimeSpan.FromSeconds(40));
        using var service = new ProfileCheckHostedService(
            services.GetRequiredService<IServiceScopeFactory>(), time, NullLogger<ProfileCheckHostedService>.Instance);

        await service.StartAsync(CancellationToken.None);
        await service.ExecuteTask!.WaitAsync(TimeSpan.FromSeconds(10));

        Assert.True(service.ExecuteTask.IsCompletedSuccessfully);
        Assert.Equal(3, engine.Calls);
        Assert.Equal(2, time.Delays.Count);
        await service.StopAsync(CancellationToken.None);
    }

    [Fact]
    public async Task Shutdown_during_the_retry_wait_ends_quietly()
    {
        var engine = new FlakyEngine(failures: int.MaxValue, typeof(VisionEngineException));
        var services = new ServiceCollection()
            .AddSingleton<IVisionEngine>(engine)
            .AddSingleton<IInspectionProfileProvider>(new OneProfile())
            .AddScoped<InspectionProfileChecker>()
            .BuildServiceProvider();
        var time = new FakeTimeProvider(TimeSpan.FromSeconds(40)) { HoldDelays = true };
        using var service = new ProfileCheckHostedService(
            services.GetRequiredService<IServiceScopeFactory>(), time, NullLogger<ProfileCheckHostedService>.Instance);

        await service.StartAsync(CancellationToken.None);
        while (time.HeldCount == 0)
        {
            await Task.Yield();
        }

        await service.StopAsync(CancellationToken.None);

        Assert.True(service.ExecuteTask!.IsCompletedSuccessfully);
    }

    private sealed class OneProfile : IInspectionProfileProvider
    {
        private static readonly InspectionProfile Profile = new(
            "a", "A", "p", new Dictionary<string, IReadOnlyDictionary<string, System.Text.Json.JsonElement>>());

        public IReadOnlyList<InspectionProfile> GetAll() => [Profile];

        public InspectionProfile? Find(string profileId) => Profile;
    }

    private sealed class FlakyEngine(int failures, Type failure) : IVisionEngine
    {
        public int Calls { get; private set; }

        public Task<VisionPipeline?> GetPipelineAsync(string pipelineId, CancellationToken cancellationToken)
        {
            if (++Calls <= failures)
            {
                throw failure == typeof(VisionEngineException)
                    ? new VisionEngineException(ErrorCodes.EngineUnreachable, ErrorCategory.Communication, true, "down")
                    : (Exception)Activator.CreateInstance(failure)!;
            }

            return Task.FromResult<VisionPipeline?>(new VisionPipeline("p", []));
        }

        public Task<VisionResult> ProcessAsync(
            VisionRequest request, Stream image, string fileName, string contentType, CancellationToken cancellationToken) =>
            throw new NotSupportedException();

        public Task CheckReadyAsync(CancellationToken cancellationToken) => throw new NotSupportedException();
    }
}
