using System.Text.Json;
using MVisionAIPlatform.Application.Abstractions;
using MVisionAIPlatform.Application.Exceptions;
using MVisionAIPlatform.Application.Features.Inspections;
using MVisionAIPlatform.Domain.Inspections;
using MVisionAIPlatform.Shared.Enums;

namespace MVisionAIPlatform.UnitTests.Application;

public class InspectionServiceTests
{
    private static InspectionProfile Profile(int? expected = 30, string countSlot = "objects", string id = "tray-a") => new(
        id, "Khay A", "count-tray",
        new Dictionary<string, IReadOnlyDictionary<string, JsonElement>>(),
        countSlot, expected, ["tray"], IncludePolygons: true);

    private static VisionResult Result(params VisionCount[] counts) => new(
        "eng-1", "corr-1", new VisionImageInfo(640, 480), new VisionPipelineRef("count-tray", 1),
        new VisionTiming(1, 2, 3), counts, [], []);

    private static (InspectionService Service, StubEngine Engine) Create(StubEngine engine, params InspectionProfile[] profiles) =>
        (new InspectionService(engine, new StubProfiles(profiles), TimeProvider.System), engine);

    private static Task<InspectionResult> Inspect(InspectionService service, string profileId = "tray-a") =>
        service.InspectAsync(profileId, new MemoryStream([1, 2, 3]), "a.png", "image/png", "corr-1", CancellationToken.None);

    [Fact]
    public async Task Matching_count_is_ok_and_sends_profile_settings_to_engine()
    {
        var (service, engine) = Create(
            new StubEngine(Result(new VisionCount("objects", "part", 30, "m@1"))), Profile());

        var result = await Inspect(service);

        Assert.Equal(Verdict.Ok, result.Verdict);
        Assert.Equal(VerdictReason.CountMatch, result.VerdictReason);
        Assert.Equal(30, result.ActualCount);
        Assert.Equal(30, result.ExpectedCount);
        Assert.Equal("eng-1", result.EngineRequestId);
        Assert.Equal(new VisionImageInfo(640, 480), result.Image);
        Assert.Equal(new InspectionTiming(3, 1, 2, result.Timing!.TotalMs), result.Timing);
        var sent = Assert.Single(engine.Requests);
        Assert.Equal("count-tray", sent.PipelineId);
        Assert.Equal(["tray"], sent.ReturnImageSlots);
        Assert.True(sent.IncludePolygons);
        Assert.Equal("corr-1", sent.CorrelationId);
        Assert.Equal("tray-a", sent.ProfileId);
    }

    [Fact]
    public async Task Different_count_is_ng()
    {
        var (service, _) = Create(new StubEngine(Result(new VisionCount("objects", "part", 27, "m@1"))), Profile());

        var result = await Inspect(service);

        Assert.Equal(Verdict.Ng, result.Verdict);
        Assert.Equal(VerdictReason.CountMismatch, result.VerdictReason);
        Assert.Equal(27, result.ActualCount);
    }

    [Fact]
    public async Task Profile_without_expected_count_reports_count_but_no_verdict()
    {
        var (service, _) = Create(new StubEngine(Result(new VisionCount("objects", "part", 27, "m@1"))), Profile(expected: null));

        var result = await Inspect(service);

        Assert.Null(result.Verdict);
        Assert.Null(result.VerdictReason);
        Assert.Null(result.ExpectedCount);
        Assert.Equal(27, result.ActualCount);
    }

    [Fact]
    public async Task Count_comes_from_the_profile_count_slot()
    {
        var (service, _) = Create(
            new StubEngine(Result(new VisionCount("objects", "a", 5, "m"), new VisionCount("pockets", "b", 30, "m"))),
            Profile(countSlot: "pockets"));

        var result = await Inspect(service);

        Assert.Equal(30, result.ActualCount);
        Assert.Equal(Verdict.Ok, result.Verdict);
        Assert.Equal(2, result.Counts.Count);
    }

    [Fact]
    public async Task Missing_count_slot_is_a_configuration_error()
    {
        var (service, _) = Create(new StubEngine(Result(new VisionCount("objects", "a", 5, "m"))), Profile(countSlot: "pockets"));

        var ex = await Assert.ThrowsAsync<InspectionException>(() => Inspect(service));

        Assert.Equal(ErrorCodes.ProfileMisconfigured, ex.ApiCode);
        Assert.Equal(ErrorCategory.Configuration, ex.Category);
        Assert.Contains("pockets", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Image_quality_failure_becomes_retake_with_quality_and_empty_results()
    {
        var details = new Dictionary<string, JsonElement>
        {
            ["failed"] = JsonDocument.Parse("""["blur","dark"]""").RootElement.Clone(),
            ["metrics"] = JsonDocument.Parse("""{"blur":3.5,"brightness":12}""").RootElement.Clone(),
        };
        var (service, _) = Create(new StubEngine(RetakeException("IMAGE_QUALITY", details)), Profile());

        var result = await Inspect(service);

        Assert.Equal(Verdict.Retake, result.Verdict);
        Assert.Equal(VerdictReason.ImageQuality, result.VerdictReason);
        Assert.Equal(["blur", "dark"], result.Quality!.Failed);
        Assert.Equal(3.5, result.Quality.Metrics["blur"]);
        Assert.Equal(12, result.Quality.Metrics["brightness"]);
        Assert.Null(result.ActualCount);
        Assert.Empty(result.Counts);
        Assert.Empty(result.Objects);
        Assert.Empty(result.Images);
        Assert.Null(result.Pipeline);
        Assert.Equal("eng-9", result.EngineRequestId);
        Assert.Equal("corr-1", result.CorrelationId);
    }

    [Fact]
    public async Task Tray_not_found_becomes_retake_without_quality()
    {
        var (service, _) = Create(new StubEngine(RetakeException("TRAY_NOT_FOUND", null)), Profile());

        var result = await Inspect(service);

        Assert.Equal(Verdict.Retake, result.Verdict);
        Assert.Equal(VerdictReason.TrayNotFound, result.VerdictReason);
        Assert.Null(result.Quality);
    }

    [Fact]
    public async Task Image_quality_with_unexpected_details_shape_still_gives_retake()
    {
        var details = new Dictionary<string, JsonElement>
        {
            ["failed"] = JsonDocument.Parse("\"blur\"").RootElement.Clone(),
            ["metrics"] = JsonDocument.Parse("""{"blur":"x"}""").RootElement.Clone(),
        };
        var (service, _) = Create(new StubEngine(RetakeException("IMAGE_QUALITY", details)), Profile());

        var result = await Inspect(service);

        Assert.Empty(result.Quality!.Failed);
        Assert.Empty(result.Quality.Metrics);
    }

    [Fact]
    public async Task Other_engine_errors_propagate()
    {
        var failure = new VisionEngineException(
            ErrorCodes.EngineTimeout, ErrorCategory.Timeout, retryable: true, "timeout");
        var (service, _) = Create(new StubEngine(failure), Profile());

        var ex = await Assert.ThrowsAsync<VisionEngineException>(() => Inspect(service));

        Assert.Same(failure, ex);
    }

    [Fact]
    public async Task Unknown_profile_is_not_found_and_engine_is_not_called()
    {
        var (service, engine) = Create(new StubEngine(Result()), Profile());

        var ex = await Assert.ThrowsAsync<ProfileNotFoundException>(() => Inspect(service, "nope"));

        Assert.Equal("nope", ex.ProfileId);
        Assert.Empty(engine.Requests);
    }

    private static VisionEngineException RetakeException(string code, IReadOnlyDictionary<string, JsonElement>? details) =>
        new(code, ErrorCategory.Validation, retryable: false, "retake", code, 422, "eng-9", details);

    private sealed class StubProfiles(InspectionProfile[] profiles) : IInspectionProfileProvider
    {
        public IReadOnlyList<InspectionProfile> GetAll() => profiles;

        public InspectionProfile? Find(string profileId) => profiles.FirstOrDefault(p => p.Id == profileId);
    }

    private sealed class StubEngine : IVisionEngine
    {
        private readonly VisionResult? _result;
        private readonly Exception? _failure;

        public StubEngine(VisionResult result) => _result = result;

        public StubEngine(Exception failure) => _failure = failure;

        public List<VisionRequest> Requests { get; } = [];

        public Task<VisionResult> ProcessAsync(
            VisionRequest request, Stream image, string fileName, string contentType, CancellationToken cancellationToken)
        {
            Requests.Add(request);
            return _failure is null ? Task.FromResult(_result!) : Task.FromException<VisionResult>(_failure);
        }

        public Task<VisionPipeline?> GetPipelineAsync(string pipelineId, CancellationToken cancellationToken) =>
            throw new NotSupportedException();

        public Task CheckReadyAsync(CancellationToken cancellationToken) => throw new NotSupportedException();
    }
}
