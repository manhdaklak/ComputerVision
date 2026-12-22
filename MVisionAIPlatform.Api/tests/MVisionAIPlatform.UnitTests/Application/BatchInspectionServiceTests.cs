using System.Text.Json;
using Microsoft.Extensions.Logging.Abstractions;
using MVisionAIPlatform.Application.Abstractions;
using MVisionAIPlatform.Application.Exceptions;
using MVisionAIPlatform.Application.Features.Inspections;
using MVisionAIPlatform.Domain.Inspections;
using MVisionAIPlatform.Shared.Enums;

namespace MVisionAIPlatform.UnitTests.Application;

public class BatchInspectionServiceTests
{
    private static InspectionProfile Profile(int? expected = 30, string[]? slots = null) => new(
        "tray-a", "Khay A", "count-tray",
        new Dictionary<string, IReadOnlyDictionary<string, JsonElement>>(),
        "objects", expected, slots ?? ["tray"]);

    private static VisionResult Result(int count, params VisionImage[] images) => new(
        "eng", "corr", new VisionImageInfo(10, 10), new VisionPipelineRef("count-tray", 1), new VisionTiming(1, 2, 3),
        [new VisionCount("objects", "part", count, "m")], [], images);

    private static BatchImage Image(string name) => new(name, "image/png", new MemoryStream([1, 2, 3]));

    private static BatchInspectionService Create(Engine engine, InspectionProfile? profile = null)
    {
        var provider = new Profiles(profile ?? Profile());
        return new BatchInspectionService(
            new InspectionService(engine, provider, TimeProvider.System), provider, NullLogger<BatchInspectionService>.Instance);
    }

    private static Task<BatchInspectionResult> Run(BatchInspectionService service, BatchImage[] images, CancellationToken ct = default) =>
        service.InspectAsync("tray-a", images, "corr-1", ct);

    [Fact]
    public async Task Items_keep_upload_order_even_when_the_engine_finishes_out_of_order()
    {
        var gates = new Dictionary<string, TaskCompletionSource<VisionResult>>
        {
            ["a.png"] = new(TaskCreationOptions.RunContinuationsAsynchronously),
            ["b.png"] = new(TaskCreationOptions.RunContinuationsAsynchronously),
            ["c.png"] = new(TaskCreationOptions.RunContinuationsAsynchronously),
        };
        var engine = new Engine((_, name) => gates[name].Task);
        var run = Run(Create(engine), [Image("a.png"), Image("b.png"), Image("c.png")]);

        gates["c.png"].SetResult(Result(30));
        gates["a.png"].SetResult(Result(27));
        gates["b.png"].SetResult(Result(30));
        var result = await run;

        Assert.Equal([0, 1, 2], result.Items.Select(i => i.Index));
        Assert.Equal(["a.png", "b.png", "c.png"], result.Items.Select(i => i.FileName));
        Assert.Equal([27, 30, 30], result.Items.Select(i => i.Result!.ActualCount));
        Assert.Equal("corr-1", result.CorrelationId);
        Assert.Equal("tray-a", result.ProfileId);
    }

    [Fact]
    public async Task Summary_counts_each_outcome_and_failed_items_are_in_total()
    {
        var plan = new Dictionary<string, Func<Task<VisionResult>>>
        {
            ["ok.png"] = () => Task.FromResult(Result(30)),
            ["ng.png"] = () => Task.FromResult(Result(27)),
            ["retake.png"] = () => Task.FromException<VisionResult>(new VisionEngineException(
                "IMAGE_QUALITY", ErrorCategory.Validation, false, "m", "IMAGE_QUALITY", 422)),
            ["timeout.png"] = () => Task.FromException<VisionResult>(new VisionEngineException(
                ErrorCodes.EngineTimeout, ErrorCategory.Timeout, true, "secret")),
        };
        var engine = new Engine((_, name) => plan[name]());
        var rejected = new BatchImage("x.gif", "image/gif", null, new BatchItemProblem("REQUEST_INVALID", ErrorCategory.Validation, false, "Unsupported"));

        var result = await Run(Create(engine), [Image("ok.png"), Image("ng.png"), Image("retake.png"), Image("timeout.png"), rejected]);

        Assert.Equal(new BatchSummary(5, 1, 1, 1, 2), result.Summary);
        Assert.Equal(Verdict.Retake, result.Items[2].Result!.Verdict);
        Assert.Null(result.Items[2].Problem);
        var timeout = result.Items[3].Problem!;
        Assert.Equal((ErrorCodes.EngineTimeout, ErrorCategory.Timeout, true), (timeout.Code, timeout.Category, timeout.Retryable));
        Assert.Null(timeout.Title);
        Assert.Equal("REQUEST_INVALID", result.Items[4].Problem!.Code);
        Assert.Null(result.Items[4].Result);
        Assert.Equal(4, engine.Calls.Count);
    }

    [Fact]
    public async Task One_failing_item_does_not_stop_the_others()
    {
        var engine = new Engine((_, name) => name == "bad.png"
            ? Task.FromException<VisionResult>(new InvalidOperationException("boom"))
            : Task.FromResult(Result(30)));

        var result = await Run(Create(engine), [Image("a.png"), Image("bad.png"), Image("c.png")]);

        Assert.Equal(Verdict.Ok, result.Items[0].Result!.Verdict);
        Assert.Equal(ErrorCodes.InternalError, result.Items[1].Problem!.Code);
        Assert.Equal(ErrorCategory.Internal, result.Items[1].Problem!.Category);
        Assert.Equal(Verdict.Ok, result.Items[2].Result!.Verdict);
        Assert.Equal(new BatchSummary(3, 2, 0, 0, 1), result.Summary);
    }

    [Fact]
    public async Task Profile_without_expected_count_counts_only_in_total()
    {
        var engine = new Engine((_, _) => Task.FromResult(Result(30)));

        var result = await Run(Create(engine, Profile(expected: null)), [Image("a.png"), Image("b.png")]);

        Assert.Equal(new BatchSummary(2, 0, 0, 0, 0), result.Summary);
        Assert.All(result.Items, i => Assert.Null(i.Result!.Verdict));
    }

    [Fact]
    public async Task Return_image_slots_are_ignored_and_images_are_stripped()
    {
        var engine = new Engine((_, _) => Task.FromResult(Result(30, new VisionImage("tray", 1, 1, "image/png", "AAEC"))));

        var result = await Run(Create(engine), [Image("a.png")]);

        Assert.Empty(Assert.Single(engine.Requests).ReturnImageSlots!);
        Assert.Empty(result.Items[0].Result!.Images);
    }

    [Fact]
    public async Task Caller_cancellation_stops_remaining_items_and_is_rethrown()
    {
        using var cts = new CancellationTokenSource();
        var engine = new Engine((_, _) =>
        {
            cts.Cancel();
            return Task.FromResult(Result(30));
        });

        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => Run(Create(engine), [Image("a.png"), Image("b.png"), Image("c.png")], cts.Token));

        Assert.Single(engine.Calls);
    }

    [Fact]
    public async Task Cancellation_inside_the_engine_is_not_turned_into_an_item_problem()
    {
        using var cts = new CancellationTokenSource();
        var engine = new Engine((_, _) => Task.FromCanceled<VisionResult>(new CancellationToken(canceled: true)));

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Run(Create(engine), [Image("a.png")], cts.Token));
    }

    [Fact]
    public async Task Unknown_profile_fails_the_whole_batch_before_any_engine_call()
    {
        var engine = new Engine((_, _) => Task.FromResult(Result(30)));

        await Assert.ThrowsAsync<ProfileNotFoundException>(
            () => Create(engine).InspectAsync("nope", [Image("a.png")], null, CancellationToken.None));

        Assert.Empty(engine.Calls);
    }

    private sealed class Profiles(InspectionProfile profile) : IInspectionProfileProvider
    {
        public IReadOnlyList<InspectionProfile> GetAll() => [profile];

        public InspectionProfile? Find(string profileId) => profileId == profile.Id ? profile : null;
    }

    private sealed class Engine(Func<VisionRequest, string, Task<VisionResult>> handler) : IVisionEngine
    {
        private readonly object _lock = new();

        public List<string> Calls { get; } = [];

        public List<VisionRequest> Requests { get; } = [];

        public Task<VisionResult> ProcessAsync(
            VisionRequest request, Stream image, string fileName, string contentType, CancellationToken cancellationToken)
        {
            lock (_lock)
            {
                Calls.Add(fileName);
                Requests.Add(request);
            }

            return handler(request, fileName);
        }

        public Task<VisionPipeline?> GetPipelineAsync(string pipelineId, CancellationToken cancellationToken) =>
            throw new NotSupportedException();

        public Task CheckReadyAsync(CancellationToken cancellationToken) => throw new NotSupportedException();
    }
}
