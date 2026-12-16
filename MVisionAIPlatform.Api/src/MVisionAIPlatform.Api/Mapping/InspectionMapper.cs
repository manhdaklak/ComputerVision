using MVisionAIPlatform.Api.ErrorHandling;
using MVisionAIPlatform.ApiModels.Inspections;
using MVisionAIPlatform.Application.Exceptions;
using MVisionAIPlatform.Application.Features.Inspections;
using MVisionAIPlatform.Domain.Inspections;

namespace MVisionAIPlatform.Api.Mapping;

public static class InspectionMapper
{
    public static InspectionResponse ToResponse(InspectionResult r, string requestId) => new(
        requestId,
        r.EngineRequestId,
        r.CorrelationId,
        r.ProfileId,
        r.Pipeline is null ? null : new PipelineRefResponse(r.Pipeline.Id, r.Pipeline.Version),
        r.Verdict switch
        {
            null => null,
            Verdict.Ok => VerdictValue.Ok,
            Verdict.Ng => VerdictValue.Ng,
            Verdict.Retake => VerdictValue.Retake,
            _ => throw new ArgumentOutOfRangeException(nameof(r), r.Verdict, "Unknown verdict."),
        },
        r.VerdictReason switch
        {
            null => null,
            VerdictReason.CountMatch => VerdictReasonValue.CountMatch,
            VerdictReason.CountMismatch => VerdictReasonValue.CountMismatch,
            VerdictReason.ImageQuality => VerdictReasonValue.ImageQuality,
            VerdictReason.TrayNotFound => VerdictReasonValue.TrayNotFound,
            _ => throw new ArgumentOutOfRangeException(nameof(r), r.VerdictReason, "Unknown verdict reason."),
        },
        r.ExpectedCount,
        r.ActualCount,
        r.Quality is null ? null : new QualityResponse(r.Quality.Failed, r.Quality.Metrics),
        r.Image is null ? null : new ImageSizeResponse(r.Image.Width, r.Image.Height),
        [.. r.Counts.Select(c => new CountResponse(c.Slot, c.Label, c.Value, c.Method))],
        [.. r.Objects.Select(o => new DetectedObjectResponse(
            o.Id, o.Slot, o.Label, o.Kind, o.Confidence,
            new BoxResponse(o.Bbox.X, o.Bbox.Y, o.Bbox.Width, o.Bbox.Height),
            new PointResponse(o.Centroid.X, o.Centroid.Y),
            o.Area,
            o.Polygon?.Select(p => new PointResponse(p.X, p.Y)).ToArray(),
            o.Attributes))],
        [.. r.Images.Select(i => new ResultImageResponse(i.Slot, i.Width, i.Height, i.MediaType, i.Data))],
        r.Timing is null ? null : new TimingResponse(
            r.Timing.EngineTotalMs, r.Timing.EngineDecodeMs, r.Timing.EnginePipelineMs, r.Timing.TotalMs));

    public static InspectionProfileResponse ToResponse(InspectionProfile p) =>
        new(p.Id, p.DisplayName, p.ExpectedCount);

    public static BatchInspectionResponse ToResponse(BatchInspectionResult r, string requestId) => new(
        r.CorrelationId,
        r.ProfileId,
        new BatchSummaryResponse(r.Summary.Total, r.Summary.Ok, r.Summary.Ng, r.Summary.Retake, r.Summary.Failed),
        [.. r.Items.Select(i => new BatchItemResponse(
            i.Index,
            i.FileName,
            i.Result is null ? null : ToResponse(i.Result, requestId),
            i.Problem is null ? null : ToProblemResponse(i.Problem)))]);

    public static BatchItemProblem ToProblem(InspectionException ex) =>
        new(ex.ApiCode, ex.Category, Retryable: false, ex.Message);

    private static BatchProblemResponse ToProblemResponse(BatchItemProblem p) => new(
        p.Code,
        p.Category.ToString().ToLowerInvariant(),
        p.Retryable,
        p.Title ?? ApiError.FromCode(p.Code, p.Category, p.Retryable).Detail);
}
