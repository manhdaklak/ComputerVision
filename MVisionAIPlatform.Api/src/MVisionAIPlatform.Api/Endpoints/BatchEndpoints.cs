using Microsoft.Extensions.Options;
using MVisionAIPlatform.Api.ErrorHandling;
using MVisionAIPlatform.Api.Mapping;
using MVisionAIPlatform.ApiModels.Inspections;
using MVisionAIPlatform.Api.Middleware;
using MVisionAIPlatform.Api.Options;
using MVisionAIPlatform.Application.Exceptions;
using MVisionAIPlatform.Application.Features.Inspections;
using MVisionAIPlatform.Infrastructure.VisionEngine;

namespace MVisionAIPlatform.Api.Endpoints;

public static class BatchEndpoints
{
    public static IEndpointRouteBuilder MapBatchEndpoints(this IEndpointRouteBuilder app)
    {
        // Xem ghi chú antiforgery ở InspectionEndpoints: form được đọc thủ công, API không dùng cookie xác thực.
        app.MapPost("/api/v1/inspections/batch", InspectBatchAsync)
            .DisableAntiforgery()
            .WithName("createBatchInspection")
            .WithTags("Inspections")
            .WithSummary("Inspects several images with one profile.")
            .WithDescription(
                "Returns 200 once every image was processed, even if some failed; failures are in items[].problem. "
                + "Images that cannot be judged are items with verdict Retake. Result images are never returned in a batch. "
                + "Items with a null verdict (profile without expectedCount) count only in summary.total.")
            .DocumentMultipartBody<BatchUploadForm>()
            .Produces<BatchInspectionResponse>()
            .ProducesProblemResponses(
                StatusCodes.Status400BadRequest, StatusCodes.Status404NotFound, StatusCodes.Status413PayloadTooLarge,
                StatusCodes.Status500InternalServerError);
        return app;
    }

    private static async Task<IResult> InspectBatchAsync(
        HttpContext context,
        BatchInspectionService service,
        IOptions<VisionEngineOptions> engineOptions,
        IOptions<InspectionOptions> inspectionOptions,
        CancellationToken cancellationToken)
    {
        var maxImageBytes = engineOptions.Value.MaxImageBytes;
        var maxBatchImages = inspectionOptions.Value.MaxBatchImages;
        var maxBatchBytes = inspectionOptions.Value.MaxBatchBytes;
        var bodyLimit = maxBatchBytes + UploadRules.MultipartOverheadBytes;
        Func<InspectionException> tooLarge = () =>
            InspectionException.BatchTooLarge($"The request is larger than {bodyLimit} bytes.");

        if (context.Request.ContentLength > bodyLimit)
        {
            throw tooLarge();
        }

        UploadRules.LimitBody(context, bodyLimit);
        var form = await UploadRules.ReadFormAsync(context.Request, tooLarge, cancellationToken);

        var profileId = form["profileId"].ToString();
        if (string.IsNullOrWhiteSpace(profileId))
        {
            throw InspectionException.RequestInvalid("Field 'profileId' is required.");
        }

        var files = form.Files.GetFiles("images");
        if (files.Count == 0)
        {
            throw InspectionException.RequestInvalid("At least one file in field 'images' is required.");
        }

        if (files.Count > maxBatchImages)
        {
            throw InspectionException.RequestInvalid($"At most {maxBatchImages} images are accepted per batch.");
        }

        if (files.Sum(f => f.Length) > maxBatchBytes)
        {
            throw InspectionException.BatchTooLarge($"The images together are larger than {maxBatchBytes} bytes.");
        }

        var streams = new List<Stream>();
        try
        {
            var images = files.Select(file =>
            {
                var fileName = UploadRules.FileNameOf(file);
                var contentType = UploadRules.ContentTypeOf(file);
                if (UploadRules.Validate(file, maxImageBytes) is { } invalid)
                {
                    return new BatchImage(fileName, contentType, null, InspectionMapper.ToProblem(invalid));
                }

                var stream = file.OpenReadStream();
                streams.Add(stream);
                return new BatchImage(fileName, contentType, stream);
            }).ToList();

            var correlationId = context.Items[CorrelationIdMiddleware.ItemKey] as string;
            var result = await service.InspectAsync(profileId, images, correlationId, cancellationToken);
            return Results.Ok(InspectionMapper.ToResponse(result, context.TraceIdentifier));
        }
        finally
        {
            foreach (var stream in streams)
            {
                await stream.DisposeAsync();
            }
        }
    }
}
