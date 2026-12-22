using Microsoft.Extensions.Options;
using MVisionAIPlatform.Api.ErrorHandling;
using MVisionAIPlatform.Api.Mapping;
using MVisionAIPlatform.Api.Middleware;
using MVisionAIPlatform.Api.Options;
using MVisionAIPlatform.ApiModels.Inspections;
using MVisionAIPlatform.Application.Abstractions;
using MVisionAIPlatform.Application.Exceptions;
using MVisionAIPlatform.Application.Features.Inspections;
using MVisionAIPlatform.Infrastructure.VisionEngine;

namespace MVisionAIPlatform.Api.Endpoints;

public static class InspectionEndpoints
{
    public static IEndpointRouteBuilder MapInspectionEndpoints(this IEndpointRouteBuilder app)
    {
        var api = app.MapGroup("/api/v1");

        api.MapGet("/inspection-profiles", (IInspectionProfileProvider profiles) =>
                profiles.GetAll().Select(InspectionMapper.ToResponse).ToArray())
            .WithName("getInspectionProfiles")
            .WithTags("Inspections")
            .WithSummary("Lists the inspection profiles (product codes) the Web can choose from.")
            .Produces<InspectionProfileResponse[]>();

        api.MapGet("/inspection-limits", (IOptions<VisionEngineOptions> engine, IOptions<InspectionOptions> inspection) =>
            new InspectionLimitsResponse(
                engine.Value.MaxImageBytes,
                inspection.Value.MaxBatchImages,
                inspection.Value.MaxBatchBytes,
                UploadRules.AcceptedFormats))
            .WithName("getInspectionLimits")
            .WithTags("Inspections")
            .WithSummary("Upload limits, so the Web can check files before sending them.")
            .Produces<InspectionLimitsResponse>();

        // Không dùng IFormFile làm tham số nên không kích hoạt kiểm antiforgery của minimal API. DisableAntiforgery
        // ghi rõ ý định: API không có cookie xác thực và chỉ cho phép origin trong Cors:AllowedOrigins, nên không có CSRF để chặn.
        // Tự đọc form để bắt được lỗi quá dung lượng của Kestrel và đổi thành IMAGE_TOO_LARGE.
        api.MapPost("/inspections", InspectAsync)
            .DisableAntiforgery()
            .WithName("createInspection")
            .WithTags("Inspections")
            .WithSummary("Inspects one image with a profile.")
            .WithDescription("Images that cannot be judged (IMAGE_QUALITY, TRAY_NOT_FOUND) return 200 with verdict Retake.")
            .DocumentMultipartBody<InspectionUploadForm>()
            .Produces<InspectionResponse>()
            .ProducesProblemResponses(
                StatusCodes.Status400BadRequest, StatusCodes.Status404NotFound, StatusCodes.Status413PayloadTooLarge,
                StatusCodes.Status422UnprocessableEntity, StatusCodes.Status500InternalServerError,
                StatusCodes.Status502BadGateway, StatusCodes.Status503ServiceUnavailable, StatusCodes.Status504GatewayTimeout);

        return app;
    }

    private static async Task<IResult> InspectAsync(
        HttpContext context,
        InspectionService service,
        IOptions<VisionEngineOptions> engineOptions,
        CancellationToken cancellationToken)
    {
        var maxImageBytes = engineOptions.Value.MaxImageBytes;
        var bodyLimit = maxImageBytes + UploadRules.MultipartOverheadBytes;
        Func<InspectionException> tooLarge = () => InspectionException.ImageTooLarge($"The request is larger than {bodyLimit} bytes.");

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

        var files = form.Files.GetFiles("image");
        if (files.Count != 1)
        {
            throw InspectionException.RequestInvalid("Exactly one file in field 'image' is required.");
        }

        var file = files[0];
        if (UploadRules.Validate(file, maxImageBytes) is { } invalid)
        {
            throw invalid;
        }

        var fileName = UploadRules.FileNameOf(file);
        var contentType = UploadRules.ContentTypeOf(file);
        var correlationId = context.Items[CorrelationIdMiddleware.ItemKey] as string;
        await using var stream = file.OpenReadStream();
        var result = await service.InspectAsync(profileId, stream, fileName, contentType, correlationId, cancellationToken);
        return Results.Ok(InspectionMapper.ToResponse(result, context.TraceIdentifier));
    }
}
