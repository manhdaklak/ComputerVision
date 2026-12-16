using Microsoft.Extensions.Options;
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
            profiles.GetAll().Select(InspectionMapper.ToResponse).ToArray());

        api.MapGet("/inspection-limits", (IOptions<VisionEngineOptions> engine, IOptions<InspectionOptions> inspection) =>
            new InspectionLimitsResponse(
                engine.Value.MaxImageBytes,
                inspection.Value.MaxBatchImages,
                inspection.Value.MaxBatchBytes,
                UploadRules.AcceptedFormats));

        // Không dùng IFormFile làm tham số nên không kích hoạt kiểm antiforgery của minimal API. DisableAntiforgery
        // ghi rõ ý định: API không có cookie xác thực và chỉ cho phép origin trong Cors:AllowedOrigins, nên không có CSRF để chặn.
        // Tự đọc form để bắt được lỗi quá dung lượng của Kestrel và đổi thành IMAGE_TOO_LARGE.
        api.MapPost("/inspections", InspectAsync).DisableAntiforgery();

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
