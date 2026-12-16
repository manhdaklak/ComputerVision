using Microsoft.AspNetCore.Http.Features;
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
    /// <summary>Phần dư cho phần multipart ngoài ảnh (tên field, boundary, profileId).</summary>
    public const long MultipartOverheadBytes = 1024 * 1024;

    private static readonly string[] AcceptedFormats = ["JPEG", "PNG", "BMP", "TIFF"];
    private static readonly HashSet<string> Extensions = new(StringComparer.OrdinalIgnoreCase) { ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff" };
    private static readonly HashSet<string> ContentTypes = new(StringComparer.OrdinalIgnoreCase) { "image/jpeg", "image/png", "image/bmp", "image/tiff" };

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
                AcceptedFormats));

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
        var bodyLimit = maxImageBytes + MultipartOverheadBytes;

        if (context.Request.ContentLength > bodyLimit)
        {
            throw InspectionException.ImageTooLarge($"The request is larger than {bodyLimit} bytes.");
        }

        var sizeFeature = context.Features.Get<IHttpMaxRequestBodySizeFeature>();
        if (sizeFeature is { IsReadOnly: false })
        {
            sizeFeature.MaxRequestBodySize = bodyLimit;
        }

        var form = await ReadFormAsync(context.Request, bodyLimit, cancellationToken);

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
        var fileName = Path.GetFileName(file.FileName);
        var contentType = file.ContentType.Split(';')[0].Trim();
        if (file.Length == 0)
        {
            throw InspectionException.RequestInvalid("The image is empty.");
        }

        if (!Extensions.Contains(Path.GetExtension(fileName)) || !ContentTypes.Contains(contentType))
        {
            throw InspectionException.RequestInvalid("Unsupported image format. Accepted: JPEG, PNG, BMP, TIFF.");
        }

        if (file.Length > maxImageBytes)
        {
            throw InspectionException.ImageTooLarge($"The image is larger than {maxImageBytes} bytes.");
        }

        var correlationId = context.Items[CorrelationIdMiddleware.ItemKey] as string;
        await using var stream = file.OpenReadStream();
        var result = await service.InspectAsync(profileId, stream, fileName, contentType, correlationId, cancellationToken);
        return Results.Ok(InspectionMapper.ToResponse(result, context.TraceIdentifier));
    }

    private static async Task<IFormCollection> ReadFormAsync(HttpRequest request, long bodyLimit, CancellationToken cancellationToken)
    {
        if (!request.HasFormContentType)
        {
            throw InspectionException.RequestInvalid("Content-Type must be multipart/form-data.");
        }

        try
        {
            return await request.ReadFormAsync(cancellationToken);
        }
        catch (BadHttpRequestException ex) when (ex.StatusCode == StatusCodes.Status413PayloadTooLarge)
        {
            throw InspectionException.ImageTooLarge($"The request is larger than {bodyLimit} bytes.");
        }
        catch (InvalidDataException ex) when (ex.Message.Contains("limit", StringComparison.OrdinalIgnoreCase))
        {
            throw InspectionException.ImageTooLarge($"The request is larger than {bodyLimit} bytes.");
        }
        catch (Exception ex) when (ex is InvalidDataException or BadHttpRequestException or IOException
            && !cancellationToken.IsCancellationRequested)
        {
            throw InspectionException.RequestInvalid("The multipart body is malformed.");
        }
    }
}
