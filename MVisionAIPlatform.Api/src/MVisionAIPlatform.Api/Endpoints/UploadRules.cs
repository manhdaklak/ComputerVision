using MVisionAIPlatform.Application.Exceptions;

namespace MVisionAIPlatform.Api.Endpoints;

/// <summary>Quy tắc kiểm file ảnh upload, dùng chung cho endpoint một ảnh và batch.</summary>
public static class UploadRules
{
    /// <summary>Phần dư cho phần multipart ngoài ảnh (tên field, boundary, profileId).</summary>
    public const long MultipartOverheadBytes = 1024 * 1024;

    private const string MultipartBodyLimitMessage = "Multipart body length limit";

    public static readonly string[] AcceptedFormats = ["JPEG", "PNG", "BMP", "TIFF"];

    private static readonly HashSet<string> Extensions = new(StringComparer.OrdinalIgnoreCase) { ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff" };
    private static readonly HashSet<string> ContentTypes = new(StringComparer.OrdinalIgnoreCase) { "image/jpeg", "image/png", "image/bmp", "image/tiff" };

    public static string FileNameOf(IFormFile file) => Path.GetFileName(file.FileName);

    public static string ContentTypeOf(IFormFile file) => file.ContentType.Split(';')[0].Trim();

    /// <returns><c>null</c> khi file hợp lệ.</returns>
    public static InspectionException? Validate(IFormFile file, long maxImageBytes)
    {
        if (file.Length == 0)
        {
            return InspectionException.RequestInvalid("The image is empty.");
        }

        if (!Extensions.Contains(Path.GetExtension(FileNameOf(file))) || !ContentTypes.Contains(ContentTypeOf(file)))
        {
            return InspectionException.RequestInvalid("Unsupported image format. Accepted: JPEG, PNG, BMP, TIFF.");
        }

        return file.Length > maxImageBytes
            ? InspectionException.ImageTooLarge($"The image is larger than {maxImageBytes} bytes.")
            : null;
    }

    /// <summary>Đặt giới hạn body của Kestrel nếu server cho phép (TestServer thì không có feature này).</summary>
    public static void LimitBody(HttpContext context, long bodyLimit)
    {
        var feature = context.Features.Get<Microsoft.AspNetCore.Http.Features.IHttpMaxRequestBodySizeFeature>();
        if (feature is { IsReadOnly: false })
        {
            feature.MaxRequestBodySize = bodyLimit;
        }
    }

    public static async Task<IFormCollection> ReadFormAsync(
        HttpRequest request, Func<InspectionException> tooLarge, CancellationToken cancellationToken)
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
            throw tooLarge();
        }
        catch (InvalidDataException ex) when (ex.Message.StartsWith(MultipartBodyLimitMessage, StringComparison.Ordinal))
        {
            // Framework không có kiểu riêng cho trường hợp này; các giới hạn khác (boundary, header, số field)
            // cũng ném InvalidDataException nhưng là request sai, không phải quá lớn.
            throw tooLarge();
        }
        catch (Exception ex) when (ex is InvalidDataException or BadHttpRequestException or IOException
            && !cancellationToken.IsCancellationRequested)
        {
            throw InspectionException.RequestInvalid("The multipart body is malformed.");
        }
    }
}
