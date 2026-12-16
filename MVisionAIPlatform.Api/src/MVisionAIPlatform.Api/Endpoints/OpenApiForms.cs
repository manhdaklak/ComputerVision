using Microsoft.AspNetCore.OpenApi;
using Microsoft.OpenApi;

namespace MVisionAIPlatform.Api.Endpoints;

internal static class OpenApiForms
{
    /// <summary>
    /// Ghi body multipart vào OpenAPI mà không dùng <c>Accepts</c>: metadata đó khiến routing trả 415 trước khi endpoint
    /// chạy, trong khi API này muốn trả 400 <c>REQUEST_INVALID</c> dạng ProblemDetails cho body sai kiểu.
    /// </summary>
    public static RouteHandlerBuilder DocumentMultipartBody<TForm>(this RouteHandlerBuilder builder) =>
        builder.AddOpenApiOperationTransformer(async (operation, context, cancellationToken) =>
        {
            var schema = await context.GetOrCreateSchemaAsync(typeof(TForm), parameterDescription: null, cancellationToken);
            operation.RequestBody = new OpenApiRequestBody
            {
                Required = true,
                Content = new Dictionary<string, OpenApiMediaType> { ["multipart/form-data"] = new() { Schema = schema } },
            };
        });
}
