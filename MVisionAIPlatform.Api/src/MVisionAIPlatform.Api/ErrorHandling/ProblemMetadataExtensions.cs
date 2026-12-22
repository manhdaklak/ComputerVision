using MVisionAIPlatform.ApiModels.Common;

namespace MVisionAIPlatform.Api.ErrorHandling;

internal static class ProblemMetadataExtensions
{
    /// <summary>Khai báo các status lỗi với body <c>application/problem+json</c> dạng <see cref="ProblemResponse"/>.</summary>
    public static RouteHandlerBuilder ProducesProblemResponses(this RouteHandlerBuilder builder, params int[] statusCodes)
    {
        foreach (var status in statusCodes)
        {
            builder.Produces<ProblemResponse>(status, "application/problem+json");
        }

        return builder;
    }
}
