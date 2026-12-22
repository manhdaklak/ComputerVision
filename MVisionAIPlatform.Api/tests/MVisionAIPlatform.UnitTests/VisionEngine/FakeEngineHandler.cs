using System.Net;
using System.Text;
using System.Text.RegularExpressions;

namespace MVisionAIPlatform.UnitTests.VisionEngine;

internal sealed record CapturedPart(string Name, string? FileName, string? ContentType, byte[] Body);

internal sealed record CapturedRequest(
    HttpMethod Method,
    string PathAndQuery,
    IReadOnlyList<string> HeaderNames,
    IReadOnlyDictionary<string, string> Headers,
    long? ContentLength,
    byte[] Body,
    IReadOnlyList<CapturedPart> Parts);

/// <summary>HttpMessageHandler giả: ghi lại request (nội dung đọc ngay vì request bị dispose sau khi gửi) và trả theo hàng đợi.</summary>
internal sealed class FakeEngineHandler : HttpMessageHandler
{
    private readonly Queue<Func<CapturedRequest, CancellationToken, Task<HttpResponseMessage>>> _responders = new();
    private readonly object _lock = new();

    public List<CapturedRequest> Requests { get; } = [];

    public Func<CapturedRequest, CancellationToken, Task<HttpResponseMessage>>? Fallback { get; set; }

    public FakeEngineHandler Enqueue(Func<CapturedRequest, CancellationToken, Task<HttpResponseMessage>> responder)
    {
        _responders.Enqueue(responder);
        return this;
    }

    public FakeEngineHandler Enqueue(HttpResponseMessage response) =>
        Enqueue((_, _) => Task.FromResult(response));

    public FakeEngineHandler EnqueueThrow(Exception exception) =>
        Enqueue((_, _) => throw exception);

    protected override async Task<HttpResponseMessage> SendAsync(
        HttpRequestMessage request, CancellationToken cancellationToken)
    {
        var captured = await CaptureAsync(request, cancellationToken);
        Func<CapturedRequest, CancellationToken, Task<HttpResponseMessage>>? responder;
        lock (_lock)
        {
            Requests.Add(captured);
            responder = _responders.Count > 0 ? _responders.Dequeue() : Fallback;
        }

        return responder is null
            ? throw new InvalidOperationException("Không có response giả nào cho request này.")
            : await responder(captured, cancellationToken);
    }

    public static HttpResponseMessage Json(HttpStatusCode status, string json, string mediaType = "application/json") =>
        new(status) { Content = new StringContent(json, Encoding.UTF8, mediaType) };

    public static HttpResponseMessage Problem(
        int status, string code, string requestId = "engine-req-1", string? detailsJson = null)
    {
        var details = detailsJson is null ? "" : $",\"details\":{detailsJson}";
        return Json(
            (HttpStatusCode)status,
            $$"""{"type":"about:blank","title":"t","status":{{status}},"detail":"d","code":"{{code}}","request_id":"{{requestId}}"{{details}}}""",
            "application/problem+json");
    }

    private static async Task<CapturedRequest> CaptureAsync(HttpRequestMessage request, CancellationToken ct)
    {
        var headers = request.Headers.ToDictionary(h => h.Key, h => string.Join(",", h.Value), StringComparer.OrdinalIgnoreCase);
        long? length = null;
        var body = Array.Empty<byte>();
        IReadOnlyList<CapturedPart> parts = [];
        if (request.Content is not null)
        {
            length = request.Content.Headers.ContentLength;
            body = await request.Content.ReadAsByteArrayAsync(ct);
            var boundary = request.Content.Headers.ContentType?.Parameters
                .FirstOrDefault(p => p.Name == "boundary")?.Value?.Trim('"');
            if (boundary is not null)
            {
                parts = ParseMultipart(body, boundary);
            }
        }

        return new CapturedRequest(
            request.Method,
            request.RequestUri!.PathAndQuery,
            [.. request.Headers.Select(h => h.Key)],
            headers,
            length,
            body,
            parts);
    }

    // Latin1 ánh xạ 1 byte = 1 ký tự nên cắt chuỗi rồi đổi ngược không làm hỏng byte ảnh.
    private static List<CapturedPart> ParseMultipart(byte[] body, string boundary)
    {
        var text = Encoding.Latin1.GetString(body);
        var result = new List<CapturedPart>();
        foreach (var chunk in text.Split("--" + boundary))
        {
            var separator = chunk.IndexOf("\r\n\r\n", StringComparison.Ordinal);
            if (separator < 0)
            {
                continue;
            }

            var headerLines = chunk[..separator].Split("\r\n", StringSplitOptions.RemoveEmptyEntries);
            var content = chunk[(separator + 4)..];
            if (content.EndsWith("\r\n", StringComparison.Ordinal))
            {
                content = content[..^2];
            }

            string? name = null, fileName = null, contentType = null;
            foreach (var line in headerLines)
            {
                if (line.StartsWith("Content-Disposition:", StringComparison.OrdinalIgnoreCase))
                {
                    name = Extract(line, "name");
                    fileName = Extract(line, "filename");
                }
                else if (line.StartsWith("Content-Type:", StringComparison.OrdinalIgnoreCase))
                {
                    contentType = line["Content-Type:".Length..].Trim();
                }
            }

            result.Add(new CapturedPart(name ?? "", fileName, contentType, Encoding.Latin1.GetBytes(content)));
        }

        return result;
    }

    private static string? Extract(string line, string key)
    {
        var match = Regex.Match(line, $"[; ]{key}=\"?([^\";]*)\"?");
        return match.Success ? match.Groups[1].Value : null;
    }
}
