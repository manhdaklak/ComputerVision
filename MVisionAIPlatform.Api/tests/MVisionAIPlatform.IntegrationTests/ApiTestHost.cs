using System.Net.Http.Headers;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Logging;
using MVisionAIPlatform.Application.Abstractions;

namespace MVisionAIPlatform.IntegrationTests;

/// <summary>Dựng API với engine giả và vài cấu hình ghi đè; mỗi test tự dispose.</summary>
public sealed class ApiTestHost : IDisposable
{
    private readonly WebApplicationFactory<Program> _factory;

    public ApiTestHost(
        Dictionary<string, string?>? settings = null, string environment = "Development", FakeVisionEngine? engine = null)
    {
        Engine = engine ?? new FakeVisionEngine();
        _factory = new WebApplicationFactory<Program>().WithWebHostBuilder(builder =>
        {
            builder.UseEnvironment(environment);
            foreach (var (key, value) in settings ?? [])
            {
                builder.UseSetting(key, value);
            }

            builder.ConfigureLogging(logging => logging.AddProvider(new CaptureLoggerProvider(Logs)));
            builder.ConfigureTestServices(services =>
            {
                services.RemoveAll<IVisionEngine>();
                services.AddSingleton<IVisionEngine>(Engine);
            });
        });
    }

    public FakeVisionEngine Engine { get; }

    public CaptureLoggerProvider.Entries Logs { get; } = new();

    public HttpClient CreateClient() => _factory.CreateClient();

    public void Dispose() => _factory.Dispose();

    public static MultipartFormDataContent Form(
        string? profileId = "tray-screw-a",
        byte[]? image = null,
        string? fileName = "tray.png",
        string contentType = "image/png",
        string imageField = "image")
    {
        var form = new MultipartFormDataContent();
        if (profileId is not null)
        {
            form.Add(new StringContent(profileId), "profileId");
        }

        if (fileName is not null)
        {
            var file = new ByteArrayContent(image ?? [1, 2, 3, 4, 5]);
            file.Headers.ContentType = MediaTypeHeaderValue.Parse(contentType);
            form.Add(file, imageField, fileName);
        }

        return form;
    }
}

public sealed record LogEntry(string Category, LogLevel Level, string Message);

public sealed class CaptureLoggerProvider(CaptureLoggerProvider.Entries sink) : ILoggerProvider
{
    public sealed class Entries
    {
        private readonly List<LogEntry> _items = [];

        public IReadOnlyList<LogEntry> Snapshot()
        {
            lock (_items)
            {
                return [.. _items];
            }
        }

        internal void Add(LogEntry entry)
        {
            lock (_items)
            {
                _items.Add(entry);
            }
        }
    }

    public ILogger CreateLogger(string categoryName) => new CaptureLogger(categoryName, sink);

    public void Dispose()
    {
    }

    private sealed class CaptureLogger(string category, Entries sink) : ILogger
    {
        public IDisposable? BeginScope<TState>(TState state)
            where TState : notnull => null;

        public bool IsEnabled(LogLevel logLevel) => true;

        public void Log<TState>(
            LogLevel logLevel, EventId eventId, TState state, Exception? exception, Func<TState, Exception?, string> formatter) =>
            sink.Add(new LogEntry(category, logLevel, formatter(state, exception)));
    }
}
