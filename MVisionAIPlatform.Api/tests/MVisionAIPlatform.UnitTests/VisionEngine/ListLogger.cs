using Microsoft.Extensions.Logging;

namespace MVisionAIPlatform.UnitTests.VisionEngine;

internal sealed class ListLogger<T> : ILogger<T>
{
    public List<IReadOnlyDictionary<string, object?>> Entries { get; } = [];

    public IDisposable? BeginScope<TState>(TState state)
        where TState : notnull => null;

    public bool IsEnabled(LogLevel logLevel) => true;

    public void Log<TState>(
        LogLevel logLevel, EventId eventId, TState state, Exception? exception, Func<TState, Exception?, string> formatter)
    {
        if (state is IReadOnlyList<KeyValuePair<string, object?>> fields)
        {
            lock (Entries)
            {
                Entries.Add(fields.ToDictionary(f => f.Key, f => f.Value));
            }
        }
    }
}
