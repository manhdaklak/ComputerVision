namespace MVisionAIPlatform.UnitTests.VisionEngine;

/// <summary>
/// TimeProvider giả để test không phải ngủ thật. Timer có due time bằng <see cref="TimeoutDue"/> là timer timeout
/// của từng lần thử (chỉ nổ khi gọi <see cref="FireTimeoutsNow"/>); mọi timer khác là chờ retry, nổ ngay hoặc bị giữ.
/// </summary>
internal sealed class FakeTimeProvider(TimeSpan timeoutDue) : TimeProvider
{
    private readonly object _lock = new();
    private readonly List<Action> _held = [];
    private readonly List<Action> _timeouts = [];

    public TimeSpan TimeoutDue { get; } = timeoutDue;

    /// <summary>Nổ các timer timeout đang chờ, mô phỏng hết giờ khi request đang treo.</summary>
    public void FireTimeoutsNow()
    {
        Action[] pending;
        lock (_lock)
        {
            pending = [.. _timeouts];
            _timeouts.Clear();
        }

        foreach (var fire in pending)
        {
            fire();
        }
    }

    public bool HoldDelays { get; set; }

    public List<TimeSpan> Delays { get; } = [];

    public int HeldCount
    {
        get
        {
            lock (_lock)
            {
                return _held.Count;
            }
        }
    }

    public void ReleaseHeld()
    {
        Action[] held;
        lock (_lock)
        {
            held = [.. _held];
            _held.Clear();
            HoldDelays = false;
        }

        foreach (var fire in held)
        {
            fire();
        }
    }

    public override ITimer CreateTimer(TimerCallback callback, object? state, TimeSpan dueTime, TimeSpan period)
    {
        void Fire() => ThreadPool.QueueUserWorkItem(_ => callback(state));

        if (dueTime == TimeoutDue)
        {
            lock (_lock)
            {
                _timeouts.Add(Fire);
            }
        }
        else if (dueTime >= TimeSpan.Zero)
        {
            lock (_lock)
            {
                Delays.Add(dueTime);
                if (HoldDelays)
                {
                    _held.Add(Fire);
                }
                else
                {
                    Fire();
                }
            }
        }

        return new NoopTimer();
    }

    private sealed class NoopTimer : ITimer
    {
        public bool Change(TimeSpan dueTime, TimeSpan period) => true;

        public void Dispose()
        {
        }

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }
}
