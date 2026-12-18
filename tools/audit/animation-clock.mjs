// Browser animation timestamps can be repeated. Compare the entire timeline
// with callback arrival, including the callback that ends the last interval.
export function animationClock({ pacing, intervals }) {
    const rows = pacing?.animation;
    if (!rows) return undefined;
    if (!intervals.length || rows.length !== intervals.length + 1) throw Error('Missing animation endpoints');
    const timeline = [], delays = [];
    for (const [i, { callback, timestamp }] of rows.entries()) {
        if (!Number.isFinite(callback) || !Number.isFinite(timestamp)) throw Error('Invalid animation timestamp');
        delays.push(callback - timestamp);
        if (i === 0) continue;
        const span = timestamp - rows[i - 1].timestamp;
        const elapsed = callback - rows[i - 1].callback;
        if (span < 0 || !Number.isFinite(intervals[i - 1]) || Math.abs(elapsed - intervals[i - 1]) > 0.001)
            throw Error('Inconsistent animation clocks');
        timeline.push(span);
    }
    const percentile = (xs, p) => xs.toSorted((a,b) => a-b)[Math.ceil(p * xs.length) - 1];
    const drift = intervals.map((ms,i) => Math.abs(ms - timeline[i]));
    return {
        timelineP95: percentile(timeline, 0.95), timelinePeak: Math.max(...timeline),
        timelineLate: timeline.filter(x => x > 20).length,
        callbackDelayP50: percentile(delays, 0.50), callbackDelayP95: percentile(delays, 0.95),
        intervalDifferenceP95: percentile(drift, 0.95),
    };
}
