// Spatially aligned temporal probes. The caller owns registration and occlusion masking.
export class TemporalProbe {
    private readonly samples: Float32Array[] = [];
    push(values: Float32Array, eligible?: Uint8Array) {
        const prev = this.samples.at(-1);
        if (!values.length || (eligible && eligible.length !== values.length) || (prev && prev.length !== values.length)) throw new Error('Temporal samples must cover the same pixels');
        let included = 0;
        let sum = 0,
            delta = 0;
        for (let i = 0; i < values.length; i++) {
            if (eligible && !eligible[i]) continue;
            included++;
            sum += values[i];
            if (prev) delta += Math.abs(values[i] - prev[i]);
        }
        if (!Number.isFinite(sum)) throw new Error('Non-finite lighting sample');
        // Report at the last frame in each triplet. No lookahead into the event.
        const reversal = (lag: number) => {
            const a = this.samples.at(-2 * lag),
                b = this.samples.at(-lag);
            if (!a || !b) return 0;
            let difference = 0;
            for (let i = 0; i < values.length; i++) {
                if (eligible && !eligible[i]) continue;
                const x = b[i] - a[i],
                    y = values[i] - b[i];
                if (x * y < 0) difference += Math.min(Math.abs(x), Math.abs(y));
            }
            return difference;
        };
        const norm = Math.max(sum, 1e-8 * Math.max(included, 1));
        const metrics = { mean: sum / Math.max(included, 1), delta: delta / norm, reversal: reversal(1) / norm, reversal4: reversal(4) / norm };
        this.samples.push(values);
        if (this.samples.length > 8) this.samples.shift();
        return metrics;
    }
}
