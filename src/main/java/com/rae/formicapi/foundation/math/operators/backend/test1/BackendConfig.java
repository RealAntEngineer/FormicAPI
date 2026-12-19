package com.rae.formicapi.foundation.math.operators.backend.test1;

/**
 * Typed replacement for the old {@code String... args}.
 * Thread/threshold settings are ignored by serial and GPU backends.
 *
 * @param threads           worker threads; {@code <= 0} means "available processors"
 * @param parallelThreshold minimum element count before work is split across threads
 * @param calibrate         measure the threshold at startup instead of using the given one
 */
public record BackendConfig(BackendType type, int threads, int parallelThreshold, boolean calibrate) {

    public static final int DEFAULT_THRESHOLD = 1 << 14;

    public BackendConfig {
        if (type == null) throw new IllegalArgumentException("type must not be null");
        if (threads <= 0) threads = Runtime.getRuntime().availableProcessors();
        if (parallelThreshold < 0) throw new IllegalArgumentException("parallelThreshold < 0");
    }

    public static BackendConfig of(BackendType type) {
        return new BackendConfig(type, 0, DEFAULT_THRESHOLD, false);
    }

    public BackendConfig withThreads(int threads) {
        return new BackendConfig(type, threads, parallelThreshold, calibrate);
    }

    public BackendConfig withThreshold(int parallelThreshold) {
        return new BackendConfig(type, threads, parallelThreshold, false);
    }

    public BackendConfig calibrated() {
        return new BackendConfig(type, threads, parallelThreshold, true);
    }
}