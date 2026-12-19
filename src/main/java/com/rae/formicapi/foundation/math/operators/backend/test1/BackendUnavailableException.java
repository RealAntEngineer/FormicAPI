package com.rae.formicapi.foundation.math.operators.backend.test1;

/**
 * A requested backend cannot be used because its module, a dependency, or
 * its natives are missing or fail to link. Catch this to fall back to
 * another backend.
 */
public final class BackendUnavailableException extends RuntimeException {
    private final BackendType type;

    public BackendUnavailableException(BackendType type) {
        super(type + " backend is unavailable: required module not found on classpath");
        this.type = type;
    }

    public BackendUnavailableException(BackendType type, Throwable cause) {
        super(type + " backend is unavailable: required module not found or failed to link", cause);
        this.type = type;
    }

    public BackendType type() {
        return type;
    }
}