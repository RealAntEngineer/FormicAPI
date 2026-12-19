package com.rae.formicapi.foundation.math.operators.backend.test1;

import org.jetbrains.annotations.Nullable;

/**
 * Every compute backend the library knows about. Listing a constant does not
 * mean it is usable at runtime: check {@link #isAvailable()}.
 *
 * <p>Availability only checks that the required classes are <i>loadable</i>
 * (without initializing them), so no static initializer or native loading
 * runs. Missing natives / no device still surface at creation time.
 *
 * <p>This enum must never reference a concrete executor or optional-module
 * class at compile time -- only by name.
 */
public enum BackendType {
    CPU_SERIAL(false),
    CPU_MULTITHREADED(false),
    /** Needs the incubating Vector API (--add-modules jdk.incubator.vector). */
    CPU_MULTITHREADED_SIMD(false, null, "jdk.incubator.vector.Vector"),
    GPU_OPENCL(true,
            "com.rae.formicapi.foundation.math.operators.backend.gpu.opencl.OpenCLGpuExecutor",
            "org.lwjgl.opencl.CL"),
    GPU_VULKAN(true,
            "com.rae.formicapi.foundation.math.operators.backend.gpu.vulkan.VulkanGpuExecutor",
            "org.lwjgl.vulkan.VK");

    private final boolean gpu;
    private final @Nullable String executorClass;
    private final String[] probeClasses;
    private volatile @Nullable Boolean available;

    BackendType(boolean gpu, @Nullable String executorClass, String... probeClasses) {
        this.gpu = gpu;
        this.executorClass = executorClass;
        this.probeClasses = probeClasses;
    }

    BackendType(boolean gpu) {
        this(gpu, null);
    }

    public boolean isGpu() {
        return gpu;
    }

    public boolean isCpu() {
        return !gpu;
    }

    /** Fully qualified executor class for GPU backends, {@code null} otherwise. */
    @Nullable String executorClassName() {
        return executorClass;
    }

    /** Whether every class this backend needs can be loaded. Cached. */
    public boolean isAvailable() {
        Boolean a = available;
        if (a == null) {
            a = probe();
            available = a;
        }
        return a;
    }

    private boolean probe() {
        ClassLoader cl = BackendType.class.getClassLoader();
        try {
            for (String c : probeClasses) Class.forName(c, false, cl);
            if (executorClass != null) Class.forName(executorClass, false, cl);
            return true;
        } catch (ClassNotFoundException | LinkageError e) {
            return false;
        }
    }

    void requireAvailable() {
        if (!isAvailable()) throw new BackendUnavailableException(this);
    }

    /**
     * First available backend in the given order, or {@link #CPU_SERIAL}
     * (always available) if none is. E.g. {@code firstAvailable(GPU_VULKAN, GPU_OPENCL, CPU_MULTITHREADED_SIMD)}.
     */
    public static BackendType firstAvailable(BackendType... preference) {
        for (BackendType t : preference)
            if (t.isAvailable()) return t;
        return CPU_SERIAL;
    }
}