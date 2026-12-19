package com.rae.formicapi.foundation.math.operators.backend.test1;

import com.rae.formicapi.foundation.math.operators.backend.cpu.*;
import com.rae.formicapi.foundation.math.operators.backend.gpu.GpuDoubleVector;
import com.rae.formicapi.foundation.math.operators.backend.gpu.GpuExecutor;
import com.rae.formicapi.foundation.math.operators.backend.gpu.GpuFloatVector;
import com.rae.formicapi.foundation.math.operators.vectors.RealVector;
import org.jetbrains.annotations.Nullable;

import java.lang.reflect.InvocationTargetException;

/**
 * One selected backend plus the executor it needs, and the factories that
 * build vectors against it. Replaces the global {@code APIChoice.setAPI}
 * state: create one instance at startup, share it, close it at shutdown.
 *
 * <p><b>Optional modules.</b> This class must stay loadable when LWJGL,
 * the Vector API, etc. are absent. Therefore:
 * <ul>
 *   <li>GPU executors are created reflectively by name (never imported);</li>
 *   <li>SIMD classes are touched only inside {@link SimdVectors}, a nested
 *       holder that the JVM loads lazily, after the availability check;</li>
 *   <li>{@code Gpu*Vector} only depend on the neutral {@link GpuExecutor}
 *       interface, so no cast to a concrete executor is needed.</li>
 * </ul>
 * Never import {@code OpenCLGpuExecutor}/{@code VulkanGpuExecutor} here.
 */
public final class BackendCreator implements AutoCloseable {

    private final BackendType type;
    private final @Nullable BackendExecutor executor;

    private BackendCreator(BackendType type, @Nullable BackendExecutor executor) {
        this.type = type;
        this.executor = executor;
    }

    // ---------------------------------------------------------------- creation

    public static BackendCreator create(BackendType type) {
        return create(BackendConfig.of(type));
    }

    /**
     * @throws BackendUnavailableException if a needed module/native is missing
     * @throws IllegalStateException       if the backend is present but failed to
     *                                     initialise (e.g. no usable device)
     */
    public static BackendCreator create(BackendConfig cfg) {
        BackendType type = cfg.type();
        type.requireAvailable();

        BackendExecutor exec = switch (type) {
            case CPU_SERIAL -> null;
            case CPU_MULTITHREADED, CPU_MULTITHREADED_SIMD -> createCpuExecutor(cfg);
            case GPU_OPENCL, GPU_VULKAN -> createGpuExecutor(type);
        };
        return new BackendCreator(type, exec);
    }

    private static CpuExecutor createCpuExecutor(BackendConfig cfg) {
        int threshold = cfg.parallelThreshold();
        if (cfg.calibrate()) {
            // TODO: adapt to your real signature; assumed to return the measured threshold.
            threshold = CpuExecutor.calibrateThreshold(cfg.threads());
        }
        return new CpuExecutor(cfg.threads(), threshold);
    }

    private static GpuExecutor createGpuExecutor(BackendType type) {
        String className = type.executorClassName();
        try {
            return (GpuExecutor) Class.forName(className)
                    .getDeclaredConstructor()
                    .newInstance();
        } catch (ClassNotFoundException | NoClassDefFoundError e) {
            throw new BackendUnavailableException(type, e);
        } catch (InvocationTargetException e) {
            // Constructor threw: a LinkageError (incl. UnsatisfiedLinkError for
            // missing natives) means the module is incomplete; anything else
            // is a genuine init failure.
            if (e.getCause() instanceof LinkageError le)
                throw new BackendUnavailableException(type, le);
            throw new IllegalStateException("Failed to create " + type + " executor", e.getCause());
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException("Failed to create " + type + " executor", e);
        }
    }

    // ------------------------------------------------------------------ access

    public BackendType type() {
        return type;
    }

    /** {@code null} for {@link BackendType#CPU_SERIAL}. */
    public @Nullable BackendExecutor executor() {
        return executor;
    }

    // ----------------------------------------------------------------- vectors

    public RealVector createVector(int size, boolean isDouble) {
        return switch (type) {
            case CPU_SERIAL, CPU_MULTITHREADED -> cpu(
                    isDouble ? new CpuDoubleVector(size) : new CpuFloatVector(size));
            case CPU_MULTITHREADED_SIMD -> cpu(SimdVectors.create(size, isDouble));
            case GPU_OPENCL, GPU_VULKAN -> {
                GpuExecutor gpu = (GpuExecutor) executor;
                yield isDouble ? new GpuDoubleVector(gpu, size) : new GpuFloatVector(gpu, size);
            }
        };
    }

    public RealVector createDoubleVector(int size) {
        return createVector(size, true);
    }

    public RealVector createFloatVector(int size) {
        return createVector(size, false);
    }

    /** Serial gets a {@code null} executor; multithreaded variants get the shared one. */
    private RealVector cpu(CpuExecutable vect) {
        vect.setExecutor((CpuExecutor) executor);
        return (RealVector) vect;
    }

    /** Lazy holder: only loaded (and so only links jdk.incubator.vector) when SIMD is used. */
    private static final class SimdVectors {
        static CpuExecutable create(int size, boolean isDouble) {
            return isDouble ? new CpuSimdDoubleVector(size) : new CpuSimdFloatVector(size);
        }
    }

    // ---------------------------------------------------------------- lifecycle

    /** Releases the executor (threads, GPU context/queue) if it holds any resources. */
    @Override
    public void close() {
        if (executor instanceof AutoCloseable c) {
            try {
                c.close();
            } catch (Exception e) {
                throw new IllegalStateException("Failed to close " + type + " executor", e);
            }
        }
    }
}