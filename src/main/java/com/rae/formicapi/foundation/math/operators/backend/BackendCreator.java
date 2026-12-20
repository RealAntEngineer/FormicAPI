package com.rae.formicapi.foundation.math.operators.backend;

import com.rae.formicapi.foundation.math.operators.backend.cpu.*;
import com.rae.formicapi.foundation.math.operators.backend.gpu.GpuBooleanVector;
import com.rae.formicapi.foundation.math.operators.backend.gpu.GpuDoubleVector;
import com.rae.formicapi.foundation.math.operators.backend.gpu.GpuExecutor;
import com.rae.formicapi.foundation.math.operators.backend.gpu.GpuFloatVector;
import com.rae.formicapi.foundation.math.operators.backend.gpu.GpuIntegerVector;
import com.rae.formicapi.foundation.math.operators.backend.gpu.opencl.OpenCLGpuExecutor;
import com.rae.formicapi.foundation.math.operators.backend.gpu.vulkan.VulkanGpuExecutor;
import com.rae.formicapi.foundation.math.operators.linear.MutableMatrix;
import com.rae.formicapi.foundation.math.operators.linear.PaddedCSRMatrixD;
import com.rae.formicapi.foundation.math.operators.linear.PaddedCSRMatrixF;
import com.rae.formicapi.foundation.math.operators.vectors.BooleanVector;
import com.rae.formicapi.foundation.math.operators.vectors.IntegerVector;
import com.rae.formicapi.foundation.math.operators.vectors.RealVector;
import org.jetbrains.annotations.Nullable;
import org.spongepowered.asm.mixin.injection.invoke.arg.ArgumentCountException;

import java.lang.reflect.InvocationTargetException;

/**
 * Stateless factories for backend executors and vectors. This class holds no
 * executor: {@link #createExecutor} hands one to the caller, who owns it
 * (shares it, closes it) and passes it back into the {@code create*Vector}
 * methods.
 *
 * <p><b>Null backend type.</b> A {@code null} {@link BackendType} means "no
 * backend chosen": {@link #createExecutor} returns {@code null}, and every
 * {@code create*Vector} method returns a plain CPU vector that was never given
 * an executor (same behavior as {@link BackendType#CPU_SERIAL}). In that case
 * the {@code executor} argument is ignored and may be {@code null}.
 *
 * <p><b>Optional modules.</b> The imports of optional classes are compile-time
 * only. At runtime this class must stay loadable when LWJGL, the Vector API,
 * etc. are absent, so every use of an optional class that needs them is
 * isolated in a nested holder ({@link SimdVectors}, {@link OpenClVectors},
 * {@link VulkanVectors}), which the JVM loads only when its case runs, after
 * the availability check. GPU executors themselves are created reflectively
 * by name.
 */
public final class BackendCreator {

    private BackendCreator() {
    }

    // ---------------------------------------------------------------- executor

    /**
     * Creates a new executor. Each call is expensive (threads, GPU context),
     * so create it once and share it.
     *
     * @param type the backend, or {@code null} for none (returns {@code null}, like serial)
     * @param args CPU multithreaded backends only, positional:
     *             {@code args[0]} threads (required, at least 1),
     *             {@code args[1]} parallel threshold (optional, executor default if absent),
     *             {@code args[2]} calibrate, {@code "true"}/{@code "false"} (optional, default false;
     *             when true the measured threshold replaces {@code args[1]}).
     *             Ignored by serial and GPU backends.
     * @return the executor, or {@code null} if {@code type} is {@code null} or {@link BackendType#CPU_SERIAL}
     * @throws BackendUnavailableException if a needed module/native is missing
     * @throws ArgumentCountException      if a CPU backend gets no thread count
     * @throws IllegalArgumentException    if an argument cannot be parsed or is out of range
     * @throws IllegalStateException       if the backend is present but failed to
     *                                     initialize (e.g. no usable device)
     */
    public static @Nullable BackendExecutor createExecutor(@Nullable BackendType type, String... args) {
        if (type == null) return null;
        type.requireAvailable();

        return switch (type) {
            case CPU_SERIAL -> null;
            case CPU_MULTITHREADED, CPU_MULTITHREADED_SIMD -> createCpuExecutor(args);
            case GPU_OPENCL, GPU_VULKAN -> createGpuExecutor(type);
        };
    }

    private static CpuExecutor createCpuExecutor(String[] args) {
        int threads;

        if (args == null || args.length < 1)
            throw new ArgumentCountException(0, 1, "For a cpu backend please give at least the number of threads");
        try {
            threads = Integer.parseInt(args[0].trim());
        } catch (NumberFormatException | NullPointerException e) {
            throw new IllegalArgumentException("Invalid thread argument" + " (args[" + 0 + "]): '" + args[0] + "'", e);
        }
        if (threads <= 0)
            throw new IllegalArgumentException("Number of threads need to be at least 1");

        if (args.length == 1)
            return new CpuExecutor(threads);

        boolean calibrate = args.length > 2 && args[2] != null && Boolean.parseBoolean(args[2].trim());
        int threshold;
        if (calibrate) {
            threshold = CpuExecutor.calibrateThreshold(threads);
        } else {
            try {
                threshold = Integer.parseInt(args[1].trim());
            } catch (NumberFormatException | NullPointerException e) {
                throw new IllegalArgumentException("Invalid threshold argument" + " (args[" + 1 + "]): '" + args[1] + "'", e);
            }
            if (threshold < 0)
                throw new IllegalArgumentException("Parallel threshold cannot be negative");
        }
        return new CpuExecutor(threads, threshold);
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
            // Constructor threw a LinkageError (incl. UnsatisfiedLinkError for
            // missing natives) means the module is incomplete; anything else
            // is a genuine init failure.
            if (e.getCause() instanceof LinkageError le)
                throw new BackendUnavailableException(type, le);
            throw new IllegalStateException("Failed to create " + type + " executor", e.getCause());
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException("Failed to create " + type + " executor", e);
        }
    }

    // ----------------------------------------------------------------- vectors

    /**
     * Creates a vector of the given backend, bound to {@code executor}.
     *
     * @param type     the backend, or {@code null} for a plain CPU vector with no executor
     * @param executor the one returned by {@link #createExecutor} for the same
     *                 {@code type}; ignored (may be {@code null}) when {@code type} is
     *                 {@code null} or {@link BackendType#CPU_SERIAL}
     * @throws IllegalArgumentException if the executor is missing or of the wrong kind for the type
     */
    public static RealVector createRealVector(int size, boolean isDouble, @Nullable BackendType type,
                                              @Nullable BackendExecutor executor) {
        if (type == null)
            return isDouble ? new CpuDoubleVector(size) : new CpuFloatVector(size);

        type.requireAvailable();

        return switch (type) {
            case CPU_SERIAL -> {
                CpuExecutable vect = isDouble ? new CpuDoubleVector(size) : new CpuFloatVector(size);
                vect.setExecutor(null);
                yield (RealVector) vect;
            }
            case CPU_MULTITHREADED -> {
                CpuExecutable vect = isDouble ? new CpuDoubleVector(size) : new CpuFloatVector(size);
                vect.setExecutor(cpuExecutor(type, executor));
                yield (RealVector) vect;
            }
            case CPU_MULTITHREADED_SIMD -> {
                CpuExecutable vect = SimdVectors.create(size, isDouble);
                vect.setExecutor(cpuExecutor(type, executor));
                yield (RealVector) vect;
            }
            //can actually be directly sent to the gpu, it just means that the type is ignored if there is a missmatch.
            // just need to check if there is a
            case GPU_OPENCL -> OpenClVectors.create(size, isDouble, executor);
            case GPU_VULKAN -> VulkanVectors.create(size, isDouble, executor);
        };
    }

    /** Same contract as {@link #createRealVector}; a {@code null} type gives a plain CPU vector. */
    public static MutableMatrix createMatrix(int row, int cols, int nnz, boolean isDouble, @Nullable BackendType type,
                                             @Nullable BackendExecutor executor) {

        if (type == null)
            return isDouble ? new PaddedCSRMatrixD(row, cols, nnz) : new PaddedCSRMatrixF(row, cols, nnz);

        type.requireAvailable();

        return (MutableMatrix) switch (type) {
            case CPU_SERIAL -> {
                CpuExecutable vect = isDouble ? new CpuPaddedCSRMatrixD(row, cols, nnz) : new CpuPaddedCSRMatrixF(row, cols, nnz);
                vect.setExecutor(null);
                yield vect;
            }
            case CPU_MULTITHREADED -> {
                CpuExecutable vect = isDouble ? new CpuPaddedCSRMatrixD(row, cols, nnz) : new CpuPaddedCSRMatrixF(row, cols, nnz);
                vect.setExecutor(cpuExecutor(type, executor));
                yield vect;
            }
            case CPU_MULTITHREADED_SIMD -> {
                CpuExecutable vect = isDouble ? new CpuSimdPaddedCSRMatrixD(row, cols, nnz) : new CpuSimdPaddedCSRMatrixF(row, cols, nnz);
                vect.setExecutor(cpuExecutor(type, executor));
                yield vect;
            }
            //can actually be directly sent to the gpu, it just means that the type is ignored if there is a missmatch.
            // just need to check if there is a
            case GPU_OPENCL -> OpenClVectors.create(size, isDouble, executor);
            case GPU_VULKAN -> VulkanVectors.create(size, isDouble, executor);
        };
    }

    /** Same contract as {@link #createRealVector}; a {@code null} type gives a plain CPU vector. */
    public static IntegerVector createIntVector(int size, @Nullable BackendType type,
                                                @Nullable BackendExecutor executor) {

        if (type == null)
            return new CpuIntegerVector(size);

        type.requireAvailable();

        return switch (type) {
            case CPU_SERIAL -> {
                CpuExecutable vect = new CpuIntegerVector(size);
                vect.setExecutor(null);
                yield (IntegerVector) vect;

            }
            case CPU_MULTITHREADED -> {
                CpuExecutable vect = new CpuIntegerVector(size);
                vect.setExecutor(cpuExecutor(type, executor));
                yield (IntegerVector) vect;

            }
            case CPU_MULTITHREADED_SIMD -> {
                CpuExecutable vect = new CpuIntegerVector(size);
                vect.setExecutor(cpuExecutor(type, executor));
                yield (IntegerVector) vect;
            }
            case GPU_OPENCL, GPU_VULKAN -> {
                GpuExecutor gpu = gpuExecutor(type, executor);
                yield new GpuIntegerVector(gpu, size);
            }
        };
    }

    /** Same contract as {@link #createRealVector}; a {@code null} type gives a plain CPU vector. */
    public static BooleanVector createBooleanVector(int size, @Nullable BackendType type,
                                                    @Nullable BackendExecutor executor) {

        if (type == null)
            return new CpuBooleanVector(size);

        type.requireAvailable();

        return switch (type) {
            case CPU_SERIAL -> {
                CpuExecutable vect = new CpuBooleanVector(size);
                vect.setExecutor(null);
                yield (BooleanVector) vect;
            }
            case CPU_MULTITHREADED -> {
                CpuExecutable vect = new CpuBooleanVector(size);
                vect.setExecutor(cpuExecutor(type, executor));
                yield (BooleanVector) vect;
            }
            case CPU_MULTITHREADED_SIMD -> {
                CpuExecutable vect = new CpuBooleanVector(size);
                vect.setExecutor(cpuExecutor(type, executor));
                yield (BooleanVector) vect;
            }
            case GPU_OPENCL -> new GpuBooleanVector(gpuExecutor(type, executor), size);
            case GPU_VULKAN -> new GpuBooleanVector(gpuExecutor(type, executor), size);
        };
    }

    private static CpuExecutor cpuExecutor(BackendType type, @Nullable BackendExecutor executor) {
        if (!(executor instanceof CpuExecutor cpu))
            throw new IllegalArgumentException(type + " needs a CpuExecutor, got " + executor);
        return cpu;
    }

    private static GpuExecutor gpuExecutor(BackendType type, @Nullable BackendExecutor executor) {
        if (!(executor instanceof GpuExecutor gpu))
            throw new IllegalArgumentException(type + " needs a GpuExecutor, got " + executor);
        return gpu;
    }

    /** Lazy holder: only loaded (and so only links jdk.incubator.vector) when SIMD is used. */
    private static final class SimdVectors {
        static CpuExecutable create(int size, boolean isDouble) {
            return isDouble ? new CpuSimdDoubleVector(size) : new CpuSimdFloatVector(size);
        }
    }

    /** Lazy holder: only loaded (and so only links jocl OpenCL) when GPU_OPENCL is used. */
    private static final class OpenClVectors {
        static RealVector create(int size, boolean isDouble, @Nullable BackendExecutor executor) {
            if (!(executor instanceof OpenCLGpuExecutor cl))
                throw new IllegalArgumentException(BackendType.GPU_OPENCL + " needs an OpenCLGpuExecutor, got " + executor);
            return isDouble ? new GpuDoubleVector(cl, size) : new GpuFloatVector(cl, size);
        }
    }

    /** Lazy holder: only loaded (and so only links LWJGL Vulkan) when GPU_VULKAN is used. */
    private static final class VulkanVectors {
        static RealVector create(int size, boolean isDouble, @Nullable BackendExecutor executor) {
            if (!(executor instanceof VulkanGpuExecutor vk))
                throw new IllegalArgumentException(BackendType.GPU_VULKAN + " needs a VulkanGpuExecutor, got " + executor);
            return isDouble ? new GpuDoubleVector(vk, size) : new GpuFloatVector(vk, size);
        }
    }
}