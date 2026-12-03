package com.rae.formicapi.foundation.math.operators.backend.gpu;

import org.jetbrains.annotations.Nullable;

import java.lang.reflect.InvocationTargetException;

/**
 * Chooses which backend implementation {@code Gpu*Vector}/{@code Gpu*Matrix}
 * classes run against. Set once (typically at startup) via {@link #setAPI};
 * from then on, {@link #createExecutor()} is the only place in the codebase
 * allowed to name a concrete executor class ({@code OpenCLGpuExecutor}
 * today, {@code VulkanGpuExecutor} tomorrow) -- everything else,
 * including every {@code Gpu*Vector}/{@code Gpu*Matrix} constructor, takes
 * and holds the backend-neutral {@link GpuExecutor} interface.
 *
 * <p><b>Optional backends.</b> Each backend lives in an optional module and
 * may be absent at runtime (missing jar, missing LWJGL binding, missing
 * natives). To keep this class loadable regardless, executors are created
 * reflectively by class name and this class holds no compile-time reference
 * to any concrete executor. Use {@link #isAvailable} or
 * {@link #firstAvailable} to find out what can actually be used before
 * calling {@link #setAPI}.
 *
 * <p>Reflection only runs while resolving and constructing the executor.
 * The returned object is a plain {@link GpuExecutor}, so there is no
 * reflection cost on any operation performed through it. This class does
 * not cache executors: callers that want a shared instance should create it
 * once and hold it themselves.
 */
public final class APIChoice {

    private static @Nullable ImplementedAPI MODE = null;

    private APIChoice() {
    }

    /**
     * Chooses the API {@link #createExecutor()} will build against. Must
     * be called once before the first {@link #createExecutor()} call --
     * there's deliberately no default, since silently picking an API for
     * someone isn't this class's call to make.
     *
     * @throws GpuBackendUnavailableException if the module providing the
     *         given API is not present on the classpath
     */
    public static synchronized void setAPI(ImplementedAPI api) {
        if (!api.isAvailable())
            throw new GpuBackendUnavailableException(api);
        MODE = api;
    }

    /**
     * @return the API selected by {@link #setAPI}, or {@code null} if none
     *         has been selected yet
     */
    public static synchronized @Nullable ImplementedAPI currentAPI() {
        return MODE;
    }

    /**
     * Whether the module backing the given API is present on the classpath.
     * This only checks for the presence of the classes; it does not
     * initialize them, load native libraries, or verify that a compatible
     * device exists. Those failures surface from {@link #createExecutor()}.
     * The result is cached after the first call.
     */
    public static boolean isAvailable(ImplementedAPI api) {
        return api.isAvailable();
    }

    /**
     * Returns the first available API, in the order given. Intended for
     * startup selection with a preference order, e.g.
     * {@code firstAvailable(Vulkan, OpenCL)}.
     *
     * @return the first available API, or {@code null} if none of them is
     *         (in which case the caller should fall back to a CPU path)
     */
    public static @Nullable ImplementedAPI firstAvailable(ImplementedAPI... preference) {
        for (ImplementedAPI api : preference)
            if (api.isAvailable()) return api;
        return null;
    }

    /**
     * Creates a new executor for whichever API {@link #setAPI} selected,
     * using that backend's own default-device selection. For OpenCL-
     * specific device selection (a particular {@code cl_device_id} rather
     * than the default), construct {@code OpenCLGpuExecutor} directly --
     * that's an intentional escape hatch, not something this generic
     * factory needs to expose. Doing so requires the OpenCL module to be
     * present, so guard it with {@link #isAvailable}.
     *
     * <p>Each call builds a new executor (context, queue, device handles),
     * which is expensive. Create it once and share it rather than calling
     * this per vector or matrix.
     *
     * @throws IllegalStateException if {@link #setAPI} was never called, or
     *         if the executor's constructor failed for a reason other than
     *         a missing module (e.g. no usable device)
     * @throws GpuBackendUnavailableException if the backend module, or one
     *         of its dependencies, is missing or fails to link
     */
    public static synchronized GpuExecutor createExecutor() {
        if (MODE == null)
            throw new IllegalStateException("No GPU API selected -- call APIChoice.setAPI(...) first");

        try {
            return (GpuExecutor) Class.forName(MODE.executorClass)
                    .getDeclaredConstructor()
                    .newInstance();
        } catch (ClassNotFoundException | NoClassDefFoundError e) {
            throw new GpuBackendUnavailableException(MODE, e);
        } catch (InvocationTargetException e) {
            // The constructor itself threw. A LinkageError (including
            // UnsatisfiedLinkError for missing natives) means the module
            // is incomplete; anything else is a genuine init failure.
            if (e.getCause() instanceof LinkageError le)
                throw new GpuBackendUnavailableException(MODE, le);
            throw new IllegalStateException("Failed to create " + MODE + " executor", e.getCause());
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException("Failed to create " + MODE + " executor", e);
        }
    }

    /**
     * The GPU APIs this library has backends for. A constant being listed
     * here does not mean its backend is usable at runtime; see
     * {@link #isAvailable()}.
     */
    public enum ImplementedAPI {
        OpenCL("org.lwjgl.opencl.CL",
                "com.rae.formicapi.foundation.math.operators.backend.gpu.opencl.OpenCLGpuExecutor"),
        Vulkan("org.lwjgl.vulkan.VK",
                "com.rae.formicapi.foundation.math.operators.backend.gpu.vulkan.VulkanGpuExecutor");

        /** A class from the third-party binding that is absent when the module is. */
        final String probeClass;
        /** Fully qualified name of this API's {@link GpuExecutor} implementation. */
        final String executorClass;
        private volatile @Nullable Boolean available;

        ImplementedAPI(String probeClass, String executorClass) {
            this.probeClass = probeClass;
            this.executorClass = executorClass;
        }

        /**
         * Whether both the third-party binding and this library's executor
         * class are loadable. Classes are looked up without being
         * initialized, so no static initializers or native loading run.
         * The result is cached.
         */
        public boolean isAvailable() {
            Boolean a = available;
            if (a == null) {
                try {
                    ClassLoader cl = APIChoice.class.getClassLoader();
                    Class.forName(probeClass, false, cl);
                    Class.forName(executorClass, false, cl);
                    a = true;
                } catch (ClassNotFoundException | LinkageError e) {
                    a = false;
                }
                available = a;
            }
            return a;
        }
    }

    /**
     * Thrown when a requested GPU backend cannot be used because its module
     * (or one of its dependencies) is missing or fails to link.
     */
    public static final class GpuBackendUnavailableException extends RuntimeException {
        public GpuBackendUnavailableException(ImplementedAPI api) {
            super(api + " backend is unavailable: required module not found on classpath");
        }

        public GpuBackendUnavailableException(ImplementedAPI api, Throwable cause) {
            super(api + " backend is unavailable: required module not found or failed to link", cause);
        }
    }
}