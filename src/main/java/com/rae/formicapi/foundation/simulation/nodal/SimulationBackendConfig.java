package com.rae.formicapi.foundation.simulation.nodal;

import com.rae.formicapi.foundation.math.operators.backend.BackendCreator;
import com.rae.formicapi.foundation.math.operators.backend.BackendExecutor;
import com.rae.formicapi.foundation.math.operators.backend.BackendType;
import org.jetbrains.annotations.Nullable;

/**
 * Temporary, compile-time configuration of the nodal solver.
 */
public final class SimulationBackendConfig {

    /**
     * Must be a CPU_MULTITHREADED variant for now:
     * <ul>
     *     <li>CPU_SERIAL fails, because the CPU padded matrices require an executor in transposeApply;</li>
     *     <li>CPU_MULTITHREADED_SIMD needs {@code --add-modules jdk.incubator.vector};</li>
     *     <li>GPU backends are untested with this solver.</li>
     * </ul>
     */
    public static final BackendType BACKEND            = BackendType.CPU_MULTITHREADED;
    public static final boolean     DOUBLE_PRECISION   = true;
    public static final int         THREADS            = 4;
    public static final int         LINEAR_MAX_ITER    = 5000;
    /** Absolute bound on the residual norm of each linear solve. */
    public static final double      LINEAR_TOLERANCE   = 1e-3;
    public static final int         COUPLING_MAX_ITER  = 50;
    public static final double      COUPLING_TOLERANCE = 1e-3;

    private SimulationBackendConfig() {
    }

    private static volatile @Nullable BackendExecutor EXECUTOR = null;

    /** The executor shared by all simulations, created on first use. */
    public static synchronized @Nullable BackendExecutor executor() {
        if  (EXECUTOR == null){
            EXECUTOR = BackendCreator.createExecutor(BACKEND, String.valueOf(THREADS));
        }
        return EXECUTOR;
    }
}
