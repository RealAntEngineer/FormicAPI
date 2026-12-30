package com.rae.formicapi.foundation.simulation.nodal;

import com.rae.formicapi.foundation.math.operators.backend.BackendCreator;
import com.rae.formicapi.foundation.math.operators.vectors.RealVector;
import com.rae.formicapi.foundation.math.operators.vectors.WorkingBuffer;
import com.rae.formicapi.foundation.math.solvers.LeastSquare;
import com.rae.formicapi.foundation.simulation.nodal.core.SimulationContext;

/** Solves one assembled domain system on the configured backend. */
final class BackendLinearSolver {

    private BackendLinearSolver() {
    }

    /**
     * @param ctx stamped system
     * @param x   initial guess on entry, solution on exit
     */
    static void solve(SimulationContext ctx, double[] x) {
        int        n  = x.length;
        RealVector b  = vector(n);
        RealVector xv = vector(n);
        for (int i = 0; i < n; i++) {
            b.set(ctx.rhs[i], i);
            xv.set(x[i], i);
        }

        LeastSquare.solve(ctx.matrix.toBackendMatrix(), b, xv,
                SimulationBackendConfig.LINEAR_MAX_ITER,
                SimulationBackendConfig.LINEAR_TOLERANCE,
                new WorkingBuffer<>(2, () -> vector(n)),
                new WorkingBuffer<>(3, () -> vector(n)));

        for (int i = 0; i < n; i++) x[i] = xv.get(i);
    }

    private static RealVector vector(int size) {
        return BackendCreator.createRealVector(size,
                SimulationBackendConfig.DOUBLE_PRECISION,
                SimulationBackendConfig.BACKEND,
                SimulationBackendConfig.executor());
    }
}
