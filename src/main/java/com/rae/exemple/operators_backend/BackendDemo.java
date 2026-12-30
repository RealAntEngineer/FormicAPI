package com.rae.exemple.operators_backend;

import com.rae.formicapi.foundation.math.operators.backend.BackendCreator;
import com.rae.formicapi.foundation.math.operators.backend.BackendExecutor;
import com.rae.formicapi.foundation.math.operators.backend.BackendType;
import com.rae.formicapi.foundation.math.operators.backend.BackendUnavailableException;
import com.rae.formicapi.foundation.math.operators.vectors.BooleanVector;
import com.rae.formicapi.foundation.math.operators.vectors.IntegerVector;
import com.rae.formicapi.foundation.math.operators.vectors.RealVector;


/**
 * Demo of how to pick a backend and build vectors with {@link BackendCreator}.
 * Run it on a machine with and without the optional modules (LWJGL, Vector API)
 * to see the fallback happen.
 */
public final class BackendDemo {

    public static void main(String[] args) throws Exception {

        // 1. What can this machine run?
        for (BackendType t : BackendType.values())
            System.out.println(t + " -> " + (t.isAvailable() ? "available" : "unavailable"));

        // 2. Walk a preference list. A backend can be on the classpath yet still
        //    fail to start (no device, no natives), so creation is tried, not just probed.
        BackendType[] preference = {
                BackendType.GPU_VULKAN, BackendType.GPU_OPENCL,
                BackendType.CPU_MULTITHREADED_SIMD, BackendType.CPU_MULTITHREADED};

        BackendType type = BackendType.CPU_SERIAL;
        BackendExecutor executor = null;
        for (BackendType candidate : preference) {
            if (!candidate.isAvailable()) continue;
            try {
                // Args are only read by the CPU multithreaded backends: threads, threshold, calibrate.
                executor = BackendCreator.createExecutor(candidate, "4", "16384", "false");
                type = candidate;
                break;
            } catch (BackendUnavailableException | IllegalStateException e) {
                System.out.println(candidate + " failed to start: " + e.getMessage());
            }
        }
        System.out.println("\nChosen backend: " + type);

        // 3. Build vectors with the shared executor.
        RealVector reals = BackendCreator.createRealVector(1_000, true, type, executor);
        IntegerVector ints = BackendCreator.createIntVector(1_000, type, executor);
        BooleanVector bools = BackendCreator.createBooleanVector(1_000, type, executor);
        System.out.println(reals.getClass().getSimpleName());
        System.out.println(ints.getClass().getSimpleName());
        System.out.println(bools.getClass().getSimpleName());

        // 4. A null type means "no backend": plain CPU vectors, no executor.
        RealVector plain = BackendCreator.createRealVector(1_000, false, null, null);
        System.out.println("\nNo backend: " + plain.getClass().getSimpleName());

        // 5. The executor is yours to close when you are done.
        if (executor instanceof AutoCloseable c) c.close();
    }
}