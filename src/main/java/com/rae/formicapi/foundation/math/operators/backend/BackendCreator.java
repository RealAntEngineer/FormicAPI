package com.rae.formicapi.foundation.math.operators.backend;

import com.rae.formicapi.foundation.math.operators.backend.cpu.*;
import com.rae.formicapi.foundation.math.operators.backend.gpu.GpuDoubleVector;
import com.rae.formicapi.foundation.math.operators.backend.gpu.GpuFloatVector;
import com.rae.formicapi.foundation.math.operators.backend.gpu.opencl.OpenCLGpuExecutor;
import com.rae.formicapi.foundation.math.operators.backend.gpu.vulkan.VulkanGpuExecutor;
import com.rae.formicapi.foundation.math.operators.vectors.RealVector;
import org.jetbrains.annotations.Nullable;

/**
 * directly calling for the underlying classes could result in runtime error if the module that we dependent on are not there.
 * This class expose the factories that are need to transform those exception into error that can be catch and that only happens when really needing said class :
 * exemple:
 * we want to use cpu multithreaded on a server with no gpu drivers and no naives for vulkan or OpenCL
 */
public class BackendCreator {


    @Nullable BackendExecutor createExecutor(@Nullable BackendType backendType, String... args) {

        return switch (backendType) {
            case CPU_SERIAL, null -> null;
            case CPU_MULTITHREADED, CPU_MULTITHREADED_SIMD -> {
                //args[0] threads, args[1] parallelThreshold, args[3] calibrate
                CpuExecutor exec = new CpuExecutor(args[0], args[1]);
                //on a condition ?
                CpuExecutor.calibrateThreshold(args[0]);
                yield exec;
            }
            case GPU_OPENCL -> new OpenCLGpuExecutor();
            case GPU_VULKAN -> new VulkanGpuExecutor();
        };

    }

    //how do I choose bwn simd and normal ? since simd is only for cpu and not for gpu  ?
    RealVector createVector(int size, boolean isDouble, @Nullable BackendType backendType, @Nullable BackendExecutor executor) {
        return (RealVector) switch (backendType) {
            //what about making it set the executor ? we are forced to do it anyway for the gpu thanks to our own
            // decisions anyway
            case null -> {
                CpuExecutable vect = isDouble ? new CpuDoubleVector(size) : new CpuFloatVector(size);
                vect.setExecutor(null);
                yield vect;
            }

            case CPU_SERIAL -> {
                CpuExecutable vect = isDouble ? new CpuDoubleVector(size) : new CpuFloatVector(size);
                vect.setExecutor(null);
                yield vect;
            }
            case CPU_MULTITHREADED -> {
                CpuExecutable vect = isDouble ? new CpuDoubleVector(size) : new CpuFloatVector(size);
                vect.setExecutor((CpuExecutor) executor);
                yield vect;
            }
            case CPU_MULTITHREADED_SIMD -> {
                CpuExecutable vect = isDouble ? new CpuSimdDoubleVector(size) : new CpuSimdFloatVector(size);
                vect.setExecutor((CpuExecutor) executor);
                yield vect;
            }

            case GPU_OPENCL ->
                    isDouble ? new GpuDoubleVector((OpenCLGpuExecutor) executor, size) : new GpuFloatVector((OpenCLGpuExecutor) executor, size);
            case GPU_VULKAN ->
                    isDouble ? new GpuDoubleVector((VulkanGpuExecutor) executor, size) : new GpuFloatVector((VulkanGpuExecutor) executor, size);

        };
    }


    enum BackendType {
        CPU_SERIAL,//add the modules that could be missing for them
        CPU_MULTITHREADED,
        CPU_MULTITHREADED_SIMD,
        GPU_OPENCL,
        GPU_VULKAN,
    }
}
