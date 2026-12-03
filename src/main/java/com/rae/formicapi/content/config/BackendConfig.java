package com.rae.formicapi.content.config;

import net.createmod.catnip.config.ConfigBase;
import org.lwjgl.system.NonnullDefault;

@NonnullDefault
public class BackendConfig extends ConfigBase  {

    public final ConfigGroup            gpuConfig   = group(1, "gpuConfig");
    public final ConfigEnum<BackendType> backendType = e(BackendType.OPENCL, "backendType");

    public final ConfigGroup            cpuConfig   = group(1, "cpuConfig");
    public final ConfigInt              threadNbr   = i(1, 1, "threadNbr", Comments.threadNbr);

    public final ConfigEnum<DeviceType> deviceType = e(DeviceType.CPU,  "deviceType", Comments.deviceType);


    @Override
    public void onLoad() {
        super.onLoad();
        //PhysicThread.onConfigReload();
    }

    @Override
    public void onReload() {
        super.onReload();
        //PhysicThread.onConfigReload();
    }
    public enum BackendType {
        OPENCL, VULKAN
    }

    public enum DeviceType {
        CPU, GPU
    }

    @Override
    public String getName() {
        return "backend";
    }

    private static class Comments {
        static String deviceType = "On what type of device computation will go";
        static String threadNbr  = "When the backend is cpu, the number of thread in the tread poll (1 change to pure serial)\n Unused if the backend is GPU";

    }
}