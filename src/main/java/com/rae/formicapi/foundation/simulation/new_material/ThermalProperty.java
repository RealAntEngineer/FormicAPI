package com.rae.formicapi.foundation.simulation.new_material;

public enum ThermalProperty implements MaterialProperty {
    THERMAL_CAPACITY("Thermal capacity", "J/(kg·K)"),
    THERMAL_CONDUCTIVITY("Thermal conductivity", "W/(m·K)"),
    MELTING_POINT("Melting point", "K"),
    BOILING_POINT("Boiling point", "K");

    private final String name;
    private final String unit;

    ThermalProperty(String name, String unit) {
        this.name = name;
        this.unit = unit;
    }

    @Override
    public String getName() { return name; }

    @Override
    public String getUnit() { return unit; }
}