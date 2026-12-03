package com.rae.formicapi.foundation.simulation.new_material;

public enum MechanicalProperty implements MaterialProperty {
    YOUNG_MODULUS("Young's modulus", "Pa"),
    SHEAR_MODULUS("Shear modulus", "Pa"),
    POISSON_RATIO("Poisson's ratio", ""),
    YIELD_STRENGTH("Yield strength", "Pa"),
    ULTIMATE_STRENGTH("Ultimate tensile strength", "Pa");

    private final String name;
    private final String unit;

    MechanicalProperty(String name, String unit) {
        this.name = name;
        this.unit = unit;
    }

    @Override
    public String getName() { return name; }

    @Override
    public String getUnit() { return unit; }
}