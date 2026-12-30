package com.rae.formicapi.foundation.simulation.new_material;

/**
 * Property that any material should have at least.
 */
public enum GeneralProperty implements MaterialProperty {
    DENSITY("Density", "kg/m³");

    private final String name;
    private final String unit;

    GeneralProperty(String name, String unit) {
        this.name = name;
        this.unit = unit;
    }

    @Override
    public String getName() { return name; }

    @Override
    public String getUnit() { return unit; }
}