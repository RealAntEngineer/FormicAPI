package com.rae.formicapi.foundation.simulation.new_material;

import java.util.Map;

/**
 * Common gases at atmospheric pressure (101 325 Pa), treated as ideal gases.
 * Data is referenced to 300 K and extrapolated with simple laws, good to roughly 250-1500 K.
 */
public enum GasMaterial implements Material {
    //            family                          M (kg/mol) cp300  dcp/dT  k300     k exponent
    AIR(           ChemicalFamily.OXIDIZING_GAS, 0.028964, 1005.0, 0.195, 0.0263, 0.80),
    NITROGEN(      ChemicalFamily.INERT_GAS,     0.028014, 1040.0, 0.180, 0.0259, 0.80),
    OXYGEN(        ChemicalFamily.OXIDIZING_GAS, 0.031999,  919.0, 0.245, 0.0266, 0.85),
    CARBON_DIOXIDE(ChemicalFamily.OXIDIZING_GAS, 0.044010,  846.0, 0.550, 0.0166, 1.20),
    HYDROGEN(      ChemicalFamily.REDUCING_GAS,  0.002016, 14300.0, 0.960, 0.1860, 0.75),
    ARGON(         ChemicalFamily.INERT_GAS,     0.039948,  520.0, 0.000, 0.0177, 0.74);

    private static final double PRESSURE = 101_325.0;   // Pa
    private static final double GAS_CONSTANT = 8.314462618; // J/(mol·K)
    private static final double T_REF = 300.0;          // K

    private final ChemicalFamily family;
    private final Map<MaterialProperty, TemperatureFunction> properties;

    GasMaterial(ChemicalFamily family, double molarMass,
                double cpRef, double cpSlope, double kRef, double kExponent) {
        this.family = family;
        this.properties = Map.of(
            GeneralProperty.DENSITY,
                t -> PRESSURE * molarMass / (GAS_CONSTANT * t),
            ThermalProperty.THERMAL_CAPACITY,
                t -> cpRef + cpSlope * (t - T_REF),
            ThermalProperty.THERMAL_CONDUCTIVITY,
                t -> kRef * Math.pow(t / T_REF, kExponent)
        );
    }

    /** Chemical family this gas belongs to, to look up a solid's resistance against it. */
    public ChemicalFamily getFamily() {
        return family;
    }

    @Override
    public String getName() {
        return name();
    }

    @Override
    public MaterialType getType() {
        return MaterialType.GAS;
    }

    @Override
    public TemperatureFunction getFunction(MaterialProperty property) {
        return properties.get(property);
    }
}