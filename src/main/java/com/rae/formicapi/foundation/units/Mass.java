
package com.rae.formicapi.foundation.units;

public enum Mass implements IUnit {
    // Base unit: kilograms; GRAMS is converted from it so the prefix handler yields kg, mg, ...
    GRAMS(1000),
    TONNES(1e-3),
    POUNDS(1 / 0.45359237),
    OUNCES(1 / 0.028349523125);

    private final double a;

    Mass(double a) {
        this.a = a;
    }

    public double convert(double kilograms) {
        return kilograms * a;
    }

}