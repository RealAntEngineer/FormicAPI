package com.rae.formicapi.foundation.units;

public enum Energy implements IUnit {
    // Base unit: joules
    JOULES(1),
    CALORIES(1 / 4.184),
    WATT_HOURS(1 / 3600),
    BTU(1 / 1055.056),
    ELECTRONVOLTS(1 / 1.602176634e-19);

    private final double a;

    Energy(double a) {
        this.a = a;
    }

    public double convert(double joules) {
        return joules * a;
    }

}