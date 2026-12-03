package com.rae.formicapi.foundation.units;

public enum Temperature implements IUnit {
    KELVIN(1, 0),
    CELSIUS(1, -273.15f),
    FAHRENHEIT(9f / 5, -273.15f * 9f / 5 + 32);

    private final float a;
    private final float b;

    Temperature(float a, float b) {
        this.a = a;
        this.b = b;
    }

    public double convert(double kelvin) {
        return kelvin * a + b;
    }

    public String convertWithSymbol(double mainUnitValue, NumberFormatter numFormat) {
        return numFormat.evaluate(convert(mainUnitValue));
    }
}
