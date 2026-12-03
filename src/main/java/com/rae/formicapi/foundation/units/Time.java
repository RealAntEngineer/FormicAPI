package com.rae.formicapi.foundation.units;

public enum Time implements IUnit {
    // Base unit: seconds
    SECONDS(1),
    MINUTES(1f / 60),
    HOURS(1f / 3600),
    DAYS(1f/ 86400),
    TICKS(20);

    private final double a;

    Time(double a) {
        this.a = a;
    }

    public double convert(double seconds) {
        return seconds * a;
    }


    public String convertWithSymbol(double mainUnitValue, NumberFormatter numFormat) {
        return numFormat.evaluate(convert(mainUnitValue));
    }

}