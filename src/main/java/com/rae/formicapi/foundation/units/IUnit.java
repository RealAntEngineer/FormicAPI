
package com.rae.formicapi.foundation.units;

import java.util.Collections;
import java.util.Map;
import java.util.NavigableMap;
import java.util.TreeMap;

/**
 * Interface template for enums representing units.
 */
public interface IUnit {

    NavigableMap<Double, String> MULTIPLE_SYMBOLS = createMultiples();

    private static NavigableMap<Double, String> createMultiples() {
        TreeMap<Double, String> map = new TreeMap<>();

        map.put(1e30, "Q");
        map.put(1e27, "R");
        map.put(1e24, "Y");
        map.put(1e21, "Z");
        map.put(1e18, "E");
        map.put(1e15, "P");
        map.put(1e12, "T");
        map.put(1e9, "G");
        map.put(1e6, "M");
        map.put(1e3, "k");
        map.put(1.0, "");
        map.put(1e-3, "m");
        map.put(1e-6, "µ");
        map.put(1e-9, "n");
        map.put(1e-12, "p");
        map.put(1e-15, "f");
        map.put(1e-18, "a");
        map.put(1e-21, "z");
        map.put(1e-24, "y");
        map.put(1e-27, "r");
        map.put(1e-30, "q");

        return Collections.unmodifiableNavigableMap(map);
    }

    /**
     *
     * @param mainUnitValue value in the unit used as main
     * @return converted value
     */
    double convert(double mainUnitValue);

    /**
     *
     * @param mainUnitValue value in the unit used as main
     * @param format function that format the numbers according to the local
     * @return parsed string converted, rounded and with appropriate multiplicative symbol
     */
    default String convertWithSymbol(double mainUnitValue, NumberFormatter format) {
        double d = convert(mainUnitValue);
        double abs = Math.abs(d);

        Map.Entry<Double, String> entry = MULTIPLE_SYMBOLS.floorEntry(abs);

        if (entry == null)
            entry = MULTIPLE_SYMBOLS.lastEntry();

        return format.evaluate(d / entry.getKey()) + " " + entry.getValue();
    }

    @FunctionalInterface
    interface NumberFormatter {
        String evaluate(double value);
    }
}