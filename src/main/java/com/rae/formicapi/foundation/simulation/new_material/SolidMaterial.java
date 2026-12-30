package com.rae.formicapi.foundation.simulation.new_material;

import java.util.EnumMap;
import java.util.Map;

import static com.rae.formicapi.foundation.simulation.new_material.ChemicalFamily.*;
import static com.rae.formicapi.foundation.simulation.new_material.ChemicalResistance.*;

public enum SolidMaterial implements Material {
    COPPER(
        Map.of(
            GeneralProperty.DENSITY, t -> 8960.0,
            MechanicalProperty.YOUNG_MODULUS, t -> 110e9,
            ThermalProperty.THERMAL_CAPACITY, t -> 385.0 + 0.10 * (t - 293.15),
            ThermalProperty.THERMAL_CONDUCTIVITY, t -> 401.0 * (1.0 - 0.0005 * (t - 293.15)),
            ThermalProperty.MELTING_POINT, t -> 1357.77
        ),
        Map.of(
            WATER, ResistanceProfile.constant(EXCELLENT),
            STEAM, ResistanceProfile.upTo(500, GOOD).above(FAIR),
            SALT_SOLUTION, ResistanceProfile.constant(GOOD),
            NON_OXIDIZING_ACID, ResistanceProfile.constant(FAIR),
            OXIDIZING_ACID, ResistanceProfile.constant(NOT_RECOMMENDED),
            BASE, ResistanceProfile.constant(POOR),
            HALOGEN, ResistanceProfile.constant(POOR),
            SULFUR_GAS, ResistanceProfile.constant(POOR),
            OXIDIZING_GAS, ResistanceProfile.upTo(450, EXCELLENT).upTo(600, GOOD)
                .upTo(800, FAIR).upTo(1000, POOR).above(NOT_RECOMMENDED),
            INERT_GAS, ResistanceProfile.constant(EXCELLENT)
        )
    ),

    ALUMINUM(
        Map.of(
            GeneralProperty.DENSITY, t -> 2700.0,
            MechanicalProperty.YOUNG_MODULUS, t -> 69e9,
            ThermalProperty.THERMAL_CAPACITY, t -> 900.0 + 0.25 * (t - 293.15),
            ThermalProperty.THERMAL_CONDUCTIVITY, t -> 237.0,
            ThermalProperty.MELTING_POINT, t -> 933.47
        ),
        Map.of(
            WATER, ResistanceProfile.constant(EXCELLENT),
            SALT_SOLUTION, ResistanceProfile.constant(FAIR),
            NON_OXIDIZING_ACID, ResistanceProfile.constant(NOT_RECOMMENDED),
            BASE, ResistanceProfile.constant(NOT_RECOMMENDED),
            HALOGEN, ResistanceProfile.constant(POOR),
            OXIDIZING_GAS, ResistanceProfile.upTo(700, EXCELLENT).upTo(900, GOOD)
                .above(NOT_RECOMMENDED),
            INERT_GAS, ResistanceProfile.constant(EXCELLENT)
        )
    );

    private final Map<MaterialProperty, TemperatureFunction> properties;
    private final EnumMap<ChemicalFamily, ResistanceProfile> resistances;

    SolidMaterial(Map<MaterialProperty, TemperatureFunction> properties,
                  Map<ChemicalFamily, ResistanceProfile> resistances) {
        this.properties = properties;
        this.resistances = new EnumMap<>(ChemicalFamily.class);
        this.resistances.putAll(resistances);
    }

    @Override
    public String getName() {
        return name();
    }

    @Override
    public MaterialType getType() {
        return MaterialType.SOLID;
    }

    @Override
    public TemperatureFunction getFunction(MaterialProperty property) {
        return properties.get(property);
    }

    //TODO resistances should probably be used in post processing
    /** Resistance profile for a chemical family, or null if not rated. */
    public ResistanceProfile getResistanceProfile(ChemicalFamily family) {
        return resistances.get(family);
    }

    /** Resistance against a chemical family at a given temperature (K); UNKNOWN if not rated. */
    public ChemicalResistance getResistance(ChemicalFamily family, double temperature) {
        ResistanceProfile p = resistances.get(family);
        return p == null ? ChemicalResistance.UNKNOWN : p.at(temperature);
    }
}