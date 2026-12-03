"""Verified physical variable metadata (names, units, categories) per dataset."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SensorMeta:
    """Human-readable metadata for one authentic dataset variable."""

    channel: str
    label: str
    unit: str
    category: str


HYDRAULIC_CATALOG: dict[str, SensorMeta] = {
    "PS1_mean": SensorMeta("PS1_mean", "Main Working Pressure (PS1)", "bar", "Pressure"),
    "PS2_mean": SensorMeta("PS2_mean", "Secondary Pressure (PS2)", "bar", "Pressure"),
    "PS3_mean": SensorMeta("PS3_mean", "Circuit Pressure (PS3)", "bar", "Pressure"),
    "PS4_mean": SensorMeta("PS4_mean", "Return Line Pressure (PS4)", "bar", "Pressure"),
    "PS5_mean": SensorMeta("PS5_mean", "Cooling Circuit Pressure (PS5)", "bar", "Pressure"),
    "PS6_mean": SensorMeta("PS6_mean", "Tank Return Pressure (PS6)", "bar", "Pressure"),
    "EPS1_mean": SensorMeta("EPS1_mean", "Motor Power Load (EPS1)", "W", "Power / Load"),
    "FS1_mean": SensorMeta("FS1_mean", "Primary Volume Flow (FS1)", "l/min", "Flow"),
    "FS2_mean": SensorMeta("FS2_mean", "Cooling Volume Flow (FS2)", "l/min", "Flow"),
    "TS1_mean": SensorMeta("TS1_mean", "Cooler Oil Temperature (TS1)", "°C", "Temperature"),
    "TS2_mean": SensorMeta("TS2_mean", "Tank Oil Temperature (TS2)", "°C", "Temperature"),
    "TS3_mean": SensorMeta("TS3_mean", "Return Oil Temperature (TS3)", "°C", "Temperature"),
    "TS4_mean": SensorMeta("TS4_mean", "Ambient / Circuit Temp (TS4)", "°C", "Temperature"),
    "VS1_mean": SensorMeta("VS1_mean", "Hydraulic Vibration (VS1)", "mm/s", "Vibration"),
    "CE_mean": SensorMeta("CE_mean", "Cooling Efficiency (CE)", "%", "Cooling Efficiency"),
    "CP_mean": SensorMeta("CP_mean", "Cooling Power (CP)", "kW", "Cooling Efficiency"),
    "SE_mean": SensorMeta("SE_mean", "System Efficiency Factor (SE)", "%", "Efficiency"),
}

AI4I_CATALOG: dict[str, SensorMeta] = {
    "Air temperature [K]": SensorMeta("Air temperature [K]", "Air Temperature", "K", "Temperature"),
    "Process temperature [K]": SensorMeta("Process temperature [K]", "Process Temperature", "K", "Temperature"),
    "Rotational speed [rpm]": SensorMeta("Rotational speed [rpm]", "Rotational Speed", "rpm", "Motion / Speed"),
    "Torque [Nm]": SensorMeta("Torque [Nm]", "Spindle Torque", "Nm", "Power / Load"),
    "Tool wear [min]": SensorMeta("Tool wear [min]", "Cumulative Tool Wear", "min", "Wear"),
}

TEP_KEY_CATALOG: dict[str, SensorMeta] = {
    "XMEAS_1": SensorMeta("XMEAS_1", "A Feed Flow (Stream 1)", "kscmh", "Flow"),
    "XMEAS_6": SensorMeta("XMEAS_6", "Reactor Feed Rate (Stream 6)", "kscmh", "Flow"),
    "XMEAS_7": SensorMeta("XMEAS_7", "Reactor Pressure", "kPa", "Pressure"),
    "XMEAS_8": SensorMeta("XMEAS_8", "Reactor Level", "%", "Level"),
    "XMEAS_9": SensorMeta("XMEAS_9", "Reactor Temperature", "°C", "Temperature"),
    "XMEAS_11": SensorMeta("XMEAS_11", "Product Separator Temperature", "°C", "Temperature"),
    "XMEAS_12": SensorMeta("XMEAS_12", "Product Separator Level", "%", "Level"),
    "XMEAS_13": SensorMeta("XMEAS_13", "Product Separator Pressure", "kPa", "Pressure"),
    "XMEAS_18": SensorMeta("XMEAS_18", "Stripper Temperature", "°C", "Temperature"),
    "XMEAS_20": SensorMeta("XMEAS_20", "Compressor Work", "kW", "Power / Load"),
    "XMEAS_21": SensorMeta("XMEAS_21", "Reactor Cooling Water Outlet Temp", "°C", "Temperature"),
    "XMEAS_22": SensorMeta("XMEAS_22", "Separator Cooling Water Outlet Temp", "°C", "Temperature"),
    "XMV_10": SensorMeta("XMV_10", "Reactor Cooling Water Flow Valve", "%", "Control Valve"),
    "XMV_11": SensorMeta("XMV_11", "Condenser Cooling Water Flow Valve", "%", "Control Valve"),
}


def get_sensor_catalog(dataset_id: str) -> dict[str, SensorMeta]:
    """Return verified SensorMeta mapping for a registered dataset."""
    if dataset_id == "uci_hydraulic_447":
        return dict(HYDRAULIC_CATALOG)
    if dataset_id == "ai4i_2020":
        return dict(AI4I_CATALOG)
    if dataset_id == "tep_benchmark":
        catalog = dict(TEP_KEY_CATALOG)
        for idx in range(1, 42):
            key = f"XMEAS_{idx}"
            if key not in catalog:
                catalog[key] = SensorMeta(key, f"Measured Variable {idx}", "process unit", "Process Sensor")
        for idx in range(1, 12):
            key = f"XMV_{idx}"
            if key not in catalog:
                catalog[key] = SensorMeta(key, f"Manipulated Valve {idx}", "%", "Control Valve")
        return catalog
    raise KeyError(f"No sensor catalog defined for '{dataset_id}'.")
