"""Create the sample laboratory datasets used by the project.

The values are realistic but SYNTHETIC (generated for demonstration).
Run:  python generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
DATA.mkdir(exist_ok=True)
rng = np.random.default_rng(371)


def microcontrollers():
    rows = [
        # mcu, architecture, bits, clock_mhz, flash_kb, ram_kb, benchmark_score, avg_current_ma, wifi, bluetooth
        ("ATmega328P", "AVR", 8, 16, 32, 2, 7, 9.0, "No", "No"),
        ("PIC16F877A", "PIC", 8, 20, 14, 0.37, 3, 7.0, "No", "No"),
        ("MSP430G2553", "MSP430", 16, 16, 16, 0.5, 11, 3.9, "No", "No"),
        ("ATSAMD21G18", "Cortex-M0+", 32, 48, 256, 32, 110, 6.5, "No", "No"),
        ("STM32F103C8", "Cortex-M3", 32, 72, 64, 20, 190, 24.0, "No", "No"),
        ("STM32F401RE", "Cortex-M4F", 32, 84, 512, 96, 285, 11.0, "No", "No"),
        ("nRF52840", "Cortex-M4F", 32, 64, 1024, 256, 212, 4.8, "No", "Yes"),
        ("RP2040", "Cortex-M0+ (dual)", 32, 133, 2048, 264, 300, 24.0, "No", "No"),
        ("ESP8266", "Tensilica L106", 32, 80, 4096, 80, 180, 70.0, "Yes", "No"),
        ("ESP32-WROOM-32", "Xtensa LX6 (dual)", 32, 240, 4096, 520, 600, 115.0, "Yes", "Yes"),
        ("i.MX RT1062", "Cortex-M7", 32, 600, 2048, 1024, 3000, 100.0, "No", "No"),
    ]
    cols = ["mcu", "architecture", "bits", "clock_mhz", "flash_kb", "ram_kb",
            "benchmark_score", "avg_current_ma", "wifi", "bluetooth"]
    pd.DataFrame(rows, columns=cols).to_csv(DATA / "microcontrollers.csv", index=False)


def iot_devices():
    rows = [
        # device, protocol, power_source, voltage_v, active_current_ma, sleep_current_ua, duty_cycle_pct, battery_mah
        ("Wi-Fi Security Camera", "Wi-Fi", "Mains", 5.0, 350, 0, 100, 0),
        ("Smart Plug", "Wi-Fi", "Mains", 3.3, 75, 0, 100, 0),
        ("Smart Thermostat", "Wi-Fi", "Mains", 3.3, 95, 0, 100, 0),
        ("Air Quality Node", "Wi-Fi", "Battery", 3.7, 160, 10, 2.0, 2000),
        ("BLE Temperature Tag", "BLE", "Battery", 3.0, 8, 2, 1.0, 220),
        ("BLE Fitness Band", "BLE", "Battery", 3.7, 12, 30, 5.0, 120),
        ("Zigbee Door Sensor", "Zigbee", "Battery", 3.0, 25, 3, 0.1, 220),
        ("Zigbee Motion Sensor", "Zigbee", "Battery", 3.0, 22, 6, 0.4, 1000),
        ("LoRaWAN Soil Sensor", "LoRaWAN", "Battery", 3.6, 45, 5, 0.2, 3600),
        ("NB-IoT Water Meter", "NB-IoT", "Battery", 3.6, 120, 5, 0.1, 8500),
    ]
    cols = ["device", "protocol", "power_source", "voltage_v", "active_current_ma",
            "sleep_current_ua", "duty_cycle_pct", "battery_mah"]
    pd.DataFrame(rows, columns=cols).to_csv(DATA / "iot_devices.csv", index=False)


def sensors():
    rows = [
        # sensor_id, sensor_type, location, operating_hours, failures
        ("S01", "DHT22", "Lab A", 4200, 6), ("S02", "DHT22", "Lab B", 3900, 5),
        ("S03", "DS18B20", "Lab A", 5100, 1), ("S04", "DS18B20", "Lab C", 4800, 0),
        ("S05", "BMP280", "Lab B", 4500, 1), ("S06", "BMP280", "Lab C", 3600, 1),
        ("S07", "MPU6050", "Lab A", 3000, 3), ("S08", "MPU6050", "Lab C", 2800, 2),
        ("S09", "HC-SR04", "Lab B", 3500, 4), ("S10", "HC-SR04", "Lab A", 3300, 3),
        ("S11", "MQ-2", "Lab C", 2600, 7), ("S12", "MQ-2", "Lab B", 2900, 6),
        ("S13", "LM35", "Lab A", 5200, 1), ("S14", "LM35", "Lab B", 4700, 0),
        ("S15", "HC-SR501 PIR", "Lab C", 4100, 2), ("S16", "HC-SR501 PIR", "Lab A", 3900, 1),
    ]
    cols = ["sensor_id", "sensor_type", "location", "operating_hours", "failures"]
    pd.DataFrame(rows, columns=cols).to_csv(DATA / "sensors.csv", index=False)


def temperature_log():
    times = pd.date_range("2026-11-08 00:00", "2026-11-14 23:00", freq="h")
    hour = times.hour.to_numpy()
    daily = np.sin((hour - 9) / 24 * 2 * np.pi)          # warmest in the afternoon
    frames = []
    for loc, base, amp, noise in [("Lab A", 23.0, 2.5, 0.3), ("Lab B", 24.5, 3.0, 0.35),
                                  ("Server Room", 21.0, 1.0, 0.25)]:
        temp = base + amp * daily + rng.normal(0, noise, len(times))
        if loc == "Server Room":                          # cooling failure on 12 Nov, 13:00-18:00
            mask = (times >= "2026-11-12 13:00") & (times <= "2026-11-12 18:00")
            temp[mask] = [27.5, 30.2, 32.1, 33.4, 31.0, 28.6]
        frames.append(pd.DataFrame({"timestamp": times.strftime("%Y-%m-%d %H:%M"),
                                    "location": loc, "temperature_c": np.round(temp, 1)}))
    pd.concat(frames).to_csv(DATA / "temperature_log.csv", index=False)


def lab_equipment():
    rows = [
        # id, equipment, lab, last_maintenance, interval_days, usage_hours_since, max_usage_hours, error_reports
        ("EQ01", "Digital Oscilloscope", "Lab A", "2026-03-10", 180, 610, 800, 0),
        ("EQ02", "Function Generator", "Lab A", "2026-08-01", 180, 220, 800, 0),
        ("EQ03", "DC Power Supply", "Lab B", "2026-06-15", 180, 790, 900, 1),
        ("EQ04", "Logic Analyzer", "Lab B", "2026-09-20", 365, 150, 600, 0),
        ("EQ05", "3D Printer", "Maker Lab", "2026-07-05", 90, 540, 500, 2),
        ("EQ06", "Soldering Station", "Lab A", "2026-10-01", 120, 260, 400, 0),
        ("EQ07", "Spectrum Analyzer", "Lab C", "2025-12-01", 365, 300, 1000, 0),
        ("EQ08", "Digital Multimeter Set", "Lab B", "2026-05-20", 365, 400, 1500, 3),
        ("EQ09", "PCB Milling Machine", "Maker Lab", "2026-06-12", 120, 280, 300, 1),
        ("EQ10", "Reflow Oven", "Maker Lab", "2026-09-01", 180, 120, 400, 0),
        ("EQ11", "Thermal Camera", "Lab C", "2026-02-15", 365, 90, 500, 0),
        ("EQ12", "Triple Bench Power Supply", "Lab C", "2026-04-10", 180, 870, 900, 0),
    ]
    cols = ["equipment_id", "equipment", "lab", "last_maintenance", "interval_days",
            "usage_hours_since", "max_usage_hours", "error_reports"]
    pd.DataFrame(rows, columns=cols).to_csv(DATA / "lab_equipment.csv", index=False)


def embedded_tests():
    systems = [  # name, mean_ms, sd_ms, deadline_ms
        ("Traffic Light Controller", 42, 8, 100),
        ("Smart Door Lock", 180, 45, 300),
        ("Motor Speed Controller", 6.5, 1.3, 10),
        ("Fire Alarm Panel", 18, 4, 50),
        ("Line Follower Robot", 12, 3.5, 20),
    ]
    outliers = {  # a few slow runs recorded in the lab (deadline misses)
        "Line Follower Robot": {7: 22.4, 19: 24.1, 26: 21.3},
        "Motor Speed Controller": {12: 11.3},
    }
    frames = []
    for name, mean, sd, deadline in systems:
        t = np.clip(rng.normal(mean, sd, 30), mean * 0.4, None)
        for test_no, value in outliers.get(name, {}).items():
            t[test_no - 1] = value
        frames.append(pd.DataFrame({"system": name, "test_id": range(1, 31),
                                    "response_time_ms": np.round(t, 2), "deadline_ms": deadline}))
    pd.concat(frames).to_csv(DATA / "embedded_tests.csv", index=False)


if __name__ == "__main__":
    for make in (microcontrollers, iot_devices, sensors, temperature_log, lab_equipment, embedded_tests):
        make()
    print("Datasets written to", DATA)
