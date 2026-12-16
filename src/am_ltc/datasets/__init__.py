"""Dataset registry for fixed-window classification and regression."""

from . import cheetah, gesture, har, npz, occupancy, ozone, person, power, smnist, synthetic, temperature_rain, traffic

DATASETS = {
    "cheetah": cheetah,
    "gesture": gesture,
    "har": har,
    "npz": npz,
    "occupancy": occupancy,
    "ozone": ozone,
    "person": person,
    "power": power,
    "smnist": smnist,
    "synthetic": synthetic,
    "temperature_rain": temperature_rain,
    "traffic": traffic,
}
