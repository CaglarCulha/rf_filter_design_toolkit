import numpy as np
import matplotlib.pyplot as plt
from scipy import signal


def butterworth_lowpass(order: int, cutoff_hz: float, impedance_ohm: float):
    """
    Generates approximate LC values for a normalized Butterworth ladder low-pass filter.

    Parameters:
        order: Filter order
        cutoff_hz: Cutoff frequency in Hz
        impedance_ohm: System impedance, typically 50 ohm

    Returns:
        List of component dictionaries
    """
    omega_c = 2 * np.pi * cutoff_hz
    components = []

    for k in range(1, order + 1):
        g_k = 2 * np.sin(((2 * k - 1) * np.pi) / (2 * order))

        if k % 2 == 1:
            inductance = (impedance_ohm * g_k) / omega_c
            components.append({
                "type": "series_inductor",
                "value_h": inductance,
                "value_nh": inductance * 1e9
            })
        else:
            capacitance = g_k / (impedance_ohm * omega_c)
            components.append({
                "type": "shunt_capacitor",
                "value_f": capacitance,
                "value_pf": capacitance * 1e12
            })

    return components


def plot_response(order: int, cutoff_hz: float):
    b, a = signal.butter(order, 2 * np.pi * cutoff_hz, "low", analog=True)
    frequencies = np.logspace(5, 10, 1500)
    w = 2 * np.pi * frequencies
    _, h = signal.freqs(b, a, worN=w)

    plt.figure(figsize=(10, 6))
    plt.semilogx(frequencies, 20 * np.log10(np.abs(h)))
    plt.title(f"Butterworth Low-Pass Filter Response | Order {order}")
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Magnitude [dB]")
    plt.grid(True, which="both")
    plt.axvline(cutoff_hz, linestyle=":", label="Cutoff Frequency")
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    order = 5
    cutoff_hz = 500e6
    impedance_ohm = 50

    print("RF Filter Design Toolkit")
    print("------------------------")
    print(f"Filter Type: Butterworth Low-Pass")
    print(f"Order: {order}")
    print(f"Cutoff Frequency: {cutoff_hz / 1e6:.2f} MHz")
    print(f"Impedance: {impedance_ohm} ohm")
    print()

    components = butterworth_lowpass(order, cutoff_hz, impedance_ohm)

    for index, component in enumerate(components, start=1):
        if component["type"] == "series_inductor":
            print(f"L{index}: {component['value_nh']:.3f} nH")
        else:
            print(f"C{index}: {component['value_pf']:.3f} pF")

    plot_response(order, cutoff_hz)


if __name__ == "__main__":
    main()
