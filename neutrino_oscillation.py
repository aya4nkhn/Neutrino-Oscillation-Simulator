"""Interactive two-flavour neutrino oscillations in vacuum.

Requirements: numpy, matplotlib. Run as a standalone script.
In Spyder, use an interactive graphics backend for the sliders:
Tools > Preferences > IPython Console > Graphics > Backend: Automatic.
Restart the console after changing the backend.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


def transition_probability(distance_km, energy_gev, theta_deg, dm2_ev2):
    """Return P(nu_alpha -> nu_beta) for two flavours in vacuum."""
    if energy_gev <= 0:
        raise ValueError('Neutrino energy must be positive.')
    theta = np.deg2rad(theta_deg)
    phase = 1.267 * dm2_ev2 * np.asarray(distance_km) / energy_gev
    return np.sin(2 * theta)**2 * np.sin(phase)**2


def main():
    # Illustrative values, not a fit to experimental data.
    theta0, dm20, energy0 = 42.0, 2.5e-3, 1.0
    distance = np.linspace(0, 2000, 4001)
    transition = transition_probability(distance, energy0, theta0, dm20)

    # Check zero-distance behaviour and the first oscillation maximum.
    assert np.isclose(transition[0], 0.0)
    first_peak = np.pi * energy0 / (2 * 1.267 * dm20)
    assert np.isclose(
        transition_probability(first_peak, energy0, theta0, dm20),
        np.sin(2 * np.deg2rad(theta0))**2,
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    fig.subplots_adjust(left=0.19, right=0.89, bottom=0.30)
    change, = ax.plot(distance, transition, lw=2, label='Flavour transition')
    stay, = ax.plot(distance, 1 - transition, lw=2, label='Flavour survival')
    ax.set(xlabel='Distance (km)', ylabel='Probability',
           xlim=(0, 2000), ylim=(-0.02, 1.02),
           title='Two-flavour neutrino oscillations in vacuum')
    ax.grid(alpha=0.25)
    ax.legend(loc='upper right')

    theta = Slider(fig.add_axes([0.24, 0.19, 0.54, 0.03]),
                   'Mixing angle (deg)', 0, 90, valinit=theta0, valstep=0.5)
    dm2 = Slider(fig.add_axes([0.24, 0.13, 0.54, 0.03]),
                 'Mass splitting (eV²)', 1e-4, 5e-3, valinit=dm20,
                 valfmt='%1.5f')
    energy = Slider(fig.add_axes([0.24, 0.07, 0.54, 0.03]),
                    'Energy (GeV)', 0.2, 10, valinit=energy0, valfmt='%1.2f')

    def update(_):
        p = transition_probability(distance, energy.val, theta.val, dm2.val)
        change.set_ydata(p)
        stay.set_ydata(1 - p)
        fig.canvas.draw_idle()

    for slider in (theta, dm2, energy):
        slider.on_changed(update)

    print(f'First transition maximum at the default settings: {first_peak:.1f} km')
    plt.show(block=True)


if __name__ == '__main__':
    main()
