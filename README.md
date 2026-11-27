# Dissipative cooling of a triangular ladder

A sample simulation of cooling a 6-site triangular (zigzag) ladder of transmons, with 3 particles, into its highest excited state. Two driven ancillas, one at each end of the ladder, do the cooling.

The notebook compares three protocols:

- **constant**: static coupling with a continuous (Lindblad) ancilla reset;
- **pulsed, digital reset**: sinc-shaped coupling pulses, with σx measurement and reset after every pulse and a random idle between pulses;
- **pulsed, analog reset**: the same pulse train with the continuous reset.

## Files

- `analog_cooling_sample_triladder.ipynb`: the notebook. It writes out the model (H and the Lindblad jump operators) in LaTeX. One cell then builds H and the jump operators directly with qutip and checks them against the helper modules.
- `dissip_sim_helper.py`: the cooler builder (`triladder_cooling_effective`) and the analog / digital solvers.
- `qt_qubit_sys.py`: the general M-qubit Bose–Hubbard / transmon system class that the builder uses.

## Running

```
pip install -r requirements.txt
jupyter notebook analog_cooling_sample_triladder.ipynb
```

Every run uses quantum trajectories (`mcsolve`) or a single dense linear solve. The whole notebook takes a few minutes.
