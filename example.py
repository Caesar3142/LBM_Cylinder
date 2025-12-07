"""
Simple example script for LBM flow over cylinder simulation.
"""

from simulate import run_simulation

if __name__ == "__main__":
    # Example: Flow over cylinder with moderate Reynolds number
    # This should show vortex shedding behind the cylinder
    
    run_simulation(
        nx=300,              # Grid width
        ny=150,              # Grid height
        tau=0.6,             # Relaxation time
        u_inlet=0.1,         # Inlet velocity
        cylinder_center=(75, 75),  # Cylinder position
        cylinder_radius=12,  # Cylinder radius
        n_steps=20000,       # Number of time steps
        visualize=True       # Show real-time visualization
    )

