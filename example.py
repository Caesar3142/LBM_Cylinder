"""
Simple example script for LBM flow over cylinder simulation.
"""

from simulate import run_simulation

if __name__ == "__main__":
    # Example: Flow over cylinder with higher Reynolds number
    # This should show Kármán vortex street behind the cylinder
    # Re ≈ 50-60 for visible vortex shedding
    
    run_simulation(
        nx=300,              # Grid width
        ny=150,              # Grid height
        tau=0.65,            # Relaxation time (lower = higher Re)
        u_inlet=0.12,        # Inlet velocity (higher = higher Re)
        cylinder_center=(75, 75),  # Cylinder position
        cylinder_radius=12,  # Cylinder radius
        n_steps=30000,       # Number of time steps (need more for vortex development)
        visualize=True       # Show real-time visualization
    )

