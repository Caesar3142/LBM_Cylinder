"""
Main simulation script for LBM flow over cylinder.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from lbm_solver import LBMSolver
import argparse
import time


def run_simulation(nx=200, ny=100, tau=0.65, u_inlet=0.12, 
                   cylinder_center=(50, 50), cylinder_radius=10,
                   n_steps=20000, save_interval=100, visualize=True):
    """
    Run LBM simulation for flow over cylinder.
    
    Parameters:
    -----------
    nx, ny : int
        Grid dimensions
    tau : float
        Relaxation time
    u_inlet : float
        Inlet velocity
    cylinder_center : tuple
        Center of cylinder (x, y)
    cylinder_radius : float
        Radius of cylinder
    n_steps : int
        Number of time steps
    save_interval : int
        Save visualization every N steps
    visualize : bool
        Whether to show real-time visualization
    """
    
    print("Initializing LBM solver...")
    print(f"Grid size: {nx} x {ny}")
    print(f"Relaxation time (tau): {tau}")
    print(f"Inlet velocity: {u_inlet}")
    print(f"Cylinder center: {cylinder_center}, radius: {cylinder_radius}")
    
    solver = LBMSolver(nx, ny, tau, u_inlet, cylinder_center, cylinder_radius)
    
    # Calculate Reynolds number
    Re = u_inlet * 2 * cylinder_radius / solver.nu
    print(f"Reynolds number: {Re:.2f}")
    print(f"Kinematic viscosity: {solver.nu:.6f}")
    
    if visualize:
        # Get initial values to set fixed colorbar limits
        initial_velocity = solver.get_velocity_magnitude()
        initial_vorticity = solver.get_vorticity()
        initial_rho = solver.rho.copy()
        
        # Set fixed colorbar limits
        vmax_vel = u_inlet * 2.0  # Exactly 2x inlet velocity
        vmin_vel = 0.0
        vmax_vort = max(abs(initial_vorticity.max()), abs(initial_vorticity.min()))
        vmin_vort = -vmax_vort
        vmax_rho = initial_rho.max() * 1.1
        vmin_rho = initial_rho.min() * 0.9
        
        # Setup visualization
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'LBM Flow over Cylinder (Re={Re:.2f})', fontsize=14)
        
        # Velocity magnitude
        ax1 = axes[0, 0]
        im1 = ax1.imshow(initial_velocity.T, origin='lower', 
                         cmap='jet', aspect='auto', vmin=vmin_vel, vmax=vmax_vel)
        ax1.set_title('Velocity Magnitude')
        ax1.set_xlabel('x')
        ax1.set_ylabel('y')
        cbar1 = plt.colorbar(im1, ax=ax1)
        cbar1.set_label('|u|')
        
        # Vorticity
        ax2 = axes[0, 1]
        im2 = ax2.imshow(initial_vorticity.T, origin='lower', 
                        cmap='RdBu', aspect='auto', vmin=vmin_vort, vmax=vmax_vort)
        ax2.set_title('Vorticity')
        ax2.set_xlabel('x')
        ax2.set_ylabel('y')
        cbar2 = plt.colorbar(im2, ax=ax2)
        cbar2.set_label('ω')
        
        # Pressure (density)
        ax3 = axes[1, 0]
        im3 = ax3.imshow(initial_rho.T, origin='lower', 
                        cmap='viridis', aspect='auto', vmin=vmin_rho, vmax=vmax_rho)
        ax3.set_title('Density (Pressure)')
        ax3.set_xlabel('x')
        ax3.set_ylabel('y')
        cbar3 = plt.colorbar(im3, ax=ax3)
        cbar3.set_label('ρ')
        
        # Streamlines
        ax4 = axes[1, 1]
        Y, X = np.meshgrid(np.arange(ny), np.arange(nx), indexing='ij')
        # Sample for streamlines (every 2 points for speed)
        skip = 2
        ax4.streamplot(X[::skip, ::skip], Y[::skip, ::skip], 
                      solver.u[::skip, ::skip].T, solver.v[::skip, ::skip].T,
                      density=1.5, color='k', linewidth=0.5)
        # Draw cylinder
        circle = plt.Circle(cylinder_center, cylinder_radius, 
                           color='gray', fill=True)
        ax4.add_patch(circle)
        ax4.set_title('Streamlines')
        ax4.set_xlabel('x')
        ax4.set_ylabel('y')
        ax4.set_aspect('equal')
        ax4.set_xlim(0, nx)
        ax4.set_ylim(0, ny)
        
        plt.tight_layout()
        
        # Time tracking (in lattice units, dt = 1)
        current_time = [0.0]  # Use list to allow modification in nested function
        
        def update(frame):
            # Run multiple steps per frame for efficiency
            steps_per_frame = 10
            for _ in range(steps_per_frame):
                solver.step()
                current_time[0] += 1.0  # dt = 1 in lattice units
            
            # Update plots with fixed colorbar limits
            im1.set_array(solver.get_velocity_magnitude().T)
            im1.set_clim(vmin=vmin_vel, vmax=vmax_vel)
            
            vorticity = solver.get_vorticity()
            im2.set_array(vorticity.T)
            im2.set_clim(vmin=vmin_vort, vmax=vmax_vort)
            
            im3.set_array(solver.rho.T)
            im3.set_clim(vmin=vmin_rho, vmax=vmax_rho)
            
            # Update streamlines
            ax4.clear()
            ax4.streamplot(X[::skip, ::skip], Y[::skip, ::skip], 
                          solver.u[::skip, ::skip].T, solver.v[::skip, ::skip].T,
                          density=1.5, color='k', linewidth=0.5)
            circle = plt.Circle(cylinder_center, cylinder_radius, 
                               color='gray', fill=True)
            ax4.add_patch(circle)
            ax4.set_title('Streamlines')
            ax4.set_xlabel('x')
            ax4.set_ylabel('y')
            ax4.set_aspect('equal')
            ax4.set_xlim(0, nx)
            ax4.set_ylim(0, ny)
            
            fig.suptitle(f'LBM Flow over Cylinder (Re={Re:.2f}, Time={current_time[0]:.0f})', 
                        fontsize=14)
            
            return im1, im2, im3
        
        print(f"\nRunning simulation for {n_steps} steps...")
        print("Close the visualization window to stop the simulation.")
        
        anim = FuncAnimation(fig, update, interval=50, blit=False, repeat=True)
        plt.show()
        
    else:
        # Run without visualization
        print(f"\nRunning simulation for {n_steps} steps...")
        start_time = time.time()
        
        for step in range(n_steps):
            solver.step()
            
            if step % save_interval == 0:
                elapsed = time.time() - start_time
                print(f"Step {step}/{n_steps} ({100*step/n_steps:.1f}%) - "
                      f"Time: {elapsed:.2f}s - "
                      f"Max velocity: {solver.get_velocity_magnitude().max():.4f}")
        
        print(f"\nSimulation completed in {time.time() - start_time:.2f} seconds")
        
        # Save final state
        save_results(solver, cylinder_center, cylinder_radius)


def save_results(solver, cylinder_center, cylinder_radius):
    """Save simulation results to files."""
    print("\nSaving results...")
    
    # Create visualization of final state
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Velocity magnitude
    ax1 = axes[0, 0]
    im1 = ax1.imshow(solver.get_velocity_magnitude().T, origin='lower', 
                     cmap='jet', aspect='auto')
    ax1.set_title('Velocity Magnitude')
    plt.colorbar(im1, ax=ax1)
    
    # Vorticity
    ax2 = axes[0, 1]
    vorticity = solver.get_vorticity()
    im2 = ax2.imshow(vorticity.T, origin='lower', 
                    cmap='RdBu', aspect='auto')
    ax2.set_title('Vorticity')
    plt.colorbar(im2, ax=ax2)
    
    # Pressure
    ax3 = axes[1, 0]
    im3 = ax3.imshow(solver.rho.T, origin='lower', 
                    cmap='viridis', aspect='auto')
    ax3.set_title('Density (Pressure)')
    plt.colorbar(im3, ax=ax3)
    
    # Streamlines
    ax4 = axes[1, 1]
    Y, X = np.meshgrid(np.arange(solver.ny), np.arange(solver.nx), indexing='ij')
    skip = 2
    ax4.streamplot(X[::skip, ::skip], Y[::skip, ::skip], 
                  solver.u[::skip, ::skip].T, solver.v[::skip, ::skip].T,
                  density=1.5, color='k', linewidth=0.5)
    circle = plt.Circle(cylinder_center, cylinder_radius, 
                       color='gray', fill=True)
    ax4.add_patch(circle)
    ax4.set_title('Streamlines')
    ax4.set_aspect('equal')
    ax4.set_xlim(0, solver.nx)
    ax4.set_ylim(0, solver.ny)
    
    plt.tight_layout()
    plt.savefig('lbm_results.png', dpi=150, bbox_inches='tight')
    print("Results saved to 'lbm_results.png'")
    
    # Save data
    np.savez('lbm_data.npz',
             u=solver.u,
             v=solver.v,
             rho=solver.rho,
             vorticity=vorticity,
             velocity_magnitude=solver.get_velocity_magnitude())
    print("Data saved to 'lbm_data.npz'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='LBM Flow over Cylinder Simulation')
    parser.add_argument('--nx', type=int, default=200, help='Grid width')
    parser.add_argument('--ny', type=int, default=100, help='Grid height')
    parser.add_argument('--tau', type=float, default=0.65, help='Relaxation time (must be > 0.5, lower = higher Re)')
    parser.add_argument('--u_inlet', type=float, default=0.12, help='Inlet velocity (keep < 0.3 for stability, higher = higher Re)')
    parser.add_argument('--cx', type=int, default=50, help='Cylinder center x')
    parser.add_argument('--cy', type=int, default=50, help='Cylinder center y')
    parser.add_argument('--radius', type=float, default=10, help='Cylinder radius')
    parser.add_argument('--steps', type=int, default=10000, help='Number of time steps')
    parser.add_argument('--no-viz', action='store_true', help='Disable visualization')
    
    args = parser.parse_args()
    
    run_simulation(
        nx=args.nx,
        ny=args.ny,
        tau=args.tau,
        u_inlet=args.u_inlet,
        cylinder_center=(args.cx, args.cy),
        cylinder_radius=args.radius,
        n_steps=args.steps,
        visualize=not args.no_viz
    )

