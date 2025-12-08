"""
Main simulation script for LBM flow over cylinder.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from lbm_solver import LBMSolver
import argparse
import time


def run_simulation(nx=600, ny=200, tau=0.6, u_inlet=0.15, 
                   cylinder_center=(150, 100), cylinder_radius=10,
                   n_steps=50000, save_interval=100, visualize=True,
                   cylinder_diameter_phys=0.01, inlet_velocity_phys=1.0, save_mp4=False):
    """
    Run LBM simulation for flow over cylinder.
    
    Parameters:
    -----------
    nx, ny : int
        Grid dimensions
    tau : float
        Relaxation time
    u_inlet : float
        Inlet velocity (lattice units)
    cylinder_center : tuple
        Center of cylinder (x, y)
    cylinder_radius : float
        Radius of cylinder (lattice units)
    n_steps : int
        Number of time steps
    save_interval : int
        Save visualization every N steps
    visualize : bool
        Whether to show real-time visualization
    cylinder_diameter_phys : float
        Physical cylinder diameter in meters (for time conversion)
    inlet_velocity_phys : float
        Physical inlet velocity in m/s (for time conversion)
    """
    
    print("Initializing LBM solver...")
    print(f"Grid size: {nx} x {ny}")
    print(f"Relaxation time (tau): {tau}")
    print(f"Inlet velocity (lattice): {u_inlet}")
    print(f"Cylinder center: {cylinder_center}, radius: {cylinder_radius}")
    
    solver = LBMSolver(nx, ny, tau, u_inlet, cylinder_center, cylinder_radius)
    
    # Calculate Reynolds number
    Re = u_inlet * 2 * cylinder_radius / solver.nu
    print(f"Reynolds number: {Re:.2f}")
    print(f"Kinematic viscosity (lattice): {solver.nu:.6f}")
    
    # Physical time conversion
    # Lattice: cylinder diameter D_lattice = 2 * radius
    # Physical: cylinder diameter D_phys (given)
    # dx_phys = D_phys / D_lattice (physical length per lattice unit)
    D_lattice = 2 * cylinder_radius
    dx_phys = cylinder_diameter_phys / D_lattice  # meters per lattice unit
    
    # Time scale: dt_phys = dx_phys / c_s_phys
    # For LBM D2Q9: c_s = 1/sqrt(3) ≈ 0.577 in lattice units
    # Physical speed of sound (for air at room temp): c_s_phys ≈ 343 m/s
    # But we can also derive from velocity scale: dt_phys = dx_phys / (u_inlet_phys / u_inlet_lattice)
    # Actually simpler: dt_phys = dx_phys / (inlet_velocity_phys / u_inlet)
    c_s_lattice = 1.0 / np.sqrt(3.0)  # LBM sound speed in lattice units
    # Use velocity scale to determine time scale
    dt_phys = dx_phys / (inlet_velocity_phys / u_inlet)  # seconds per lattice time step
    dt_phys = dt_phys * 10.0  # Make timestep 10x bigger
    
    print(f"\nPhysical scales:")
    print(f"  Cylinder diameter: {cylinder_diameter_phys*1000:.2f} mm")
    print(f"  Inlet velocity: {inlet_velocity_phys:.2f} m/s")
    print(f"  Grid spacing: {dx_phys*1000:.4f} mm")
    print(f"  Time step: {dt_phys*1e6:.4f} microseconds")
    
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
        
        # Time tracking (physical time in seconds)
        current_time_phys = [0.0]  # Use list to allow modification in nested function
        steps_per_frame = 10  # Define here so it can be used in save_mp4 section
        
        def update(frame):
            # Run multiple steps per frame for efficiency
            for _ in range(steps_per_frame):
                solver.step()
                current_time_phys[0] += dt_phys  # Add physical time step
            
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
            
            # Display time in seconds with appropriate precision
            if current_time_phys[0] < 1e-3:
                time_str = f"{current_time_phys[0]*1e6:.2f} μs"
            elif current_time_phys[0] < 1.0:
                time_str = f"{current_time_phys[0]*1e3:.2f} ms"
            else:
                time_str = f"{current_time_phys[0]:.3f} s"
            
            fig.suptitle(f'LBM Flow over Cylinder (Re={Re:.2f}, Time={time_str})', 
                        fontsize=14)
            
            return im1, im2, im3
        
        print(f"\nRunning simulation for {n_steps} steps...")
        
        if save_mp4:
            print("Saving animation to MP4 (this may take a while)...")
            # Limit frames for video to avoid huge files
            max_frames = min(500, n_steps // (steps_per_frame * 5))  # Save every 5th frame, max 500 frames
            frame_counter = [0]
            
            def update_with_save(frame):
                if frame_counter[0] >= max_frames:
                    return im1, im2, im3
                # Run the normal update function
                for _ in range(steps_per_frame):
                    solver.step()
                    current_time_phys[0] += dt_phys
                
                # Update plots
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
                
                # Display time
                if current_time_phys[0] < 1e-3:
                    time_str = f"{current_time_phys[0]*1e6:.2f} μs"
                elif current_time_phys[0] < 1.0:
                    time_str = f"{current_time_phys[0]*1e3:.2f} ms"
                else:
                    time_str = f"{current_time_phys[0]:.3f} s"
                
                fig.suptitle(f'LBM Flow over Cylinder (Re={Re:.2f}, Time={time_str})', 
                            fontsize=14)
                
                frame_counter[0] += 1
                return im1, im2, im3
            
            anim = FuncAnimation(fig, update_with_save, frames=max_frames, 
                               interval=50, blit=False, repeat=False)
            
            # Save to MP4
            try:
                writer = 'ffmpeg'  # Try ffmpeg first
                anim.save('lbm_animation.mp4', writer=writer, fps=20, 
                         metadata=dict(artist='LBM Simulation'), bitrate=1800)
                print("Animation saved to 'lbm_animation.mp4'")
            except Exception as e:
                print(f"Error with ffmpeg: {e}")
                print("Trying pillow (GIF) as fallback...")
                try:
                    anim.save('lbm_animation.gif', writer='pillow', fps=20)
                    print("Animation saved to 'lbm_animation.gif' (fallback)")
                except Exception as e2:
                    print(f"Could not save animation: {e2}")
                    print("Note: For MP4, install ffmpeg: brew install ffmpeg (macOS) or apt-get install ffmpeg (Linux)")
            plt.show()
        else:
            print("Close the visualization window to stop the simulation.")
            anim = FuncAnimation(fig, update, interval=50, blit=False, repeat=True)
            plt.show()
        
    else:
        # Run without visualization
        print(f"\nRunning simulation for {n_steps} steps...")
        start_time = time.time()
        
        current_time_phys = 0.0
        for step in range(n_steps):
            solver.step()
            current_time_phys += dt_phys
            
            if step % save_interval == 0:
                elapsed = time.time() - start_time
                if current_time_phys < 1e-3:
                    time_str = f"{current_time_phys*1e6:.2f} μs"
                elif current_time_phys < 1.0:
                    time_str = f"{current_time_phys*1e3:.2f} ms"
                else:
                    time_str = f"{current_time_phys:.3f} s"
                print(f"Step {step}/{n_steps} ({100*step/n_steps:.1f}%) - "
                      f"Physical Time: {time_str} - "
                      f"Wall Time: {elapsed:.2f}s - "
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
    parser.add_argument('--nx', type=int, default=600, help='Grid width')
    parser.add_argument('--ny', type=int, default=200, help='Grid height')
    parser.add_argument('--tau', type=float, default=0.6, help='Relaxation time (must be > 0.5, lower = higher Re)')
    parser.add_argument('--u_inlet', type=float, default=0.15, help='Inlet velocity (keep < 0.3 for stability, higher = higher Re)')
    parser.add_argument('--cx', type=int, default=150, help='Cylinder center x')
    parser.add_argument('--cy', type=int, default=100, help='Cylinder center y')
    parser.add_argument('--radius', type=float, default=10, help='Cylinder radius')
    parser.add_argument('--steps', type=int, default=20000, help='Number of time steps')
    parser.add_argument('--diameter_phys', type=float, default=0.01, 
                       help='Physical cylinder diameter in meters (default: 0.01 m = 10 mm)')
    parser.add_argument('--velocity_phys', type=float, default=1.0,
                       help='Physical inlet velocity in m/s (default: 1.0 m/s)')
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
        visualize=not args.no_viz,
        cylinder_diameter_phys=args.diameter_phys,
        inlet_velocity_phys=args.velocity_phys,
        save_mp4=args.save_mp4
    )

