"""
Lattice Boltzmann Method (LBM) solver for transient flow over a cylinder.
Uses D2Q9 model for 2D flow simulation.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import time


class LBMSolver:
    """
    LBM solver for 2D flow over a cylinder using D2Q9 model.
    """
    
    def __init__(self, nx, ny, tau, u_inlet, cylinder_center, cylinder_radius, 
                 rho0=1.0, nu=None):
        """
        Initialize LBM solver.
        
        Parameters:
        -----------
        nx, ny : int
            Grid dimensions
        tau : float
            Relaxation time (tau > 0.5 for stability)
        u_inlet : float
            Inlet velocity (lattice units)
        cylinder_center : tuple (cx, cy)
            Center coordinates of cylinder
        cylinder_radius : float
            Radius of cylinder
        rho0 : float
            Initial density
        nu : float
            Kinematic viscosity (if None, calculated from tau)
        """
        self.nx = nx
        self.ny = ny
        self.tau = tau
        self.u_inlet = u_inlet
        self.rho0 = rho0
        
        # Calculate viscosity from relaxation time
        if nu is None:
            self.nu = (2 * tau - 1) / 6.0
        else:
            self.nu = nu
            self.tau = (6 * nu + 1) / 2.0
        
        # D2Q9 model: 9 velocity directions
        # Directions: 0=center, 1-4=cardinal, 5-8=diagonal
        self.q = 9
        self.c = 1.0  # Lattice speed
        
        # Velocity vectors for D2Q9
        self.cx = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
        self.cy = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
        
        # Weights for D2Q9
        self.w = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])
        
        # Distribution functions: f[i, j, k] where k is direction
        self.f = np.zeros((nx, ny, self.q))
        self.feq = np.zeros((nx, ny, self.q))
        
        # Macroscopic variables
        self.rho = np.ones((nx, ny)) * rho0
        self.u = np.zeros((nx, ny))
        self.v = np.zeros((nx, ny))
        
        # Cylinder geometry
        self.cylinder_center = cylinder_center
        self.cylinder_radius = cylinder_radius
        self.obstacle = self._create_obstacle()
        
        # Initialize distribution functions
        self._initialize()
        
    def _create_obstacle(self):
        """Create obstacle mask for cylinder."""
        obstacle = np.zeros((self.nx, self.ny), dtype=bool)
        cx, cy = self.cylinder_center
        
        for i in range(self.nx):
            for j in range(self.ny):
                dx = i - cx
                dy = j - cy
                if dx*dx + dy*dy <= self.cylinder_radius**2:
                    obstacle[i, j] = True
        
        return obstacle
    
    def _initialize(self):
        """Initialize distribution functions to equilibrium."""
        for i in range(self.nx):
            for j in range(self.ny):
                if not self.obstacle[i, j]:
                    u_local = self.u[i, j]
                    v_local = self.v[i, j]
                    rho_local = self.rho[i, j]
                    
                    # Equilibrium distribution function
                    for k in range(self.q):
                        cu = self.cx[k] * u_local + self.cy[k] * v_local
                        u2 = u_local**2 + v_local**2
                        self.f[i, j, k] = self.w[k] * rho_local * (
                            1 + 3*cu + 4.5*cu**2 - 1.5*u2
                        )
    
    def _compute_equilibrium(self, rho, u, v):
        """Compute equilibrium distribution function."""
        feq = np.zeros((self.nx, self.ny, self.q))
        
        for k in range(self.q):
            cu = self.cx[k] * u + self.cy[k] * v
            u2 = u**2 + v**2
            feq[:, :, k] = self.w[k] * rho * (
                1 + 3*cu + 4.5*cu**2 - 1.5*u2
            )
        
        return feq
    
    def _compute_macroscopic(self):
        """Compute macroscopic variables from distribution functions."""
        # Density
        self.rho = np.sum(self.f, axis=2)
        
        # Momentum
        self.u = np.sum(self.f * self.cx, axis=2) / self.rho
        self.v = np.sum(self.f * self.cy, axis=2) / self.rho
        
        # Set zero velocity in obstacle
        self.u[self.obstacle] = 0
        self.v[self.obstacle] = 0
        self.rho[self.obstacle] = self.rho0
    
    def _apply_bounce_back(self):
        """Apply bounce-back boundary condition on obstacle."""
        for i in range(self.nx):
            for j in range(self.ny):
                if self.obstacle[i, j]:
                    # Swap distribution functions for bounce-back
                    self.f[i, j, 1], self.f[i, j, 3] = self.f[i, j, 3], self.f[i, j, 1]
                    self.f[i, j, 2], self.f[i, j, 4] = self.f[i, j, 4], self.f[i, j, 2]
                    self.f[i, j, 5], self.f[i, j, 7] = self.f[i, j, 7], self.f[i, j, 5]
                    self.f[i, j, 6], self.f[i, j, 8] = self.f[i, j, 8], self.f[i, j, 6]
    
    def _apply_inlet_boundary(self):
        """Apply Zou-He boundary condition at inlet (left boundary, i=0)."""
        i = 0
        for j in range(1, self.ny-1):
            if not self.obstacle[i, j]:
                # Prescribed velocity at inlet
                u_bound = self.u_inlet
                v_bound = 0.0
                
                # Compute density from known distributions
                rho_bound = (
                    self.f[i, j, 0] + self.f[i, j, 2] + self.f[i, j, 4] +
                    2 * (self.f[i, j, 3] + self.f[i, j, 6] + self.f[i, j, 7])
                ) / (1 - u_bound)
                
                # Update unknown distributions
                self.f[i, j, 1] = self.f[i, j, 3] + (2/3) * rho_bound * u_bound
                self.f[i, j, 5] = self.f[i, j, 7] - 0.5 * (self.f[i, j, 2] - self.f[i, j, 4]) + (1/6) * rho_bound * u_bound
                self.f[i, j, 8] = self.f[i, j, 6] + 0.5 * (self.f[i, j, 2] - self.f[i, j, 4]) + (1/6) * rho_bound * u_bound
    
    def _apply_outlet_boundary(self):
        """Apply Zou-He boundary condition at outlet (right boundary, i=nx-1)."""
        i = self.nx - 1
        for j in range(1, self.ny-1):
            if not self.obstacle[i, j]:
                # Prescribed density at outlet
                rho_bound = self.rho0
                v_bound = 0.0
                
                # Compute velocity from known distributions
                u_bound = 1 - (
                    self.f[i, j, 0] + self.f[i, j, 2] + self.f[i, j, 4] +
                    2 * (self.f[i, j, 1] + self.f[i, j, 5] + self.f[i, j, 8])
                ) / rho_bound
                
                # Update unknown distributions
                self.f[i, j, 3] = self.f[i, j, 1] - (2/3) * rho_bound * u_bound
                self.f[i, j, 6] = self.f[i, j, 8] + 0.5 * (self.f[i, j, 2] - self.f[i, j, 4]) - (1/6) * rho_bound * u_bound
                self.f[i, j, 7] = self.f[i, j, 5] - 0.5 * (self.f[i, j, 2] - self.f[i, j, 4]) - (1/6) * rho_bound * u_bound
    
    def _apply_wall_boundaries(self):
        """Apply no-slip boundary condition at top and bottom walls."""
        # Bottom wall (j=0)
        j = 0
        for i in range(1, self.nx-1):
            if not self.obstacle[i, j]:
                # Bounce-back for walls
                self.f[i, j, 2] = self.f[i, j, 4]
                self.f[i, j, 5] = self.f[i, j, 7]
                self.f[i, j, 6] = self.f[i, j, 8]
        
        # Top wall (j=ny-1)
        j = self.ny - 1
        for i in range(1, self.nx-1):
            if not self.obstacle[i, j]:
                # Bounce-back for walls
                self.f[i, j, 4] = self.f[i, j, 2]
                self.f[i, j, 7] = self.f[i, j, 5]
                self.f[i, j, 8] = self.f[i, j, 6]
    
    def _stream(self):
        """Streaming step: move particles to neighboring nodes."""
        f_new = np.zeros_like(self.f)
        
        for k in range(self.q):
            # Stream each direction
            for i in range(self.nx):
                for j in range(self.ny):
                    i_prev = i - self.cx[k]
                    j_prev = j - self.cy[k]
                    
                    # Check bounds (boundary conditions will be applied separately)
                    if 0 <= i_prev < self.nx and 0 <= j_prev < self.ny:
                        f_new[i, j, k] = self.f[i_prev, j_prev, k]
                    else:
                        f_new[i, j, k] = self.f[i, j, k]
        
        self.f = f_new
    
    def _collide(self):
        """Collision step: relax towards equilibrium."""
        self._compute_macroscopic()
        self.feq = self._compute_equilibrium(self.rho, self.u, self.v)
        self.f = self.f - (1.0 / self.tau) * (self.f - self.feq)
    
    def step(self):
        """Perform one time step: stream and collide."""
        # Streaming
        self._stream()
        
        # Apply boundary conditions
        self._apply_bounce_back()
        self._apply_inlet_boundary()
        self._apply_outlet_boundary()
        self._apply_wall_boundaries()
        
        # Collision
        self._collide()
    
    def get_velocity_magnitude(self):
        """Get velocity magnitude field."""
        return np.sqrt(self.u**2 + self.v**2)
    
    def get_vorticity(self):
        """Compute vorticity field."""
        vorticity = np.zeros((self.nx, self.ny))
        
        for i in range(1, self.nx-1):
            for j in range(1, self.ny-1):
                if not self.obstacle[i, j]:
                    dv_dx = (self.v[i+1, j] - self.v[i-1, j]) / 2.0
                    du_dy = (self.u[i, j+1] - self.u[i, j-1]) / 2.0
                    vorticity[i, j] = dv_dx - du_dy
        
        return vorticity

