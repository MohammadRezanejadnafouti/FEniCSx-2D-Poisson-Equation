# FEniCSx-2D-Poisson-Equation
Finite element solution of the 2D Poisson equation using FEniCSx and bilinear quadrilateral elements, including analytical solution comparison, error analysis, and PyVista and ParaView visualization.

# FEniCSx 2D Poisson Equation

## Overview

Finite element solution of the two-dimensional Poisson equation on a unit square using FEniCSx.

The implementation is adapted from the FEniCSx tutorial and includes analytical solution comparison, numerical error analysis, and visualization using PyVista and ParaView.

## Problem Definition

- Domain: unit square [0, 1] × [0, 1]
- Governing equation: -Δu = -6
- Exact solution: u(x,y) = 1 + x² + 2y²
- Dirichlet boundary conditions prescribed on the entire boundary
- Uniform 8 × 8 quadrilateral mesh

## Numerical Implementation

- Galerkin finite element method
- Bilinear quadrilateral elements (Q1)
- UFL variational formulation
- PETSc linear solver with LU factorization
- Quadratic reference solution
- Method of manufactured solutions

## Error Analysis

- L2 error norm
- Maximum nodal error
- Comparison with the analytical solution

## Visualization and Post-Processing

- Initial finite element mesh
- Two-dimensional solution visualization
- Three-dimensional warped solution visualization
- VTK/PVD output
- XDMF/HDF5 output
- VTX output for ParaView

## Dependencies

- FEniCSx (DOLFINx)
- UFL
- NumPy
- MPI4Py
- PETSc
- PyVista
- ADIOS2 support for VTX output

## Usage

Run the script in a configured FEniCSx environment using a single process:

```bash
python fenicsx_2d_poisson_equation.py
```

## Simulation Results

### Initial Finite Element Mesh

![Initial Mesh](initial_mesh.png)

### Numerical Solution

![Numerical Solution](uh.png)

### Three-Dimensional Solution Visualization

![3D Solution](3D.png)

## References

Dokken, J. S.
Solving the Poisson Equation: Implementation.
The FEniCSx Tutorial.

https://jsdokken.com/dolfinx-tutorial/v0.10/chapter1/fundamentals_code.html

Original tutorial license: CC BY 4.0.

https://creativecommons.org/licenses/by/4.0/

## Adapted Implementation By

Mohammad Rezanejadnafouti  
Department of Civil Engineering  
Case Western Reserve University  
mxr861@case.edu
