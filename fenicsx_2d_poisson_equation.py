# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                          #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #

# -------------------------------------------------------------------- #
# FEniCSx: 2D Poisson equation on a unit square with Dirichlet BCs      #
# Bilinear quadrilateral elements and a manufactured exact solution   #
# L2 and nodal error analysis, PyVista and ParaView visualization       #
# Adapted from J. S. Dokken, The FEniCSx Tutorial: Poisson equation      #
# https://jsdokken.com/dolfinx-tutorial/v0.10/chapter1/fundamentals_code.html
# Source license: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
# Changes: quadratic reference interpolation, labeled screenshots,     #
# and additional VTK/PVD exports.                                     #
# -------------------------------------------------------------------- #

from dolfinx import mesh
from mpi4py import MPI
import numpy as np

domain = mesh.create_unit_square(MPI.COMM_WORLD,8,8,mesh.CellType.quadrilateral)

from dolfinx import fem
V=fem.functionspace(domain,('Lagrange',1))

uD = fem.Function(V)
uD.interpolate(lambda x : 1+x[0]*x[0]+2*x[1]*x[1])

tdim = domain.topology.dim
fdim = tdim-1
domain.topology.create_connectivity(fdim,tdim)
boundary_facet = mesh.exterior_facet_indices(domain.topology)
boundary_dofs = fem.locate_dofs_topological(V,fdim,boundary_facet)
bc=fem.dirichletbc(uD,boundary_dofs)

import ufl
u = ufl.TrialFunction(V)
w = ufl.TestFunction(V)

from dolfinx import default_scalar_type
f = fem.Constant(domain, default_scalar_type(-6))

a = ufl.dot(ufl.grad(u),ufl.grad(w)) * ufl.dx
L = f * w * ufl.dx

from dolfinx.fem.petsc import LinearProblem
problem = LinearProblem(a,
                        L,
                        bcs=[bc],
                        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
                        petsc_options_prefix="Poisson")
uh = problem.solve()

V2 = fem.functionspace(domain,('Lagrange' , 2))
uex=fem.Function(V2,name='u_exact')
uex.interpolate(lambda x : 1+x[0]*x[0]+2*x[1]*x[1])

L2_error = fem.form(ufl.inner(uex-uh,uex-uh)*ufl.dx)
error_local = fem.assemble_scalar(L2_error)
error_L2 = np.sqrt(domain.comm.allreduce(error_local,op=MPI.SUM))

error_max = np.max(np.abs(uD.x.array-uh.x.array))
if domain.comm.rank == 0:
    print(f'error_L2 : {error_L2:.2e}')
    print(f'error_max : {error_max:.2e}')
    
import pyvista
pyvista.OFF_SCREEN = True
from dolfinx import plot
domain.topology.create_connectivity(tdim,tdim)
topology,cell_types,geometry=plot.vtk_mesh(domain , tdim)
grid = pyvista.UnstructuredGrid(topology,cell_types,geometry)

plotter = pyvista.Plotter()
plotter.add_mesh(grid, show_edges=True)
plotter.view_xy()
if not pyvista.OFF_SCREEN:
    plotter.show()
else:
    figure_mesh = plotter.screenshot('initial_mesh.png')
    
u_topology,u_cell_types,u_geometry=plot.vtk_mesh(V)
u_grid = pyvista.UnstructuredGrid(u_topology,u_cell_types,u_geometry)
u_grid.point_data['Numerical Solution u_h']=uh.x.array.real
u_grid.set_active_scalars('Numerical Solution u_h')

u_plotter = pyvista.Plotter()
u_plotter.add_mesh(u_grid, show_edges=True, show_scalar_bar=True)
# u_plotter.add_mesh(
#     u_grid,
#     show_edges=True,
#     show_scalar_bar=True,
#     scalar_bar_args={
#         "vertical": True,
#         "title": "Numerical Solution $u_h$",
#         "title_font_size": 14,
#         "label_font_size": 12,
#         "position_x": 0.85,  
#         "position_y": 0.1,   
#         "height": 0.8,       
#         "width": 0.03      
#     }
# )
u_plotter.add_text("Numerical Solution $u_h$", position="upper_edge", font_size=14)
u_plotter.view_xy()
if not pyvista.OFF_SCREEN:
    u_plotter.show()
else:
    figure_uh = u_plotter.screenshot("uh.png")
    
warped = u_grid.warp_by_scalar()
plotter2 = pyvista.Plotter()
plotter2.add_mesh(warped, show_edges=True, show_scalar_bar=True)
if not pyvista.OFF_SCREEN:
    plotter2.show()
else:
    figure3D = plotter2.screenshot('3D.png')

from dolfinx.io import VTKFile
with VTKFile(domain.comm, "initial_mesh.pvd", "w") as vtk:
    vtk.write_mesh(domain)
    
with VTKFile(domain.comm, "uh.pvd", "w") as vtk:
    vtk.write_mesh(domain)
    vtk.write_function(uh)

from dolfinx import io
from pathlib import Path

results_folder = Path("results")
results_folder.mkdir(exist_ok=True, parents=True)
filename = results_folder / "fundamentals"
with io.VTXWriter(domain.comm, filename.with_suffix(".bp"), [uh]) as vtx:
    vtx.write(0.0)
with io.XDMFFile(domain.comm, filename.with_suffix(".xdmf"), "w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(uh)
    
# remove later    
print("uD is",uD.x.array)
