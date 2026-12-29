# sfe
[scikit-fem](https://github.com/kinnala/scikit-fem) and other examples
 * scikit-fem is a library for performing finite element assembly which provides also for solving small systems
 
# Installations

## [Winget](https://learn.microsoft.com/en-us/windows/package-manager/winget/)

## GIT

```
PS C:\> winget install -e --id Git.Git
```

## UV
```
PS C:\> winget install -e --id astral-sh.uv
```

## Python
```
C:\> uv python install 3.14.11
github\scikit-fem [main ≡]> uv venv --clear --python 3.14.11
Using CPython 3.14.11 
Creating virtual environment at: .venv
Activate with: .venv\Scripts\activate
github\scikit-fem [main ≡]> .venv\Scripts\activate
```

## [Spyder IDE](https://www.spyder-ide.org/)
Istalling using winget
```
PS C:\> winget install -e --id Spyder.Spyder
```
Tools/Preferences/Python interpreter github/sfe/.venv/Scripts/python.exe
Working directory (right upper corner) github/sfe
Run,  configuration per file, Custom configuration, Advanced settings: Run in console's namescape instead of and empty one
for all used ones at least Debugger and IPython

## Python packages

Dependencies can be installed using pip
 * spyder-kernels - needed for spyder integration
 * scikit-fem - main target for this repo, requires numpy and scipy [all] also brings also matplotlib
 * gmsh - geometry and mesh definitions
 * [pyvistaqt](https://github.com/pyvista/pyvistaqt) [pyside6](https://doc.qt.io/qtforpython-6) - requires(uses) [pyvista](https://docs.pyvista.org) and qtpy
 * vedo visualization using vtk
 * [pyamg](https://github.com/pyamg/pyamg) library of Algebraic Multigrid (AMG) solvers with a Python interface
 * exudyn - A flexible multibody dynamics systems simulation code with Python and C++
   * integration using https://exudyn.readthedocs.io/en/latest/docs/generated/items/ObjectANCFBeam.html
   * import exudyn as exu
   * clone only current master branch, 50 MB instead on 1230 for full clone
   ```
   git clone --depth 1 --branch master --single-branch https://github.com/jgerstmayr/EXUDYN.git
   ```
   * netgen-mesher is needed by exudyn.geometry (as eg)
 * tqdm - is a Python library that provides a fast, extensible progress bar for loops and other iterable objects
 * pyfltk - fltk python bindings
   * not currently used, gmsh.fltk can be used although it blocks spyder console 
 * mpi4py - message passing library for petsc
   * does not work in windows
 * petsc4py slepc4py - python interfaces for petsc
   * does not work in windows but commonly used for large models 
 * pytest spyder-unittest - helps running scikit-fem tests with debugger
   *  as noted in https://docs.spyder-ide.org/current/plugins/unittest.html this combination is not working currently
 * taichi-forge - taichi version which support current components https://pypi.org/project/taichi-forge/
   * does not work so taichi postponed

Typical command needed after update of python is (uv in front if it is used), for update of modules add --upgrade after install
```
uv pip install ruff spyder-kernels==3.1.* scikit-fem[all] pyvistaqt pyside6 gmsh vedo tqdm pyamg exudyn netgen-mesher
```


# Getting  examples

 * Get code, e.g. by cloning or forking sfe repository
```
PS C:\Users\simon> git clone https://github.com/simo-11/sfe
```
 * Start spyder. Spyder can be started also from menus and .py files can be opened from menus
```
PS C:\Users\simon\sfe> C:\ProgramData\spyder-6\envs\spyder-runtime\Scripts\spyder.exe warping.py
```

# Examples

## Ruff analysis and fixes
```
(scikit-fem) PS C:\Users\simon\github\sfe> uv run ruff check . --fix 
```
if needed
```
(scikit-fem) PS C:\Users\simon\github\sfe> uv run ruff check . --fix --unsafe-fixes
```


## cc.py - common code
Common code and all classes to allow definition updates within same interpreter.

## warping.py
Running file imports needed modules and defines a few functions that are described below
 * test_circle calculates section properties for unit circle using selected elements, meshes and count of refinements. Warping constant gamma should be close to zero and area near pi.
   * Best results are obtained using ElementTriP2 and MeshTri2 which provide good results using 2 refinements (41 dofs), area=3.13915 and gamma=1.41854E-34
   * ElementTriP2 and MeshTri2 (85 dofs) area=3.13915 and gamma=5.61194E-09. Implementing MeshTri3 could provide better results.
* test_elements uses gmsh and meshio for CIRCLE, RECTANGLE, U and RHS. U and RHS are modelled using rounded corners.
   * results can be compared with e.g. https://rakenteidenmekaniikka.journal.fi/article/view/163217 
* test_circle_areas points out that the mesh defines integration limits and element type does not affect the calculation of area.

## exue.py exudyn related code

 * static_clamped
   * used to getting familiar with EXUDYN terms and concepts  
 * dynamic_clamped
   * relative of EXUDYN\python\Examples\demos\flexBodyDemoPlasticCantilever.py
   * target is to make simulation faster

## vtkQuadraticTriangle.py
Test of smoothing by tessellation. For pyvista.tessellation i.e.
method tessellate in module pyvista.core.filters.data_set to be effective element size should be >1. 
Parameters can be tuned by using vtk.vtkTessellatorFilter and effect of parameters can be seen using vtkQuadraticTriangle.py.
max_n_subdivide/MaximumNumberOfSubdivisions can be se also in pyvista interface and default value is 3.
Default for ChordError is 0.001 which is not suitable for dense meshes using SI(metric) units.
Suitable value is about 0.001 times smallest arc i.e. 1e-6 if roundings of about 1 mm (0.001 m) are used.
