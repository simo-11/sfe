"""
Created on Tue Oct 20 20:33:08 2026

Common code as module so that reloading can take place
@author: simon
"""
import copy
import dataclasses
import enum
import json
import logging
import math
import numbers
import sys
import traceback
import types

import exudyn as exu
import gmsh
import matplotlib
import meshio
import numpy as np
import pyamg
import PySide6
import PySide6.QtCore
import PySide6.QtWidgets as qtw
import pyvista as pv
import pyvistaqt
import scipy
import skfem as sf
import skfem.io.meshio as skio
import skfem.models.poisson as sfmp
import vedo
import vtk
from matplotlib import pyplot


def reset_logging():
    root = logging.getLogger()
    for h in root.handlers[:]:
        root.removeHandler(h)
        h.close()
    root.setLevel(logging.NOTSET)
    for log_i in logging.Logger.manager.loggerDict.values():
        if isinstance(log_i, logging.Logger):
            for h in log_i.handlers[:]:
                log_i.removeHandler(h)
                h.close()
            log_i.setLevel(logging.NOTSET)

reset_logging()

levels = {
    "DEBUG": [],#"sfe"],
    "INFO": ["sfe"],
    "WARNING": ["skfem.assembly.basis",
                "skfem.assembly.form.form",
                "skfem.assembly",
                "skfem.utils"
            ]
}
LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,

    "formatters": {
        "standard": {
            "format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        },
        "short": {
            "format": "%(levelname)s: %(message)s"
        },
    },

    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "level": "DEBUG",
            "formatter": "standard",
        },
        "file": {
            "class": "logging.handlers.TimedRotatingFileHandler",
            "level": "DEBUG",
            "formatter": "standard",
            "filename": "sfe.log",
            "encoding": "utf-8",
        },
    },

    "loggers": {
        **{
            name: {
                "level": level,
                "handlers": ["console", "file"],
                "propagate": False,
            }
            for level, names in levels.items()
            for name in names
        }
    },

    "root": {
        "level": "INFO",
        "handlers": ["console"]
    }
}
logging.config.dictConfig(LOGGING)
logger = logging.getLogger("sfe.cc")
def log_version(dict=None):
    if dict is None or not "version_logged" in dict:
        logger.info(f"Using python {sys.version.split()[0]}"
            f", numpy {np.__version__}"
            f", scipy {scipy.__version__}"
            f", skfem {sf.__version__}"
            f", Qt {PySide6.QtCore.__version__}"
            f", PySide6 {PySide6.__version__}"
            f", vtk {vtk.__version__}"
            f", pyvista {pv.__version__}"
            f", vedo {vedo.__version__}"
            f", gmsh {gmsh.__version__}"
            f", matplotlib {matplotlib.__version__}"
            f", pyamg {pyamg.__version__}"
            f", exudyn {exu.__version__}"
            )
    if not dict is None:
        dict['version_logged']=True


logger = logging.getLogger("sfe.cc")
do_tsplot=False
do_qtplot=False
do_sp=True
do_list_entities=False
gmsh_plot=False

class Model(enum.Enum):
    SQUARE=1
    RECTANGLE=2
    U=3
    RHS=4
    CIRCLE=5

class BeamType(enum.Enum):
    ANCF=1
    GE=2

@dataclasses.dataclass(repr=False)
class MeshTri3(sf.MeshTri2):
    elem: type[sf.Element] = sf.ElementTriP3
    @classmethod
    def init_circle(cls: type,
                    nrefs: int = 3,
                    smoothed: bool = False) -> 'MeshTri3':
        m = sf.MeshTri2.init_circle(nrefs=nrefs, smoothed=smoothed)
        M = cls.from_mesh(m)
        D = M.dofs.get_facet_dofs(M.boundary_facets()).flatten()
        doflocs = M.doflocs.copy()
        doflocs[:, D] /= np.linalg.norm(doflocs[:, D], axis=0)
        return dataclasses.replace(M, doflocs=doflocs)

class MappingCubicLine(sf.Mapping):
    """Isoparametric cubic mapping for 1D MeshLine."""

    def __init__(self, mesh: sf.MeshLine, elem: sf.Element):
        self.mesh = mesh
        self.elem = elem
        self.dim = 1

        # global node coordinates (1, ndofs)
        self.p = self.mesh.doflocs
        # element -> dofs connectivity (ndofs_per_elem, nelems)
        self.t = self.mesh.dofs.element_dofs

    def F(self, X, tind=None):
        """
        Physical coordinates x(ξ) = Σ x_i φ_i(ξ).

        X: shape (1, npts)
        """
        X = np.atleast_2d(X)
        npts = X.shape[1]

        if tind is None:
            nelems = self.t.shape[1]
            out = np.zeros((self.dim, nelems, npts))
            elems = np.arange(nelems)
        else:
            elems = np.asarray(tind)
            nelems = elems.size
            out = np.zeros((self.dim, nelems, npts))

        for i_local in range(self.t.shape[0]):
            phi, _ = self.elem.lbasis(X, i_local)
            g = self.t[i_local, elems]
            out[0, :, :] += self.p[0, g][:, None] * phi

        return out

    def J(self, X, tind=None):
        """
        Jacobian dx/dξ, sama shape kuin F.
        """
        X = np.atleast_2d(X)
        npts = X.shape[1]

        if tind is None:
            nelems = self.t.shape[1]
            out = np.zeros((self.dim, nelems, npts))
            elems = np.arange(nelems)
        else:
            elems = np.asarray(tind)
            nelems = elems.size
            out = np.zeros((self.dim, nelems, npts))

        for i_local in range(self.t.shape[0]):
            _, dphi = self.elem.lbasis(X, i_local)
            g = self.t[i_local, elems]
            out[0, :, :] += self.p[0, g][:, None] * dphi[0]

        return out

    def detJ(self, X, tind=None):
        J = self.J(X, tind)
        return np.abs(J[0, :, :])

    def invJ(self, X, tind=None):
        J = self.J(X, tind)
        out = np.zeros_like(J)
        out[0, :, :] = 1.0 / J[0, :, :]
        return out


class ElementLineP3(sf.ElementH1):
    """Piecewise cubic line element."""

    nodal_dofs = 1
    interior_dofs = 2
    maxdeg = 3
    dofnames = ('u', 'u', 'u', 'u')
    doflocs = np.array([[0.],
                        [1.],
                        [1/3],
                        [2/3]])
    refdom = sf.refdom.RefLine

    def lbasis(self, X, i):
        x = X[0]

        # Node locations
        xs = [0.0, 1.0, 1.0/3.0, 2.0/3.0]

        # Lagrange basis φ_i and derivative dφ_i
        def phi_and_dphi(x, i):
            xi = xs[i]
            num = 1.0
            dnum = 0.0
            for j in range(4):
                if j == i:
                    continue
                xj = xs[j]
                num *= (x - xj)
            # derivative: sum over k of product excluding k
            for k in range(4):
                if k == i:
                    continue
                term = 1.0
                for j in range(4):
                    if j == i or j == k:
                        continue
                    term *= (x - xs[j])
                dnum += term
            den = 1.0
            for j in range(4):
                if j == i:
                    continue
                den *= (xi - xs[j])
            return num / den, np.array([dnum / den])

        return phi_and_dphi(x, i)


class Profile:
    """Mesh generator for profiles."""
    def __init__(self,model: Model):
        self.model=model
        self.uc=types.SimpleNamespace()

    def get_exu_section(self
                        ,mbs: exu.exudynCPP.MainSystem
                        ,material_name:str='steel'
                        ) -> exu.exudynCPP.BeamSection:
        material_number=get_material(mbs, material_name)
        section=exu.BeamSection()
        E=mbs.GetMaterialParameter(material_number,'youngsModulus')
        nu=mbs.GetMaterialParameter(material_number,'poissonsRatio')
        rho=mbs.GetMaterialParameter(material_number,'density')
        G=E/(2*(1+nu))
        sp=self.uc.sp
        A=sp["area"]
        ic=sp["ic"]
        J=sp["j"]
        section.stiffnessMatrix = np.diag(
            [E*A, G*A, G*A, G*J, E*ic[0], E*ic[1]])
        section.massPerLength = A*rho
        section.inertia = rho*sp['inertia']
        return section

    def report(self):
        report_sp(self.uc)

    def qtplot(self,scale=-0.1):
        vedo_plot_mesh(self.mesh,logging.DEBUG)
        start_mp(ncols=1)
        self.uc.mp=mp[0,0]
        qtplot(self.uc,scale=scale)

    @staticmethod
    def arc(cx, cy, r, a0, a1, n):
        # Generate arc points
        th = np.linspace(a0, a1, n, endpoint=False)
        x = cx + r * np.cos(th)
        y = cy + r * np.sin(th)
        x = np.round(x, 14)
        y = np.round(y, 14)
        return np.vstack((x, y))

    @staticmethod
    def rectangle_with_arcs(b, h, r, n_arc, nx, ny):
        # Straight edges
        xe=b-r
        ye=h-r
        x0 = np.linspace(r, xe, nx, endpoint=False)
        x1 = np.linspace(xe, r, nx, endpoint=False)
        y0 = np.linspace(r, ye, ny, endpoint=False)
        y1 = np.linspace(ye, r, ny, endpoint=False)
        # Straight segments between arcs
        s1 = np.vstack((x0, np.zeros_like(x0)))
        s2 = np.vstack((np.full_like(y0, b), y0))
        s3 = np.vstack((x1, np.full_like(x1, h)))
        s4 = np.vstack((np.zeros_like(y1), y1))
        # Concatenate CCW
        if n_arc>0:
            # Four arcs
            a1 = Profile.arc(r, r, r, np.pi, 1.5*np.pi, n_arc)
            a2 = Profile.arc(b - r, r, r, 1.5*np.pi, 2*np.pi, n_arc)
            a3 = Profile.arc(b - r, h - r, r, 0, 0.5*np.pi, n_arc)
            a4 = Profile.arc(r, h - r, r, 0.5*np.pi, np.pi, n_arc)
            pts = np.hstack((a1, s1, a2, s2, a3, s3, a4, s4))
        else:
            pts=np.hstack((s1,s2,s3,s4))
        return pts

    @staticmethod
    def u_with_arcs(b, h, r, n_arc, nx, ny):
        # Straight edges
        xe=b-r
        ye=h-r
        x0 = np.linspace(xe, r, nx, endpoint=False)
        y0 = np.linspace(r, ye, ny, endpoint=False)
        x1 = np.linspace(r, xe, nx+1, endpoint=True)
        # Straight segments
        s1 = np.vstack((x0, np.zeros_like(x0)))
        s2 = np.vstack((np.full_like(y0, b), y0))
        s3 = np.vstack((x1, np.full_like(x1, h)))
        # Concatenate CCW
        if n_arc>0:
            # Two arcs
            a1 = Profile.arc(r, r, r, np.pi, 1.5*np.pi, n_arc)
            a2 = Profile.arc(r, h - r, r, 0.5*np.pi, np.pi, n_arc)
            pts = np.hstack((s1, a1, s2, a2, s3))
        else:
            pts=np.hstack((s1,s2,s3))
        return pts

class RhsProfile(Profile):
    def __init__(self,h, b, t,
        ri=0, n_arc=0, nx=1, ny=1,
        element: sf.Element=sf.ElementTriP1,
        draw=False):
        super().__init__(Model.RHS)
        self.h=h
        self.b=b
        self.t=t
        self.ri=ri
        self.n_arc=n_arc
        self.nx=nx
        self.ny=ny
        """Rectangular hollow section mesh.
        Using higher order elements is under study.
        Creating mesh with higher order nodes is still fuzzy.
        Mesh.__post_init has code that is for importing
        Check if Mesh.from_mesh() and
        Mesh.morphed could be used on
        """
        if n_arc>0:
            ro = ri + t
        else:
            ro=0
            ri=0
        # Outer and inner contours
        outer = Profile.rectangle_with_arcs(b, h, ro, n_arc, nx,ny)
        inner = Profile.rectangle_with_arcs(b - 2*t, h - 2*t,
                                        ri, n_arc, nx,ny)
        inner[0, :] += t
        inner[1, :] += t
        n1 = outer.shape[1]
        facets = []
        match element:
            case sf.ElementTriP1:
                pts = np.hstack((outer, inner))
                mesh_class=sf.MeshTri
                for i in range(n1):
                    ipn1=i+n1
                    r1=(i + 1)%n1
                    facets.append([i, r1, ipn1])
                    facets.append([r1, r1 + n1, ipn1])
            case sf.ElementTriP2:
                pts = np.hstack((outer, inner))
                mesh_class=sf.MeshTri2
                for i in range(n1):
                    ipn1=i+n1
                    r1=(i + 1)%n1
                    facets.append([i, r1, ipn1])
                    facets.append([r1, r1 + n1, ipn1])
            case sf.ElementTriP3:
                pts = np.hstack((outer, inner))
                mesh_class=MeshTri3
                for i in range(n1):
                    ipn1=i+n1
                    r1=(i + 1)%n1
                    facets.append([i, r1, ipn1])
                    facets.append([r1, r1 + n1, ipn1])
            case sf.ElementTriP8:
                middle=(inner+outer)/2
                n2=2*n1
                pts = np.hstack((outer, inner, middle))
                mesh_class=sf.MeshTri2
                for i in range(0,n1,2):
                    ipn1=i+n1
                    ipn2=i+2*n1
                    r1=(i + 2)%n1
                    r2=n2+(i+2)%n1
                    facets.append([i, r1, ipn1,
                                   i+1, ipn2+1, ipn2])
                    facets.append([r1, r1 + n1, ipn1,
                                   r2, ipn1+1, ipn2+1])
            case _:
                raise TypeError(f"Non-supported element: {element!r}")
        facets = np.array(facets).T
        self.mesh=sf.MeshTri(pts,facets)
        check_mesh(self.mesh)
        match mesh_class:
            case sf.MeshTri:
                pass
            case _:
                self.mesh=mesh_class.from_mesh(self.mesh)
        check_mesh(self.mesh)
        uc=self.uc
        uc.elem=element()
        uc.profile=f'RHS {h}x{b}x{t} ri={ri} n_arc={n_arc} nx={nx} ny={ny}'
        uc.model=Model.RHS
        uc.basis=sf.Basis(self.mesh,uc.elem)
        fill_uc_defaults(uc)
        sp(uc)

class UProfile(Profile):
    def __init__(self,h, b, t,
        ri=0, n_arc=0, nx=1, ny=1,
        element: sf.Element=sf.ElementTriP1,
        draw=False):
        super().__init__(Model.U)
        self.h=h
        self.b=b
        self.t=t
        self.ri=ri
        self.n_arc=n_arc
        self.nx=nx
        self.ny=ny
        """U section mesh
        """
        if n_arc>0:
            ro = ri + t
        else:
            ro=0
            ri=0
        # Outer and inner contours
        outer = Profile.u_with_arcs(b, h, ro, n_arc, nx,ny)
        inner = Profile.u_with_arcs(b - t, h - 2*t,
                                        ri, n_arc, nx,ny)
        inner[0, :] += t
        inner[1, :] += t
        n1 = outer.shape[1]
        facets = []
        match element:
            case sf.ElementTriP1:
                pts = np.hstack((outer, inner))
                mesh_class=sf.MeshTri
                for i in range(n1):
                    ipn1=i+n1
                    r1=(i + 1)%n1
                    facets.append([i, r1, ipn1])
                    facets.append([r1, r1 + n1, ipn1])
            case sf.ElementTriP2:
                pts = np.hstack((outer, inner))
                mesh_class=sf.MeshTri2
                for i in range(n1):
                    ipn1=i+n1
                    r1=(i + 1)%n1
                    facets.append([i, r1, ipn1])
                    facets.append([r1, r1 + n1, ipn1])
            case sf.ElementTriP3:
                pts = np.hstack((outer, inner))
                mesh_class=MeshTri3
                for i in range(n1):
                    ipn1=i+n1
                    r1=(i + 1)%n1
                    facets.append([i, r1, ipn1])
                    facets.append([r1, r1 + n1, ipn1])
            case sf.ElementTriP8:
                middle=(inner+outer)/2
                n2=2*n1
                pts = np.hstack((outer, inner, middle))
                mesh_class=sf.MeshTri2
                for i in range(0,n1,2):
                    ipn1=i+n1
                    ipn2=i+2*n1
                    r1=(i + 2)%n1
                    r2=n2+(i+2)%n1
                    facets.append([i, r1, ipn1,
                                   i+1, ipn2+1, ipn2])
                    facets.append([r1, r1 + n1, ipn1,
                                   r2, ipn1+1, ipn2+1])
            case _:
                raise TypeError(f"Non-supported element: {element!r}")
        facets = np.array(facets).T
        self.mesh=sf.MeshTri(pts,facets)
        check_mesh(self.mesh)
        match mesh_class:
            case sf.MeshTri:
                pass
            case _:
                self.mesh=mesh_class.from_mesh(self.mesh)
        check_mesh(self.mesh)
        uc=self.uc
        uc.elem=element()
        uc.profile=f'U {h}x{b}x{t} ri={ri} n_arc={n_arc} nx={nx} ny={ny}'
        uc.model=Model.U
        uc.basis=sf.Basis(self.mesh,uc.elem)
        fill_uc_defaults(uc)
        sp(uc)

def gmsh_annulus(cx, cy, ri, ro, a0, a1,
                 mshFileName=None,
                 show=False):
    """
    Create one P3 triangle inside an annulus sector. If ri = 0, the
    geometry becomes a pizza-slice. One edge is a circular arc at
    radius ro, two edges are radial lines from ri to ro.
    """
    if gmsh.isInitialized()!=1:
        gmsh.initialize()
    gmsh.model.add("annulus_p3")
    if ri != 0:
        # Inner arc endpoints
        x0i = cx + ri * math.cos(a0)
        y0i = cy + ri * math.sin(a0)
        x1i = cx + ri * math.cos(a1)
        y1i = cy + ri * math.sin(a1)
    # Outer arc endpoints
    x0o = cx + ro * math.cos(a0)
    y0o = cy + ro * math.sin(a0)
    x1o = cx + ro * math.cos(a1)
    y1o = cy + ro * math.sin(a1)
    # Add points
    # Center point for circle arcs
    pc = gmsh.model.geo.addPoint(cx, cy, 0)
    if ri != 0:
        pi0 = gmsh.model.geo.addPoint(x0i, y0i, 0)
        pi1 = gmsh.model.geo.addPoint(x1i, y1i, 0)
    po0 = gmsh.model.geo.addPoint(x0o, y0o, 0)
    po1 = gmsh.model.geo.addPoint(x1o, y1o, 0)
    # circular arcs
    arco = gmsh.model.geo.addCircleArc(po0, pc, po1)
    if ri != 0:
        arci = gmsh.model.geo.addCircleArc(pi0, pc, pi1)
    # Radial edges
    if ri==0:
        l1 = gmsh.model.geo.addLine(pc, po0)
        l2 = gmsh.model.geo.addLine(pc, po1)
        loop_list=[arco, -l2, l1]
    else:
        l1 = gmsh.model.geo.addLine(pi0, po0)
        l2 = gmsh.model.geo.addLine(pi1, po1)
        loop_list=[arco, -l2, -arci, l1]
    loop = gmsh.model.geo.addCurveLoop(loop_list)
    # Surface
    surf = gmsh.model.geo.addPlaneSurface([loop])
    gmsh.model.geo.synchronize()
    if ri != 0:
        gmsh.model.mesh.setTransfiniteCurve(arci, 2)
    gmsh.model.mesh.setTransfiniteCurve(arco, 2)
    gmsh.model.mesh.setTransfiniteCurve(l1, 2)
    gmsh.model.mesh.setTransfiniteCurve(l2, 2)
    gmsh.model.mesh.setTransfiniteSurface(surf)
    # High-order triangle (P3 = 10 nodes)
    gmsh.option.setNumber("Mesh.ElementOrder", 3)
    gmsh.option.setNumber("Mesh.HighOrderOptimize", 1)
    gmsh.model.mesh.generate(2)
    if show:
        gmsh.fltk.run()
    if mshFileName!=None:
        fn=f"msh/{mshFileName}"
        gmsh.write(fn)
        logger.info("Wrote %s",fn)
    # Return mesh data
    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    et, etags, enodes = gmsh.model.mesh.getElements()
    gmsh.finalize()
    return node_tags, node_coords, et, etags, enodes


def get_pts(mesh: sf.Mesh):
    """
    Gets points from mesh and adds zero column for z values.

    Parameters
    ----------
    mesh : sf.Mesh

    Returns
    -------
    numpy.ndarray(n,3)
    suitable for e.g. vtk plotting
    """
    pts = mesh.p.T.copy()
    if pts.shape[1]==2:
        z = np.zeros((pts.shape[0],1))
        pts = np.hstack([pts, z])
    return pts

def get_facet_points(mesh: sf.Mesh,
                     rloc: float | None=None):
    """
    Gets facet points suitable for e.g. facet labels

    Parameters
    ----------
    mesh : sf.Mesh
    rloc : relative location [0,1] 0, means at first point of facet
    1 means at second point of facet.

    Returns
    -------
    numpy.ndarray(n,3)
    suitable for e.g. location of facets using vtk plotting
    """
    if not isinstance(mesh, sf.Mesh):
        raise TypeError("mesh must be "
                f"{sf.Mesh.__module__}.{sf.Mesh.__name__},"
                f" got {type(mesh).__name__}")
    if rloc!=None:
        if not isinstance(rloc, numbers.Real):
            raise TypeError("rloc must be a real number,"
                        f" got {type(rloc).__name__}")
        if not (0 <= rloc <= 1):
            raise ValueError(f"rloc {rloc!r} out of range 0–1")
    mapping=mesh.mapping()
    if rloc==None:
        match mesh.elem.maxdeg:
            case 1:
                rloc=0.6
            case 2:
                rloc=0.6
                if mapping.bndelem==None:
                    mapping.bndelem=sf.ElementLineP2()
            case 3:
                rloc=0.55
                if mapping.bndelem==None:
                    mapping.bndelem=ElementLineP3()
    src=mapping.G(np.array([[rloc]]))
    x = src[0, :, 0]
    y = src[1, :, 0]
    z = np.zeros_like(x)
    fps = np.column_stack((x, y, z))
    return fps

def probe_value_and_grad(uc, P):
    """
    Evaluate scalar solution and its gradient at global points P
    for triangular isoparametric elements (ElementTriP1/P2/P3) using
    MappingIsoparametric.

    Parameters
    ----------
    uc.S : ndarray
        Global DOF vector, shape (ndofs,).
    uc.basis : skfem.CellBasis
        CellBasis built with isoparametric mapping (MappingIsoparametric).
    P : ndarray
        Global points, shape (dim, npoints).

    Returns
    -------
    values : ndarray, shape (npoints,)
    grads  : ndarray, shape (dim, npoints)
    """
    u=uc.S
    basis=uc.basis
    mesh = basis.mesh
    elem = basis.elem
    mapping = basis.mapping

    dim = mesh.dim()
    npoints = P.shape[1]

    values = np.zeros(npoints)
    grads = np.zeros((dim, npoints))
    ef=mesh.element_finder()
    for ip in range(npoints):
        X = P[:, ip]
        x=X[0]
        y=X[1]
        try:
            cells=ef([x],[y])
        except ValueError as e:
            logger.warning(f'Got "{e}" for {X}')
            continue
        k=cells[0]
        # local DOFs and their values
        dofs_k = basis.dofs.get_element_dofs(k).all()
        u_local = u[dofs_k]
        nloc = len(dofs_k)

        # prepare x for MappingIsoparametric.invF: (dim, Nelems, Nqp)
        x_glob = X.reshape(dim, 1, 1)
        xi_all = mapping.invF(x_glob, tind=np.array([k]))
        xi = xi_all[:, 0, 0]  # (dim,)

        # Jacobian inverse at xi: shape (dim, dim, Nelems, Nqp)
        invDF_all = mapping.invDF(xi.reshape(dim, 1), tind=np.array([k]))
        invDF = invDF_all[:, :, 0, 0]  # (dim, dim)

        val_p = 0.0
        grad_p = np.zeros(dim)

        for i in range(nloc):
            phi_i, dphi_ref = elem.lbasis(xi, i)  # dphi_ref: (dim,)

            # physical gradient of basis function
            grad_phi_i = invDF @ dphi_ref  # (dim,)

            ui = u_local[i]
            val_p += phi_i * ui
            grad_p += grad_phi_i * ui

        values[ip] = val_p
        grads[:, ip] = grad_p

    return values, grads

def get_curve_info(curve_tag):
    """Return a dictionary with detailed information about a curve entity."""
    info = {}
    b = gmsh.model.getBoundary([(1, curve_tag)])
    start_pt = b[0][1]
    end_pt = b[1][1]
    info["center"] = b[0][0]
    info["start_point"] = start_pt
    info["end_point"] = end_pt
    return info

def get_surface_info(surface_tag):
    """Return detailed information about a surface entity (Gmsh 4.12+)."""
    info = {}
    # --- 2) Boundary curves ---
    _upward, curves = gmsh.model.getAdjacencies(2, surface_tag)
    info["boundary_curves"] = curves.tolist()
    return info

def list_entities():
    """Print all Gmsh entities and their types in a clean table."""
    gmsh.model.geo.synchronize()
    ents = gmsh.model.getEntities()

    print(f"{'Dim':<4} {'Tag':<6} {'Type':<20} {'Extra info'}")
    print("-" * 60)

    for dim, tag in ents:
        etype = gmsh.model.getType(dim, tag)

        # Extra info depending on dimension
        extra = ""

        # --- Points ---
        if dim == 0:
            x, y, z = gmsh.model.getValue(0, tag, np.array([]))
            extra = f"({x:.3f}, {y:.3f}, {z:.3f})"

        # --- Curves ---
        elif dim == 1:
            extra=get_curve_info(tag)
        # --- Surfaces ---
        elif dim == 2:
            extra=get_surface_info(tag)
        # --- Volumes ---
        else:
            extra = ""

        print(f"{dim:<4} {tag:<6} {etype:<20} {extra}")

def sf_to_pyvista(uc,z:np.ndarray):
    """
    Convert sf.basis to a PyVista UnstructuredGrid
    """
    coords=uc.basis.doflocs
    # Create 3D points: Combine 2D mesh points (m.p) with Z array
    points_3d = np.column_stack((coords.T, z))
    cells_sf = uc.basis.element_dofs.T
    n_elements, nodes_per_elem = cells_sf.shape
    # VTK Type and Node Reordering
    # Reorders skfem mid-nodes to VTK standard sequence
    configs = {
        3:  (5,  [0, 1, 2]),               # Tri P1
        6:  (22, [0, 1, 2, 3, 4, 5]),      # Tri P2
        10: (69, list(range(7)) +[8, 7, 9]),# Tri P3
        4:  (9,  [0, 1, 2, 3]),            # Quad Q1
        8:  (23, [0, 1, 2, 3, 4, 5, 6, 7]), # Quad Q2
        9:  (23, [0, 1, 2, 3, 4, 5, 6, 7, 8])
    }
    config=configs.get(nodes_per_elem)
    if config==None:
        raise ValueError(f"{nodes_per_elem} nodes_per_elem is not supported")
    vtk_type, reorder = config
    cells_reordered = cells_sf[:, reorder]
    # Construct PyVista Grid
    padding = np.full((n_elements, 1), nodes_per_elem, dtype=cells_sf.dtype)
    cells_pv = np.hstack((padding, cells_reordered)).ravel()
    cell_types = np.full(n_elements, vtk_type, dtype=np.uint8)
    grid = pv.UnstructuredGrid(cells_pv, cell_types, points_3d)
    # Scalar Data Mapping
    # Attach Z-values as point data for color mapping
    grid.point_data["warping"] = z
    return grid

def gmsh_to_pyvista():
    """
    Convert current gmsh model to a PyVista UnstructuredGrid.
    Supports curved quadratic elements (Tri6, Quad8, Quad9).
    """
    # --- Nodes ---
    # Get node tags and coordinates (N, 3)
    node_tags, nodes_flat, _ = gmsh.model.mesh.getNodes()
    nodes = nodes_flat.reshape(-1, 3)

    # Map Gmsh tags to 0-based indices for VTK connectivity
    max_tag = int(np.max(node_tags))
    tag_to_idx = np.full(max_tag + 1, -1, dtype=np.int64)
    tag_to_idx[node_tags.astype(int)] = np.arange(len(node_tags))

    # --- Elements ---
    elem_types, elem_tags, elem_node_tags = gmsh.model.mesh.getElements()

    cells = []
    cell_types = []
    gmsh_gamma = []      # To store quality
    gmsh_distortion = [] # To store distortion
    # Map Gmsh element types to VTK cell types
    mapping = {
        2:  (3, vtk.VTK_TRIANGLE),
        9:  (6, vtk.VTK_QUADRATIC_TRIANGLE),
        21: (10, vtk.VTK_LAGRANGE_TRIANGLE),
        3:  (4, vtk.VTK_QUAD),
        16: (8, vtk.VTK_QUADRATIC_QUAD),
        10: (9, vtk.VTK_LAGRANGE_QUADRILATERAL,),
        36: (16, vtk.VTK_LAGRANGE_QUADRILATERAL),
    }

    for etype, etags, enodes in zip(elem_types, elem_tags, elem_node_tags):
        if etype not in mapping:
            continue
        # Get Gmsh internal quality metrics for these specific tags
        # 'gamma' (shape) and 'distortion' (Jacobian determinant)
        q_gamma = gmsh.model.mesh.getElementQualities(etags, "gamma")
        q_dist = gmsh.model.mesh.getElementQualities(etags, "minSJ")
        num_nodes, vtk_type = mapping[etype]
        # Convert all tags in this group to local indices
        node_indices = tag_to_idx[enodes.astype(int)].reshape(-1, num_nodes)

        for i, cell_nodes in enumerate(node_indices):
            cells.append(num_nodes)
            cells.extend(cell_nodes)
            cell_types.append(vtk_type)
            # Store the metrics corresponding to this cell
            gmsh_gamma.append(q_gamma[i])
            gmsh_distortion.append(q_dist[i])

    if not cells:
        raise ValueError("No supported elements found.")

    # --- Create UnstructuredGrid ---
    # PolyData is for linear faces; UnstructuredGrid handles quadratic cells
    pv_mesh = pv.UnstructuredGrid(np.array(cells),
                                 np.array(cell_types, dtype=np.uint8),
                                 nodes)

    # Attach Gmsh internal quality as Cell Data
    pv_mesh.cell_data["Gmsh_gamma"] = np.array(gmsh_gamma)
    pv_mesh.cell_data["Gmsh_minSJ"] = np.array(gmsh_distortion)

    return pv_mesh

def gmsh_type_to_meshio_type(gtype):
    replacements = {
        "quadrilateral": "quad",
        "tetrahedron": "tetra",
        "hexahedron": "hexa"
    }
    for old, new in replacements.items():
        gtype = gtype.replace(old, new)
    gtype=gtype.replace(" ","")
    return gtype

def gmsh_to_meshio():
    # Mapping Gmsh element names to meshio types
    m_map = {
        "triangle 3": "triangle",
        "quadrilateral 4": "quad",
        "tetrahedron 4": "tetra",
        "hexahedron 8": "hexa",
    }

    # 1. Collect elements and identify active nodes
    cells, phys_data, active_tags = [], [], []
    for _, e_tag in gmsh.model.getEntities(2):
        e_types, _, e_nodes = gmsh.model.mesh.getElements(2, tag=e_tag)
        gps = gmsh.model.get_physical_groups_for_entity(2, e_tag)
        p_val = gps[0] if len(gps) > 0 else 0

        for etype, enodes in zip(e_types, e_nodes):
            prop = gmsh.model.mesh.getElementProperties(etype)
            m_type = m_map.get(prop[0].lower(),
                               gmsh_type_to_meshio_type(prop[0].lower()))
            n_nodes = prop[3]

            idx_block = enodes.reshape(-1, n_nodes)
            cells.append((m_type, idx_block))
            phys_data.append(np.full(len(idx_block), p_val, dtype=int))
            active_tags.append(enodes)

    if not active_tags:
        return None

    # 2. Filter coordinates: only keep nodes used by elements
    used_nodes = np.unique(np.concatenate(active_tags))
    coords = [gmsh.model.mesh.getNode(tag)[0] for tag in used_nodes]
    pts = np.array(coords)

    # 3. Create a mapping for 0-based indexing
    t_map = {tag: i for i, tag in enumerate(used_nodes)}

    # 4. Update cell connectivity with filtered indices
    final_cells = []
    v_map = np.vectorize(t_map.get)
    for m_type, idx_block in cells:
        final_cells.append((m_type, v_map(idx_block)))

    return meshio.Mesh(
        points=pts,
        cells=final_cells,
        cell_data={"gmsh:physical": phys_data}
    )

def min_cell_length(grid: pv.UnstructuredGrid) -> float:
    """Return smallest edge length in the mesh."""
    pts = grid.points
    min_len = np.inf
    for cell in grid.cells:
        # cell is an array of point indices
        cpts = pts[cell]
        n = len(cpts)
        for i in range(n):
            p0 = cpts[i]
            p1 = cpts[(i + 1) % n]
            d = np.linalg.norm(p1 - p0)
            min_len = min(min_len, d)
    return float(min_len)

def tessellate(pv_mesh,max_n_subdivide=3, chord_error=None):
    if chord_error==None:
        chord_error=0.01*min_cell_length(pv_mesh)
    tess = vtk.vtkTessellatorFilter()
    tess.SetInputData(pv_mesh)
    tess.SetChordError(chord_error)
    tess.SetMaximumNumberOfSubdivisions(max_n_subdivide)
    tess.Update()
    smooth_mesh = pv.wrap(tess.GetOutput())
    return smooth_mesh

def finalize_mesh(uc):
    # Mesh Configuration
    if isinstance(uc.elem.refdom,sf.refdom.RefQuad):
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.option.setNumber("Mesh.Algorithm", 8)
    gmsh.option.setNumber("Mesh.ElementOrder", uc.elem.maxdeg)
    gmsh.model.mesh.generate(2)
    if do_list_entities:
        list_entities()
    meshio_mesh = gmsh_to_meshio()
     # --- Optional PyVista plot ---
    if gmsh_plot and hasattr(uc,'mp'):
        amp=uc.mp[0,min(uc.elem.maxdeg-1,1)]
        amp.clear()
        amp.add_text(('gmsh mesh for '
                      f'{uc.model} using {uc.name}')
                      ,font_size=12)
        pv_mesh = gmsh_to_pyvista()
        smooth_mesh = tessellate(pv_mesh)
        amp.add_mesh(smooth_mesh
                     ,scalars="Gmsh_gamma", clim=[0, 1], cmap="RdYlGn"
                     ,show_edges=True
                     ,opacity=0.8)
        if pv_mesh.n_points<1000:
            amp.add_points(pv_mesh.points,
                       color="red",
                       point_size=8,
                       render_points_as_spheres=True)
        mp.show()
    gmsh.finalize()
    return get_basis(uc,meshio_mesh)

def gmsh_init(uc,ms):
    uc.ms=ms
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 3)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.5*ms)
    gmsh.option.setNumber("Mesh.MeshSizeMax", 2*ms)
    match uc.model:
        case Model.RECTANGLE:
            pass
        case _:
            match uc.elem.maxdeg:
                case 1:
                    pass
                case _:
                    gmsh.option.setNumber("Mesh.ElementOrder", uc.elem.maxdeg)
                    gmsh.option.setNumber("Mesh.SecondOrderLinear",0)
                    gmsh.option.setNumber("Mesh.SecondOrderIncomplete",0)
                    gmsh.option.setNumber("Mesh.HighOrderOptimize",1)

def rect_mesh(uc, h=0.1, b=0.1, ms=None):
    """
    Generates an rectangle
    """
    if ms==None:
        m2=uc.elem.maxdeg*uc.elem.maxdeg
        ms=0.05*m2*(max(h,b)+3*min(h,b))/4
    gmsh_init(uc,ms)
    gmsh.model.add("rect")
    occ = gmsh.model.occ
    occ.addRectangle(0, 0, 0, b, h)
    occ.synchronize()
    return finalize_mesh(uc)

def ellipse_mesh(uc, rx=0.1, ry=0.1, ms=None):
    """
    Generates an ellipse.
    """
    if ms is None:
        m2=uc.elem.maxdeg*uc.elem.maxdeg
        ms=0.03*m2*(max(rx,ry)+3*min(rx,ry))/2
    gmsh_init(uc,ms=ms)
    gmsh.model.add("ellipse")
    occ = gmsh.model.occ
    disk = occ.add_disk(0, 0, 0, 1.0, 1.0)
    occ.dilate([(2, disk)], 0, 0, 0, rx, ry, 1.0)
    occ.synchronize()
    return finalize_mesh(uc)

def rhs_mesh(uc, h=0.1, b=0.05, t=0.004, ri=0.004, ms=None):
    """
    Generates an RHS profile using Boolean operations for 2D rounding.
    """
    if ms is None:
        m2=uc.elem.maxdeg*uc.elem.maxdeg
        ms=0.5*m2*t
    gmsh_init(uc,ms=ms)
    gmsh.model.add("RHS_Profile")
    occ = gmsh.model.occ

    ro = ri + t

    # Helper function for a rounded rectangle surface
    def get_rounded_rect(width, height, radius, x_off, y_off):
        # Base rectangle
        rect = occ.addRectangle(x_off + radius, y_off, 0,
                               width - 2*radius, height)
        rect2 = occ.addRectangle(x_off, y_off + radius, 0,
                                width, height - 2*radius)
        # Corners
        c1 = occ.addDisk(x_off + radius, y_off + radius, 0, radius, radius)
        c2 = occ.addDisk(x_off + width - radius,
                         y_off + radius, 0, radius, radius)
        c3 = occ.addDisk(x_off + width - radius, y_off + height - radius,
                         0, radius, radius)
        c4 = occ.addDisk(x_off + radius, y_off + height - radius,
                         0, radius, radius)

        # Boolean Union (Fuse) everything into one surface
        res, _ = occ.fuse([(2, rect), (2, rect2)],
                          [(2, c1), (2, c2), (2, c3), (2, c4)])
        return res

    # Create outer and inner surfaces
    outer_surf = get_rounded_rect(b, h, ro, 0, 0)
    inner_surf = get_rounded_rect(b - 2*t, h - 2*t, ri, t, t)

    # Boolean Difference (Cut): Outer - Inner
    final_surf, _ = occ.cut(outer_surf, inner_surf)
    occ.synchronize()

    # Physical Groups
    # Surface
    surf_tag = [tag for dim, tag in final_surf]
    gmsh.model.addPhysicalGroup(2, surf_tag, name="RHS_Surface")

    # Boundaries (Automatic detection via Bounding Box)
    curves = gmsh.model.getEntities(1)
    outer_c, inner_c = [], []
    eps = 1e-6
    for dim, tag in curves:
        xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(dim, tag)
        if xmin < eps or xmax > b - eps or ymin < eps or ymax > h - eps:
            outer_c.append(tag)
        else:
            inner_c.append(tag)

    gmsh.model.addPhysicalGroup(1, outer_c, name="Outer_Boundary")
    gmsh.model.addPhysicalGroup(1, inner_c, name="Inner_Boundary")

    pt_tags = [float(p[1]) for p in gmsh.model.getEntities(0)]

    # Refinement Fields
    f_dist = gmsh.model.mesh.field.add("Distance")
    # Tags must be passed as a list of doubles/floats
    gmsh.model.mesh.field.setNumbers(f_dist, "PointsList", pt_tags)

    f_thres = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(f_thres, "InField", f_dist)
    gmsh.model.mesh.field.setNumber(f_thres, "SizeMin", t / 3)
    gmsh.model.mesh.field.setNumber(f_thres, "SizeMax", b / 10)
    gmsh.model.mesh.field.setNumber(f_thres, "DistMin", ro)
    gmsh.model.mesh.field.setNumber(f_thres, "DistMax", ro)
    gmsh.model.mesh.field.setAsBackgroundMesh(f_thres)
    return finalize_mesh(uc)

def u_mesh(uc, h=0.1, b=0.05, t=0.004, ri=0.004, ms=None):
    """
    Generate a thin-walled U-section with inner corner radius.
    Returns scikit-fem Mesh.
    """
    if ms is None:
        m2=uc.elem.maxdeg*uc.elem.maxdeg
        ms=0.5*m2*t
    gmsh_init(uc,ms=ms)
    gmsh.model.add("u_section")
# --- Local mesh sizes ---
    lc_radius = 0.5*ri
    lc_web = 4*t
    lc_flange = 4*t
    # --- Helper to add a point with region-based lc ---
    def P(x, y, region):
        if region == "radius":
            lc = lc_radius
        elif region == "web":
            lc = lc_web
        else:
            lc = lc_flange
        return gmsh.model.geo.addPoint(x, y, 0.0, lc)
    ro = ri + t
    p1 = P(ro, 0, "radius")
    p2 = P(b, 0, "flange")
    p3 = P(b, t, "flange")
    p4 = P(ro, t, "radius")
    p5 = P(t, ro, "radius")
    p6 = P(t, h/2, "web")
    p7 = P(0, h-ro, "radius")
    p8 = P(0, h/2, "web")
    p9 = P(0, ro, "radius")
    p1u = P(ro, h, "radius")
    p2u = P(b, h, "flange")
    p3u = P(b, h-t, "flange")
    p4u = P(ro, h-t, "radius")
    p5u = P(t, h-ro, "radius")
    # --- Arc centers ---
    c1 = P(t + ri, t + ri, "radius")
    c2 = P(t + ri, h - t - ri, "radius")
    ct=[]
    ct.append(gmsh.model.geo.addLine(p1, p2))
    ct.append(gmsh.model.geo.addLine(p2, p3))
    ct.append(gmsh.model.geo.addLine(p3, p4))
    ct.append(gmsh.model.geo.addCircleArc(p4, c1, p5))
    ct.append(gmsh.model.geo.addLine(p5, p6))
    ct.append(gmsh.model.geo.addLine(p6, p5u))
    ct.append(gmsh.model.geo.addCircleArc(p5u, c2, p4u))
    ct.append(gmsh.model.geo.addLine(p4u, p3u))
    ct.append(gmsh.model.geo.addLine(p3u, p2u))
    ct.append(gmsh.model.geo.addLine(p2u, p1u))
    ct.append(gmsh.model.geo.addCircleArc(p1u, c2, p7))
    ct.append(gmsh.model.geo.addLine(p7, p8))
    ct.append(gmsh.model.geo.addLine(p8, p9))
    ct.append(gmsh.model.geo.addCircleArc(p9, c1, p1))
    loop = gmsh.model.geo.addCurveLoop(ct)
    gmsh.model.geo.addPlaneSurface([loop])
    gmsh.model.geo.synchronize()
    all_surf=gmsh.model.getEntities(dim=2)
    surface_tags = [tag for dim, tag in all_surf]
    gmsh.model.addPhysicalGroup(2, surface_tags, 1)
    return finalize_mesh(uc)

def sf_mesh_to_json(uc, mesh: sf.Mesh=None):
    fill_uc_defaults(uc)
    if mesh == None:
        mesh=uc.basis.mesh
    with open(uc.json_filename, 'w') as handle:
        json.dump(mesh.to_dict(), handle, indent=4)

def get_basis(uc, meshio_mesh):
    """
    Constructs a scikit-fem Basis from meshio,
    handling high order elements via isoparametric mapping.
    """
    match uc.name:
        case s if s.startswith('TriP3'):
 # Points from Gmsh (25 nodes)
            # Full connectivity from Gmsh (10 columns)
            cells = meshio_mesh.cells_dict["triangle10"]
            pts = meshio_mesh.points[:, :2].T
            mesh = sf.MeshTri2(pts, cells[:,:3].T)
            mesh.mapping().bndelem=ElementLineP3()
            mesh.remove_unused_nodes()
            basis = sf.Basis(
                mesh,
                uc.elem
            )
            sf_cells=cells.T
            #sf_cells[[7,8]]=sf_cells[[8,7]]
            basis.dofs.element_dofs = sf_cells
            unique_idx = np.unique(cells)
            basis.doflocs = pts[:, unique_idx]
        case _:
            mesh = skio.from_meshio(meshio_mesh)
            basis = sf.Basis(mesh, uc.elem)
    n_from_elem=uc.elem.doflocs.shape[0]
    n_from_basis=basis.dofs.element_dofs.shape[0]
    if n_from_elem != n_from_basis:
        raise ValueError(f"Nodecount for elements mismatch"
                         f"n_from_elem {n_from_elem} != "
                         f"n_from_basis {n_from_basis}")
    return basis

def tsplot(uc):
    ax=uc.ax
    ax.set_title(uc.name)
    ax.axis("equal")
    coords=uc.basis.doflocs
    x=coords[0]
    y=coords[1]
    triangles=uc.basis.element_dofs
    ax.plot_trisurf(x, y, uc.S,
                         triangles=triangles,
                         cmap='coolwarm')
    pyplot.pause(0.01)

def grid_positions(nrows, ncols, w=800, h=600, x0=50, y0=50, dx=20, dy=20):
    # Compute window geometries for a grid layout
    pos = []
    for r in range(nrows):
        for c in range(ncols):
            x = x0 + c*(w + dx)
            y = y0 + r*(h + dy)
            pos.append((x, y, w, h))
    return pos


def start_mp(nrows=1, ncols=2,**kwargs):
    global mp
    start_needed=False
    if not "mp" in globals():
        start_needed=True
    if start_needed:
        app = qtw.QApplication.instance()
        if app is None:
            app = qtw.QApplication([])
        mp = MultiViewport(nrows, ncols)
        mp.resize(1200, 800)
    mp.show()
    return mp

def start_vp():
    global vp,vp_mp
    is_health=False
    if "vp" in globals():
        try:
            vp.clear()
            vp.render()
            is_health=True
        except Exception as e: # noqa: BLE001
            logger.debug(f"vp was not healthy {e}")
    if not is_health:
        vp_mp = MultiViewport(nrows=1,ncols=1)
        vp_mp.setGeometry(100, 100, 600, 600)
        vp=vp_mp[0,0]
    vp_mp.show()
    return vp

def mplot(mesh: sf.mesh.Mesh, **fields):
    """
    mesh: skfem.Mesh
    fields: named arrays, e.g. omega=omega, ux=ux, sigma=sigma
    """
    # skfem stores triangles as shape (3, nelems)
    pts = mesh.p.T
    cells = mesh.t.T
    # PyVista wants a flat array: [3, i0, i1, i2, 3, j0, j1, j2, ...]
    cell_data = np.hstack(
        [np.insert(c, 0, 3) for c in cells]
    )
    pv_mesh = pv.UnstructuredGrid(
        cell_data,
        np.full(len(cells), pv.CellType.TRIANGLE),
        pts
    )
    for name, arr in fields.items():
        pv_mesh.point_data[name] = arr
    plotter = start_mp()[0,0]
    plotter.add_mesh(pv_mesh, scalars=next(iter(fields.keys())))
    plotter.show()
    return pv_mesh

def qtplot(uc,scale=None, show_edges=False, **kwargs):
    fill_uc_defaults(uc)
    if not hasattr(uc, 'mp'):
        start_mp(ncols=1)
        uc.mp=mp[0,0]
    just_mesh=False
    coords=uc.basis.doflocs
    if not hasattr(uc,'S') or uc.S is None or np.isnan(uc.S).any():
        sz=np.zeros(coords.shape[1])
        just_mesh=True
        p_title='mesh'
    else:
        p_title='warping'
        max_disp = max(uc.S.max(),-uc.S.min())
        # Apply scaled displacement to mesh
        if scale==None or scale<0:
            x_range = max(coords[0])-min(coords[0])
            y_range = max(coords[1])-min(coords[1])
            max_dim = max(x_range, y_range)
            if scale==None:
                scaler=0.1
            else:
                scaler=-scale
            target_disp = scaler * max_dim
            scale = target_disp / max_disp if max_disp > 0 else 1.0
        sz=scale*uc.S
    mesh=sf_to_pyvista(uc,sz)
    if getattr(uc,'cell_ids',np.zeros(0,dtype=int)).shape[0]>0:
        mesh=mesh.extract_cells(uc.cell_ids)
        mesh=mesh.remove_unused_points()
    try:
        uc.mp.clear()
    except AttributeError as e:
        logger.debug(f"First run {e}")
    if uc.vtk_tessellate>0:
        smooth_mesh = tessellate(mesh,max_n_subdivide=uc.vtk_tessellate)
        if show_edges==None:
            show_edges=False
    else:
        smooth_mesh=mesh
        if show_edges==None:
            show_edges=True
    if just_mesh:
        points = np.column_stack((coords.T, sz))
        uc.mp.add_mesh(smooth_mesh,
                       scalars=None,
                       show_scalar_bar=False,
                       show_edges=show_edges)
        uc.mp.add_text(f"""{uc.name} {mesh.n_points} points""",
                       font_size=12)
        uc.mp.add_points(points,
                   color="red",
                   point_size=8,
                   render_points_as_spheres=True)
    else:
        limit = max(abs(sz.min()), abs(sz.max()))
        uc.mp.add_mesh(smooth_mesh,
                       cmap="coolwarm",
                       clim=[-limit, limit],
                       scalars="warping",
                       scalar_bar_args={"title": f"{p_title} for {uc.name}"},
                       show_edges=show_edges)
        uc.mp.show_bounds(
            grid='back',
            location='outer',
            ticks='both',
            xtitle=f'X[{uc.units}]',
            ytitle=f'Y[{uc.units}]',
            fmt="%.0f",
            ztitle=p_title
        )
        uc.mp.add_text(f"""{uc.name} {mesh.n_points} points
scale={scale:.4G}, max warping={max_disp:.4G}
""", font_size=12)
    if getattr(uc,'show_cell_ids',False):
        centers = mesh.cell_centers().points
        labels = np.arange(mesh.n_cells).astype(str)
        uc.mp.add_point_labels(
            centers,
            labels,
            point_size=20,
            font_size=12,
            text_color="yellow",
            shape=None
            )
    def pick_cell_callback(picked):
        cell_ids=getattr(uc,'cell_ids',np.zeros(0,dtype=int))
        uc.cell_ids=np.append(cell_ids,picked.cell_id)
        qtplot(uc)
    if getattr(uc,'pick_cells',False):
        uc.mp.disable_picking()
        uc.mp.enable_cell_picking(
            callback=pick_cell_callback,
            through=False,        # pick only front-most cell
            show_message=False,   # Press R to toggle selection tool
            style='wireframe'     # highlight picked cell
            )
    uc.mp.view_xy()
    uc.mp.camera.elevation = 180
    uc.mp.camera.up = (0, 1, 0)
    uc.mp.reset_camera()
    uc.mp.render()
    return (scale)
def wrapped_init(self, *args, **kwargs):
    return globals()['orig_init'](self, *args, **kwargs)
def no_op(*args, **kwargs):
    pass
"""
orig_init = sf.ElementLineP2.__init__
sf.ElementLineP2.__init__ = wrapped_init
sf.ElementLineP2.__init__=object.__init__
orig_mesh_post_init=sf.Mesh.__post_init__
sf.Mesh.__post_init__=no_op
sf.Mesh.__post_init__=orig_mesh_post_init
"""
def mass(u, v, w):
    return sf.helpers.dot(u, v)

def solve_warping(uc):
    uc.t_basis=sf.Basis(uc.t_mesh, uc.elem)
    mapping_src=uc.basis.mesh.mapping()
    if hasattr(mapping_src,'bndelem'):
        uc.t_basis.mesh.mapping().bndelem=mapping_src.bndelem
    # Stiffness matrix: ∫ grad(v)·grad(u) dA
    A = sf.asm(sfmp.laplace, uc.t_basis)
    # boundary condition
    def bc(v, w):
        x, y = w.x[0], w.x[1]
        nx, ny = w.n[0], w.n[1]
        g = x * ny - y * nx
        return g * v
    b = sf.asm(bc, uc.t_basis.boundary())
    mass_normalization=False
    if mass_normalization:
        u = sf.solve(A, b)
        M = sf.asm(mass, uc.t_basis)
        ones = np.ones_like(u)
        m = (u @ M @ ones) / (ones @ M @ ones)
        u -= m
        norm2=u @ M @ u
        if norm2> 1e-4*uc.sp["area"]:
            u /= np.sqrt(norm2)
        uc.S = u
    else:
        # Fix the constant at random point, scale later
        D = uc.t_basis.split_indices()[0][[0]]
        A, b = sf.enforce(A, b,D=D)
        uc.S = sf.solve(A, b)
    uc.A=A

def solve_bending(uc):
    p=np.vstack([np.linspace(0,uc.L,uc.b_nelem+1)])
    t=np.vstack([np.arange(uc.b_nelem),np.arange(1,uc.b_nelem+1)],
                dtype=np.int32)
    mesh=sf.MeshLine1(p,t)
    uc.b_basis=sf.Basis(mesh, uc.b_elem())
    @sf.LinearForm
    def a(u, w):
        return uc.E*uc.sp['ic'][0] * u.grad4
    @sf.LinearForm
    def l(v, w):
        return uc.q * v
    K = sf.asm(a, uc.b_basis)
    f = sf.asm(l, uc.b_basis)
    D = uc.b_basis.get_dofs(lambda x: np.isclose(x[0], 0)).all()
    K, f = sf.enforce(K, f, D=D, x=0.0)
    uc.b_S=sf.solve(K, f)
"""
solve_bending(uc)
"""
def sp(uc):
    """
    Parameters
    ----------
    uc : types.SimpleNamespace
        use case, this routine fills dict sp using
        section properties with similar namings as in
        https://sectionproperties.readthedocs.io/
    """
    sp={}
    uc.sp=sp
    @sf.Functional
    def i_area(w):
      return 1
    sp["area"]=area=i_area.assemble(uc.basis)
    @sf.Functional
    def i_cx(w):
      return w['x'][0]
    cx=i_cx.assemble(uc.basis)/area
    @sf.Functional
    def i_cy(w):
      return w['x'][1]
    cy=i_cy.assemble(uc.basis)/area
    @sf.Functional
    def i_xx(w):
      return (w['x'][1]-cy)**2
    ixx=i_xx.assemble(uc.basis)
    @sf.Functional
    def i_yy(w):
      return (w['x'][0]-cx)**2
    iyy=i_yy.assemble(uc.basis)
    @sf.Functional
    def i_xy(w):
      return (w['x'][0]-cx)*(w['x'][1]-cy)
    ixy=i_xy.assemble(uc.basis)
    sp["c"]=[cx,cy]
    sp["ic"]=[ixx,iyy,ixy]
    uc.t_mesh=uc.basis.mesh.translated([-cx,-cy])
    solve_warping(uc)
    @sf.Functional
    def i_xw(w):
       return w['uh']*w['x'][1]
    xw=i_xw.assemble(uc.t_basis, uh=uc.t_basis.interpolate(uc.S))
    @sf.Functional
    def i_yw(w):
       return w['uh']*w['x'][0]
    yw=i_yw.assemble(uc.t_basis, uh=uc.t_basis.interpolate(uc.S))
    scx = yw/iyy
    scy = xw/ixx
    @sf.Functional
    def i_w(w):
       return w['uh']
    iw=i_w.assemble(uc.t_basis, uh=uc.t_basis.interpolate(uc.S))
    @sf.Functional
    def i_ww(w):
       return w['uh']**2
    iww=i_ww.assemble(uc.t_basis, uh=uc.t_basis.interpolate(uc.S))
    gamma=iww-iw*iw/area-scy*xw+scx*yw
    sp["gamma"]=gamma
    # optimise order as uc.A is sparse matrix
    sp["j"]=ixx+iyy-(uc.S@(uc.A@uc.S))
    sp["sc"]=[cx+scx,cy+scy]
    inertia=np.zeros((3,3))
    @sf.Functional
    def i_0_0(w):
       return w['x'][0]**2+w['x'][1]**2
    inertia[0,0]=i_0_0.assemble(uc.t_basis)
    @sf.Functional
    def i_1_1(w):
       return w['x'][1]**2
    inertia[1,1]=i_1_1.assemble(uc.t_basis)
    @sf.Functional
    def i_1_2(w):
       return -w['x'][0]*w['x'][1]
    inertia[2,1]=inertia[1,2]=i_1_2.assemble(uc.t_basis)
    @sf.Functional
    def i_2_2(w):
       return w['x'][0]**2
    inertia[2,2]=i_2_2.assemble(uc.t_basis)
    sp['inertia']=inertia

def report_sp(uc):
    if not hasattr(uc,'sp'):
        return
    fill_uc_defaults(uc)
    scale=uc.mesh_scale
    m4=scale**4
    m6=scale**6
    print(f'''Section properties for {uc.profile}
  using {uc.name}, {uc.basis.N} DOFs, {uc.basis.X.shape[1]} point integration
  area={uc.sp['area']/(scale**2):.4G}
  c=[{uc.sp['c'][0]/scale:.4G}, {uc.sp['c'][1]/scale:.4G}]
  ic=[{uc.sp['ic'][0]/m4:.4G},\
 {uc.sp['ic'][1]/m4:.4G},\
 {uc.sp['ic'][2]/m4:.4G}]
  sc=[{uc.sp['sc'][0]/scale:.4G}, {uc.sp['sc'][1]/scale:.4G}]
  gamma={uc.sp['gamma']/m6:.4G}
  j={uc.sp['j']/m4:.4G}''')

def deep_getattr(obj, path, suffix='-',default=''):
    # path: "a.b.c"
    for name in path.split('.'):
        # dict key
        if isinstance(obj, dict) and name in obj:
            obj = obj[name]
            continue
        try:
            obj = getattr(obj, name)
        except AttributeError:
            return default
    return f"{obj}{suffix}"



def fill_uc_defaults(uc):
    if not hasattr(uc,'profile'):
        uc.profile='Profile info not available'
    if not hasattr(uc,'name'):
        if hasattr(uc,'basis'):
            uc.name=(f'{type(uc.basis.mesh).__name__}, '
                f'{type(uc.basis.elem).__name__}')
        else:
            uc.name=type(uc.elem).__name__.split('Element')[-1]
    if not hasattr(uc,'json_filename'):
        model=deep_getattr(uc,'model.name').lower()
        mesh=deep_getattr(uc,'basis.mesh.__class__.__name__')
        elem=deep_getattr(uc,'elem.__class__.__name__')
        N=deep_getattr(uc,'basis.dofs.N')
        uc.json_filename=f'gen/{model}{mesh}{elem}{N}mesh.json'
    if not hasattr(uc,'S'):
        uc.S=None
    if not hasattr(uc,'mesh_scale'):
        uc.mesh_scale=1
    if not hasattr(uc,'vtk_tessellate'):
        uc.vtk_tessellate=4
    if not hasattr(uc,'units'):
        match uc.mesh_scale:
            case 1:
                uc.units='m'
            case 10:
                uc.units='dm'
            case 100:
                uc.units='cm'
            case 1000:
                uc.units='mm'
            case _:
                uc.units='?'
    if not hasattr(uc,'L'):
        uc.L=2
    if not hasattr(uc,'E'):
        uc.E=210E9
    if not hasattr(uc,'b_nelem'):
        uc.b_nelem=1
    if not hasattr(uc,'b_elem'):
        uc.b_elem=sf.ElementLineHermite
    if not hasattr(uc,'q') and hasattr(uc,'sp'):
        uc.q=0.8*uc.E*uc.sp['ic'][0]/(uc.L**3)# to get L/10 for cantilever

def refine_uc(src: types.SimpleNamespace,
              times: int)->types.SimpleNamespace:
    uc=copy.copy(src)
    m=src.basis.mesh
    mesh=(type(m))(m.p,m.t).refined(times)
    uc.basis=sf.Basis(mesh,src.elem)
    sp(uc)
    report_sp(uc)
    return uc

def test_elements(models=None,
                  etypes=None,
                  mesh_sizes=None
                  ):
    if etypes is None:
        etypes = [sf.ElementTriP2]
    if models is None:
        models = list(Model)
    mp_global = globals().get("mp")
    if gmsh_plot:
        gmsh_slot=1
    else:
        gmsh_slot=0
    mesh_scale=1
    if not do_tsplot:
        pyplot.close('all')
    if not do_qtplot and not gmsh_plot and mp_global is not None:
        mp_global.close()
        mp_global=None
    r=gmsh_slot
    c=0
    for model in models:
        ucs=[types.SimpleNamespace(elem=et()) for et in etypes]
        if len(ucs)==1 and mesh_sizes!=None and len(mesh_sizes)>1:
            for _ in range(1,len(mesh_sizes)):
                ucs.append(copy.deepcopy(ucs[0]))
        rows = max(2,math.ceil((len(ucs) * (len(models)+gmsh_slot))/ 2))
        if do_qtplot or gmsh_plot:
            mp_global=start_mp(nrows=rows)
        if do_tsplot:
            fig = pyplot.figure(num='warping using skfem',clear=True)
            pyplot.tight_layout()
        for row,uc in enumerate(ucs):
            uc.model=model
            uc.mesh_scale=mesh_scale
            if mesh_sizes==None:
                ms=None
            else:
                ms=mesh_scale*mesh_sizes[row]
            fill_uc_defaults(uc)
            try:
                qtplot_scale=-0.1
                match model:
                    case Model.SQUARE:
                        qtplot_scale=-0.3
                        h=0.1
                        b=h
                        uc.profile=f'Square {h}'
                        uc.basis = rect_mesh(uc
                                      ,mesh_scale*h
                                      ,mesh_scale*b
                                      ,ms=ms)
                    case Model.CIRCLE:
                        qtplot_scale=-0.3
                        h=1
                        b=h
                        uc.profile=f'Circle {h}'
                        uc.basis = ellipse_mesh(uc
                                      ,mesh_scale*h
                                      ,mesh_scale*b
                                      ,ms=ms)
                    case Model.RECTANGLE:
                        h=0.1
                        b=0.01
                        uc.profile=f'Rectangle {h}x{b}'
                        uc.basis = rect_mesh(uc
                                      ,mesh_scale*h
                                      ,mesh_scale*b
                                      ,ms=ms)
                    case Model.U:
                        h=0.1
                        b=0.05
                        t=0.004
                        ri=0.004
                        uc.profile=f'U {h}x{b}x{t} ri={ri}'
                        uc.basis = u_mesh(uc
                                      ,mesh_scale*h
                                      ,mesh_scale*b
                                      ,mesh_scale*t
                                      ,mesh_scale*ri
                                      ,ms=ms)
                    case Model.RHS:
                        h=0.15
                        b=0.15
                        t=0.008
                        ri=0.008
                        uc.profile=f'RHS {h}x{b}x{t} ri={ri}'
                        uc.basis = rhs_mesh(uc
                                      ,mesh_scale*h
                                      ,mesh_scale*b
                                      ,mesh_scale*t
                                      ,mesh_scale*ri,
                                      ms=ms)
                    case _:
                        raise ValueError(f"model {model} is not supported")
                print(f'Model={uc.model}, '
                      f'nvertices={uc.basis.mesh.nvertices}, '
                      f'ms={uc.ms:.3G}')
                if do_tsplot:
                    uc.ax=fig.add_subplot(rows,
                                          2, r * 2 + c + 1,
                                          projection="3d")
                if mp_global is not None:
                    uc.mp=mp_global[r,c]
                if c==1:
                    c=0
                    r=r+1
                else:
                    c=1
                if (do_sp or do_qtplot or do_tsplot):
                    sp(uc)
                    if do_sp:
                        report_sp(uc)
                    if np.isnan(uc.S).any():
                        qtplot(uc)
                        print(f'Solution failed for {uc.name}')
                        continue
                    if do_qtplot:
                        qtplot(uc,scale=qtplot_scale)
                    print(f'{uc.name}: max_warping ='
                           f' {(uc.S.max()-uc.S.min())/2:.4G}')
                    if do_tsplot:
                        tsplot(uc)
            except Exception:# noqa: BLE001
                print(f'Exception for {uc}')
                traceback.print_exc()
                if hasattr(uc,'mp'):
                    qtplot(uc)
    return ucs


class MultiViewport(qtw.QWidget):
    def __init__(self, nrows=1, ncols=2):
        super().__init__()
        self.layout = qtw.QGridLayout(self)
        self.views = []
        self.ensure_item(nrows-1,ncols-1)

    def ensure_item(self,rn: int,cn: int):
        if rn < 0:
            raise ValueError(f"rn {rn!r} must >= 0")
        if cn < 0:
            raise ValueError(f"cn {cn!r} must >= 0")
        for r in range(len(self.views),rn+1):
            self.views.append([])
        row=self.views[rn]
        for c in range(len(row),cn+1):
            view = pyvistaqt.QtInteractor(self)
            view.add_camera_orientation_widget()
            view.view_xy()
            view.camera.up = (0, 1, 0)
            view.reset_camera()
            self.layout.addWidget(view, rn, c)
            row.append(view)

    # tuple indexing: win[r,c]
    def __getitem__(self, idx):
        r, c = idx
        self.ensure_item(r,c)
        return self.views[r][c]

def check_mesh(mesh: sf.Mesh):
    if not mesh.is_valid():
        vedo_plot_mesh(mesh,logging.WARNING)
        mesh.is_valid(raise_=True)

def vedo_plot_mesh(mesh: sf.Mesh,log_level=logging.DEBUG, show_labels=None):
    from vtk.util.numpy_support import numpy_to_vtk
    colors=["cyan","magenta","Yellow","Lime","Orange","Violet","Chartreuse"]
    vp=start_vp()
    if logger.isEnabledFor(log_level):
        sb=[]
        sb.append(f"vedo_plot_mesh: p{mesh.p.shape}")
    pts=get_pts(mesh)
    if show_labels==None:
        show_labels=(pts.shape[0]<50)
    cells = mesh.dofs.element_dofs.T
    vtk_pts = vtk.vtkPoints()
    vtk_array = numpy_to_vtk(
        pts, deep=False, array_type=vtk.VTK_FLOAT
    )
    vtk_pts.SetData(vtk_array)
    ugrids=[]
    for i,color in enumerate(colors):
        g=vtk.vtkUnstructuredGrid()
        g.SetPoints(vtk_pts)
        ugrids.append(g)
    mapping = {
        3: vtk.VTK_TRIANGLE,
        6: vtk.VTK_QUADRATIC_TRIANGLE,
        10: vtk.VTK_LAGRANGE_TRIANGLE
    }
    for i,cell in enumerate(cells):
        nverts = len(cell)
        ctype = mapping.get(nverts, vtk.VTK_POLYGON)
        match ctype:
            case vtk.VTK_LAGRANGE_TRIANGLE:
                vtk_cell=cell.copy()
                vtk_cell[[7, 8]] = vtk_cell[[8, 7]]
            case _:
                vtk_cell=cell
        g=ugrids[i%len(colors)]
        g.InsertNextCell(ctype, nverts, vtk_cell.astype(np.int64))
    match ctype:
        case vtk.VTK_TRIANGLE:
            pass
        case _:
            for i,color in enumerate(colors):
                smooth=tessellate(pv.UnstructuredGrid(ugrids[i]))
                ugrids[i]=smooth.cast_to_unstructured_grid()
    for i,color in enumerate(colors):
        vm=vedo.Mesh(ugrids[i])
        vm.alpha(0.2).c(color)
        vp.add_actor(vm.actor)
    for i, p in enumerate(mesh.p.T):
        x=mesh.p[0][i]
        y=mesh.p[1][i]
        if logger.isEnabledFor(log_level):
            txt=f"{i} ({x:.3G},{y:.3G})"
            sb.append(txt)
    if show_labels:
        labels = [str(i) for i in range(len(pts))]
        vp.add_point_labels(
        pts,
        labels,
        font_size=18,
        text_color="black",
        point_color="black",
        render_points_as_spheres=True,
        always_visible=True,
        )
        cell_centers = pts.T[:, mesh.t].mean(axis=1).T
        labels = np.arange(mesh.t.shape[1])
        vp.add_point_labels(
        cell_centers,
        labels,
        font_size=18,
        text_color="white",
        point_color="white",
        render_points_as_spheres=True,
        always_visible=True,
        )
        facet_points = get_facet_points(mesh)
        labels = np.arange(mesh.facets.shape[1])
        vp.add_point_labels(
        facet_points,
        labels,
        font_size=18,
        text_color="blue",
        point_color="blue",
        render_points_as_spheres=True,
        always_visible=True,
        )
    vp.reset_camera(render=True)
    if logger.isEnabledFor(log_level):
        sb.append(f"t{mesh.t.shape}")
        sb.append(str(mesh.t))
        sb.append(f"dofs.element_dofs{mesh.dofs.element_dofs.shape}")
        sb.append(str(mesh.dofs.element_dofs))
        sb.append(f"facets{mesh.facets.shape}")
        sb.append(str(mesh.facets))
        logger.log(log_level,"\n".join(sb))

def amg_solve(A,b,x,I,**kwargs):
    y = x.copy()
    y[I],ml=pyamg.solve(A,b,**kwargs)
    return y,ml

def get_material(mbs: exu.exudynCPP.MainSystem,
                 name: str
                 ) -> exu.exudynCPP.MaterialIndex:
    mi=mbs.GetMaterialNumber(name)
    if mi.GetIndex()!=-1:
        return mi
    match name:
        case "steel":
            return mbs.AddMaterial(
                {'materialType': 'SolidBasic',
                 'name': name,
                 'density': 7850,
              'youngsModulus': 2.1e11,
              'poissonsRatio': 0.3,
              'damping':
                  {'lawType': 'DampingRayleigh', 'alpha': 0, 'beta': 1e-4}})
        case _:
            raise ValueError(f"Unknown material: {name}")