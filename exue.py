"""
Created on Mon Nov 30 18:33:30 2026

@author: simon
"""
import exudyn as exu#noqa
import exudyn.itemInterface as exui
import numpy as np

import cc

cc.log_version(globals())
def static_clamped(profile:cc.Profile
                    ,M=(21.2,0,0)
                    ,F=(0,0,0)
                    ,L:float=2
                    ,beam_type:cc.BeamType=cc.BeamType.ANCF
                    ,n_elements:int=1
                    ,nodes_in_element:int=2
                    ):
    """
    Builds mbs system using given parameters
    Dofs at node n0 are constrained to zero and moment of M
    and Force of F are applied at other end.
    Expected results are based on small displacement beam theory
    """
    if nodes_in_element not in (2, 3):
        raise ValueError("nodes_in_element must be 2 or 3 but was"
                         f" {nodes_in_element}")
    sc=exu.SystemContainer()
    mbs=sc.AddSystem()
    section = profile.get_exu_section(mbs)
    sectionGeometry = profile.get_exu_sectionGeometry()
    if not isinstance(beam_type, cc.BeamType):
        beam_type = cc.BeamType(beam_type)
    match beam_type:
        case 1|cc.BeamType.ANCF:
            node_type=exui.NodePointSlope23
            element_type=exui.ObjectANCFBeam
            rc_base=(0,0, 0,1,0, 0,0,1)
            visualization=exui.VObjectANCFBeam(
                sectionGeometry=sectionGeometry
                )
        case 2|cc.BeamType.GE:
            node_type=exui.NodeRigidBodyEP
            element_type=exui.ObjectBeamGeometricallyExact
            rc_base=(0,0,1, 0,0,0)
            visualization=exui.VObjectBeamGeometricallyExact(
                sectionGeometry=sectionGeometry
                )
    nGround = mbs.AddNode(exui.NodePointGround(referenceCoordinates=[0,0,0]))
    mGround = mbs.AddMarker(exui.MarkerNodeCoordinate
                            (nodeNumber=nGround, coordinate=0))
    n0_coordinates=(0,)+rc_base
    n0 = mbs.AddNode(node_type(referenceCoordinates=n0_coordinates))
    match beam_type:
        case cc.BeamType.ANCF:
            for i in range(9): #clamped: position and both slopes
                mbs.AddObject(exui.ObjectConnectorCoordinate
                          (markerNumbers=[mGround,
                      mbs.AddMarker
                      (exui.MarkerNodeCoordinate
                       (nodeNumber=n0, coordinate=i))]))
        case cc.BeamType.GE:
            mbs.AddObject(exui.GenericJoint
                          (markerNumbers=[
                              mbs.AddMarker(exui.MarkerNodeRigid(
                                  nodeNumber=nGround)),
                          mbs.AddMarker(exui.MarkerNodeRigid
                                        (nodeNumber=n0))])) #clamped
    e_size=L/n_elements
    for k in range(n_elements):
        rcx=(k+1)*e_size
        n1_coordinates=(rcx,)+rc_base
        n1 = mbs.AddNode(node_type(
            referenceCoordinates=n1_coordinates))
        if nodes_in_element == 3:
            nm_coordinates=(((n0+n1)/2),)+rc_base
            nm = mbs.AddNode(node_type(
            referenceCoordinates=nm_coordinates))
            node_numbers=[n0,nm,n1]
        else:
            node_numbers=[n0,n1]
        bn=mbs.AddObject(element_type(nodeNumbers=node_numbers,
                                     length=L/n_elements,
                                     sectionData=section,
                                     visualization=visualization))
        n0 = n1
    mBody = mbs.AddMarker(exui.MarkerBodyRigid(bodyNumber=bn,
                          localHT=exu.HT(translation=[e_size/2,0,0])))
    if any(M):
        mbs.AddLoad(exui.LoadTorqueVector(markerNumber=mBody,
                                loadVector=M))
    if any(F):
        mbs.AddLoad(exui.LoadForceVector(markerNumber=mBody,
                                     loadVector=F))
    ss=exu.SimulationSettings()
    if n_elements>50:
       ss.linearSolver.solverType=exu.LinearSolverType.EigenSparse
    mbs.Assemble()
    mbs.SolveStatic(ss)
    k=section.stiffnessMatrix
    r_dis=mbs.GetNodeOutput(n1,
                      exu.OutputVariableType.Displacement)
    r_rot=mbs.GetNodeOutput(n1,
                      exu.OutputVariableType.Rotation)
    expected_d=(f'[{F[0]*L/k[0,0]:10.3} '
                f'{F[1]*L**3/(3*k[5,5])+F[1]*L/k[1,1]:10.3} '
                f'{F[2]*L**3/(3*k[4,4])+F[2]*L/k[2,2]:10.3}]'
                )
    expected_r=(f'[{M[0]/k[3,3]*L:10.3} '
                f'{F[2]*L**2/(2*k[4,4]):10.3} '
                f'{F[1]*L**2/(2*k[5,5]):10.3}]'
                )
    mbs_d=np.array2string(r_dis,
                      formatter={"float_kind": lambda x: f"{x:10.3}"})
    mbs_r=np.array2string(r_rot,
                      formatter={"float_kind": lambda x: f"{x:10.3}"})
    print(f'{'Expected about':15} {expected_d} {expected_r}')
    print(f'{beam_type:15} {mbs_d} {mbs_r}')
    return mbs
"""
r_p=cc.RhsProfile(0.2,0.1,0.008)
r_t_a=static_clamped(r_p,L = 2,n_elements = 4,M=(21.2,0,0))
r_t_a.SolutionViewer()
u_p=cc.UProfile(0.1,0.05,0.004)
u_t_a=static_clamped(u_p,L = 2,n_elements = 4,M=(21.2,0,0))
u_t_a.SolutionViewer()
u_bz_a=static_clamped(u_p,L = 2,n_elements = 4,M=(0,0,0),F=(0,10e3,0))
u_bz_a.SolutionViewer()
"""