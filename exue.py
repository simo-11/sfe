"""
Created on Mon Nov 30 18:33:30 2026

@author: simon
"""
import exudyn as exu#noqa
import exudyn.itemInterface as exui
import numpy as np#noqa

import cc

cc.log_version(globals())
def static_clamped(profile:cc.Profile
                    ,M=(21.2,0,0)
                    ,F=(0,0,0)
                    ,L:float=2
                    ,n_elements:int=1
                    ,nodes_in_element:int=2
                    ,fixed_dofs:range=range(9)):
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
    nGround = mbs.AddNode(exui.NodePointGround(referenceCoordinates=[0,0,0]))
    mGround = mbs.AddMarker(exui.MarkerNodeCoordinate
                            (nodeNumber=nGround, coordinate=0))
    n0 = mbs.AddNode(exui.NodePointSlope23())
    for i in fixed_dofs: #clamped: position and both slopes
        mbs.AddObject(exui.ObjectConnectorCoordinate(markerNumbers=[mGround,
                      mbs.AddMarker
                      (exui.MarkerNodeCoordinate
                       (nodeNumber=n0, coordinate=i))]))
    rc_base=(0,0, 0,1,0, 0,0,1)
    for k in range(n_elements):
        rcx=L*(k+1)/n_elements
        n1_coordinates=(rcx,)+rc_base
        n1 = mbs.AddNode(exui.NodePointSlope23(
            referenceCoordinates=n1_coordinates))
        if nodes_in_element == 3:
            nm_coordinates=(((n0+n1)/2),)+rc_base
            nm = mbs.AddNode(exui.NodePointSlope23(
            referenceCoordinates=nm_coordinates))
            node_numbers=[n0,nm,n1]
        else:
            node_numbers=[n0,n1]
        bn=mbs.AddObject(exui.ObjectANCFBeam(nodeNumbers=node_numbers,
                                     length=L/n_elements, sectionData=section))
        n0 = n1
    mBody = mbs.AddMarker(exui.MarkerBodyRigid(bodyNumber=bn,
                                          localPosition=[0,0,0]))
    if M:
        mbs.AddLoad(exui.LoadTorqueVector(markerNumber=mBody,
                                loadVector=M))
    if F:
        mbs.AddLoad(exui.LoadForceVector(markerNumber=mBody,
                                     loadVector=F))
    mbs.Assemble()
    mbs.SolveStatic()
    k=section.stiffnessMatrix
    r_dis=mbs.GetNodeOutput(n1,
                      exu.OutputVariableType.Displacement)
    r_rot=mbs.GetNodeOutput(n1,
                      exu.OutputVariableType.Rotation)
    expected_d=(f'[{F[0]*L/k[0,0]:8.3} '
                f'{F[1]*L**3/k[4,4]+F[1]*L/k[2,2]:8.3} '
                f'{F[2]*L**3/k[5,5]+F[2]*L/k[1,1]:8.3}]'
                )
    expected_r=f'[{M[0]/k[3,3]*L:8.3}]'
    mbs_d=np.array2string(r_dis,
                      formatter={"float_kind": lambda x: f"{x:8.3}"})
    mbs_r=np.array2string(r_rot,
                      formatter={"float_kind": lambda x: f"{x:8.3}"})
    print(f'{'Expected about':15} {expected_d} {expected_r}')
    print(f'{'got':15} {mbs_d} {mbs_r}')
    return mbs
"""
profile=cc.RhsProfile(0.2,0.1,0.008)
test_static_torsion(profile,L = 2,nElements = 4,M=21.2)
"""