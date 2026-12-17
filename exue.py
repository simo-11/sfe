"""
Created on Mon Nov 30 18:33:30 2026

@author: simon
"""
import exudyn as exu#noqa
import exudyn.itemInterface as exui
import numpy as np#noqa

import cc

cc.log_version(globals())
def test_static_torsion(profile:cc.Profile,
                        M=21.2,L=2,nElements=1):
    sc=exu.SystemContainer()
    mbs=sc.AddSystem()
    section = profile.get_exu_section(mbs)
    nGround = mbs.AddNode(exui.NodePointGround(referenceCoordinates=[0,0,0]))
    mGround = mbs.AddMarker(exui.MarkerNodeCoordinate
                            (nodeNumber=nGround, coordinate=0))
    n0 = mbs.AddNode(exui.NodePointSlope23())
    for i in range(9): #clamped: position and both slopes
        mbs.AddObject(exui.ObjectConnectorCoordinate(markerNumbers=[mGround,
                      mbs.AddMarker
                      (exui.MarkerNodeCoordinate
                       (nodeNumber=n0, coordinate=i))]))
    for k in range(nElements):
        n1 = mbs.AddNode(exui.NodePointSlope23(
            referenceCoordinates=[L*(k+1)/nElements,0,0, 0,1,0, 0,0,1]))
        bn=mbs.AddObject(exui.ObjectANCFBeam(nodeNumbers=[n0,n1],
                                     length=L/nElements, sectionData=section))
        n0 = n1
    mBody = mbs.AddMarker(exui.MarkerBodyRigid(bodyNumber=bn,
                                          localPosition=[0,0,0]))
    mbs.AddLoad(exui.LoadTorqueVector(markerNumber=mBody,
                                loadVector=[M,0,0]))
    mbs.Assemble()
    mbs.SolveStatic()
    k=section.stiffnessMatrix
    expected=M/k[3,3]*L
    print(f'Expected about {expected:.3} and got '
        f'{mbs.GetNodeOutput(n1,
                          exu.OutputVariableType.Rotation)[0]:.3}'
          )
    return mbs
"""
profile=cc.RhsProfile(0.2,0.1,0.008)
test_static_torsion(profile,L = 2,nElements = 4,M=21.2)
"""