# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 18:33:30 2026

@author: simon
"""
import time
import types
import cc
import itertools
import numpy as np
import skfem as sf
import exudyn as exu
import exudyn.itemInterface as exui

def test_static_torsion():
    sc=exu.SystemContainer()
    mbs=sc.AddSystem()
    L = 2; nElements = 4; M = 21.2
    G=80e9;J=4.15e-9
    section = exu.BeamSection()
    section.stiffnessMatrix = np.diag(
        [1e5, 1e4, 1e4, G*J, 100, 100]) #EA, GA_y, GA_z, GJ, EI_y, EI_z
    section.massPerLength = 1
    section.inertia = 0.01*np.eye(3)
    nGround = mbs.AddNode(exui.NodePointGround(referenceCoordinates=[0,0,0]))
    mGround = mbs.AddMarker(exui.MarkerNodeCoordinate
                            (nodeNumber=nGround, coordinate=0))
    n0 = mbs.AddNode(exui.NodePointSlope23
                     (referenceCoordinates=[0,0,0, 0,1,0, 0,0,1]))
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
    # expected about 0.1
    print(f'{mbs.GetNodeOutput(n1,
                          exu.OutputVariableType.Rotation)[0]:.23}')
"""
test_static_torsion()
"""