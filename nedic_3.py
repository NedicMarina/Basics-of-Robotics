import sys
import numpy as np
import vtk
import matplotlib.pyplot as plt
import vtk_visualizer as vis
#import br_lectures as br
from hocook import hocook
from planecontact import planecontact
from mobrobsim import mobrobsimanimate, set_goal, set_map
from scipy import ndimage
from PIL import Image
from camerasim import CameraSimulator
from skimage import feature
from skimage.transform import hough_line, hough_line_peaks


class work_piece:
    def __init__(self, scene, size_xyz, color_rgb):
      
        self.actor = vis.cube(size_xyz[0], size_xyz[1], size_xyz[2])
        self.actor.GetProperty().SetColor(color_rgb[0], color_rgb[1], color_rgb[2])
        scene.add_actor(self.actor)

    def set_pose(self, TWS):
        vis.set_pose(self.actor, TWS)
    

# TASK 0
class tool():
    def __init__(self, scene):
        s = scene	
        self.finger_width = 0.04
        self.finger1 = vis.cube(self.finger_width, 0.04, 0.08)
        s.add_actor(self.finger1)
        self.finger2 = vis.cube(self.finger_width, 0.04, 0.08)
        s.add_actor(self.finger2)
        self.palm = vis.cube(0.240, 0.04, 0.01)
        s.add_actor(self.palm)
        self.wrist = vis.cylinder(0.015, 0.02)
        s.add_actor(self.wrist)
    
    def set_configuration(self, g, TGS):			
        x =  ( g/2 + self.finger_width/2 )
        TF1G = np.identity(4)
        TF1G[:3,3] = np.array([-x, 0.0, -0.04])
        TF1S = TGS @ TF1G
        vis.set_pose(self.finger1, TF1S)
        TF2G = np.identity(4)
        TF2G[:3,3] = np.array([x, 0.0, -0.04])	
        TF2S = TGS @ TF2G
        vis.set_pose(self.finger2, TF2S)
        TPG = np.identity(4)
        TPG[:3,3] = np.array([0, 0, -0.085])
        TPS = TGS @ TPG
        vis.set_pose(self.palm, TPS)
        TWG = np.block([[rotx(np.pi/2), np.array([[0.0], [0], [-0.1]])], [np.zeros((1, 3)), 1]])
        TWS = TGS @ TWG
        vis.set_pose(self.wrist, TWS)

# Funkcije za rotacije oko osi x, y, z
# q je kut u radijanima
def rotx(q):
    c = np.cos(q)
    s = np.sin(q)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    
def roty(q):
    c = np.cos(q)
    s = np.sin(q)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

def rotz(q):
    c = np.cos(q)
    s = np.sin(q)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def set_floor(s, size):
    floor = vis.cube(size[0], size[1], 0.01)
    TFS = np.identity(4)
    TFS[2,3] = -0.005
    vis.set_pose(floor, TFS)
    s.add_actor(floor)


# TASK 1
class robot():
    def __init__(self, scene):
        #kinematic parameters:
        q = np.zeros(6) #initial joint angles
        d = np.array([0, 0, 0, 0.37-0.025, 0, 0.07+0.08+0.03])
        a = np.array([0, 0.215, 0.0, 0, 0, 0])
        al = np.array([-np.pi/2, 0, np.pi/2, -np.pi/2, np.pi/2, 0])

        self.DH = np.stack((q, d, a, al), 1)
    
        s = scene

        
        # Base.
        self.base = vis.cube(0.170, 0.170, 0.170)
        s.add_actor(self.base)	

        # Link 1.
        self.link1 = vis.cube(0.155, 0.17, 0.15)
        s.add_actor(self.link1)	
        
        #Link 2, 
        self.link2 = vis.cube(0.260, 0.150, 0.13)
        s.add_actor(self.link2)	

        #Link 3...
        
        self.link3 = vis.cube(0.155, 0.15, 0.150)
        s.add_actor(self.link3)	

        #Link 4...

        self.link4 = vis.cube(0.130, 0.270, 0.100) 
        s.add_actor(self.link4)
        
        #Link 5...

        self.link5 = vis.cube(0.05, 0.05, 0.070) 
        s.add_actor(self.link5)

        # Tool.
        self.tool = tool(s)

        
    def set_configuration(self, q, g, T0S):
        d = self.DH[:,1]
        a = self.DH[:,2]
        al = self.DH[:,3]
        
        # Base.
        TB0 = np.identity(4)
        TB0[2,3] = -0.170 
        TBS = T0S @ TB0
        vis.set_pose(self.base, TBS) 

        # Link 1.
        
        T10 = dh(q[0], d[0], a[0], al[0]) 
        T1S = T0S @ T10
        TL11 = np.identity(4)
        #TL11[1,3] =
        #TL11[:3,:3] = 	
        TL1S = T1S @ TL11
        vis.set_pose(self.link1, TL1S)
        
        #Link 2
        
        T21 = dh(q[1], d[1], a[1], al[1])
        T2S = T1S @ T21
        TL22 = np.identity(4)
        TL22[0,3] =  -0.13 # pomak u x 
        TL22[2,3] = 0.14 # pomak u z
        TL2S = T2S @ TL22
        vis.set_pose(self.link2, TL2S)
        
        #Link 3...
        
        T32 = dh(q[2], d[2], a[2], al[2]) 
        T3S = T2S @ T32
        TL33 = np.identity(4)
        #TL33[2,3] = 
        TL3S = T3S @ TL33
        vis.set_pose(self.link3, TL3S)
        
        #Link 4...

        T43 = dh(q[3], d[3], a[3], al[3]) 
        T4S = T3S @ T43
        TL44 = np.identity(4)
        TL44[1,3] = 0.160 -0.025
        TL4S = T4S @ TL44
        vis.set_pose(self.link4, TL4S)
        
        #Link 5...

        T54 = dh(q[4], d[4], a[4], al[4]) 
        T5S = T4S @ T54
        TL55 = np.identity(4)
        TL55[2,3] = 0.035
        TL5S = T5S @ TL55
        vis.set_pose(self.link5, TL5S) 
        
        # Link 6...
        T65 = dh(q[5], d[5], a[5], al[5])
        T6S = T5S @ T65	
        self.tool.set_configuration(g, T6S)

        return T6S	

    

def dh(q, d, a, al):

    #Define cq, sq, ca, sa and T
    cq = np.cos(q)
    sq = np.sin(q)
    ca = np.cos(al)
    sa = np.sin(al)
    T = np.array([[cq, -sq*ca, sq*sa, a*cq],
        [sq, cq*ca, -cq*sa, a*sq],
        [0, sa, ca, d],
        [0, 0, 0, 1]])
    return T
    return T

def task1(q):
    # Scene.
    s = vis.visualizer()

    # Axes.
    axes = vtk.vtkAxesActor()
    axes.SetTotalLength(1.5, 1.5, 1.5)
    s.add_actor(axes)

    # Floor.
    set_floor(s, [1, 1])
    
    # Robot.
    T0S = np.identity(4) 
    #T0S[2,3] = 0
    T0S[2,3] = 0.255  
    
    TWG = np.identity(4)
    TWG[:3, 3] = np.array([0.0, 0.0, 0.05])
    rob = robot(s)
    rob.set_configuration(q, 0.06, T0S)
    T6S = rob.set_configuration(q, 0.06, T0S)
    print("Homogena transformacija alata u odnosu na scenu (T6S):", T6S)
    
    # Work Piece
    wp = work_piece(s, size_xyz=(0.06, 0.06, 0.10), color_rgb=(0.70, 0.10, 0.20))

    TWG = np.identity(4)
    TWG[:3, 3] = np.array([0.0, 0.0, 0.05]) 
    TWS = T6S @ TWG
    wp.set_pose(TWS)
    print("Homogena transformacija objekta s kojim se radi u odnosu na scenu (TWS):", TWS)

    # Render scene.
    s.run()	

# TASK 2


def invkin(DH, T60, solution):
    
    d = DH[:,1]
    a = DH[:,2]
    al = DH[:,3]

    
    p = T60 @ np.expand_dims(np.array([0, 0, -d[5], 1]), 1)
    x = p[0]
    y = p[1]
    z = p[2]
    r = p[:3].T @ p[:3] # x^2 + y^2 + z^2 # r je kvadrat udaljenosti točke p od ishodišta baze

    #q1, q2, q3 - polozaj
    #q4, q5, q6 - orijentacija

    q = np.zeros(6)

    sq3brojnik = r - a[1]**2 - d[3]**2
    sq3nazivnik = 2*a[1]*d[3]*np.sin(al[2])

    sq3 = sq3brojnik / sq3nazivnik

    if sq3 > 1:
        sq3 = 1
    if sq3 < -1:
        sq3 = -1

    delta = 1.0 - sq3**2
    if delta < 0.0:
        delta = 0.0

    if abs(sq3) < 1e-12:
        q3_1=0
        q3_2=np.pi
    else:
        sqrtDelta = np.sqrt(delta)
        u_plus = (1 + sqrtDelta) / sq3
        u_minus = (1 - sqrtDelta) / sq3
        q3_1 = 2 * np.arctan(u_plus)
        q3_2 = 2 * np.arctan(u_minus)

    if solution[0]==0:
        q[2] = q3_1
    else:
        q[2] = q3_2

    c3 = np.cos(q[2])
    s3 = np.sin(q[2])

    f1=d[3]*np.sin(al[2])*s3+a[2]*c3+a[1]
    f2=a[2]*np.cos(al[1])*s3-d[3]*np.cos(al[1])*np.sin(al[2])*c3-d[3]*np.sin(al[1])*np.cos(al[2])-np.sin(al[1])*d[2]
    f3=a[2]*np.sin(al[1])*s3-d[3]*np.sin(al[1])*np.sin(al[2])*c3+d[3]*np.cos(al[1])*np.cos(al[2])+np.cos(al[1])*d[2]

    g1 = np.sqrt(x**2 + y**2) 

    A = g1+f1
    B = 2*f2
    C = g1 - f1
    #kvadratna jednadžba A*u2^2+B*u2+C=0
    D2 = B**2 - 4*A*C #diskriminanta
    if D2 < 0: D2 = 0
    sqrtD2 = np.sqrt(D2)

    u2_plus = (-B + sqrtD2) / (2*A)
    u2_minus = (-B - sqrtD2) / (2*A)

    q2_1 = 2 * np.arctan(u2_plus)
    q2_2 = 2 * np.arctan(u2_minus)

    if solution[1]==0:
        q[1] = q2_1
    else:
        q[1] = q2_2 

    if solution[1]==0:
        q[1] = 2 * np.arctan(u2_plus)
    else:
        q[1] = 2 * np.arctan(u2_minus)
    
    
    c2 = np.cos(q[1])
    s2 = np.sin(q[1])

    g1_r = c2*f1 - s2*f2 +a[0]
    g2 = np.cos(al[0])*(f1*s2 + f2*c2) - np.sin(al[0])*(f3+d[1])

    s = y * g1_r - x * g2
    c = x * g1_r + y * g2
    q[0] = np.arctan2(s, c)

    
    T10 = dh(q[0], d[0], a[0], al[0])
    T21 = dh(q[1], d[1], a[1], al[1])
    T32 = dh(q[2], d[2], a[2], al[2])
    T30 = T10 @ T21 @ T32
    R30 = T30[:3,:3]
    R60 = T60[:3,:3]
    R63 = R30.T @ R60
    
    c5 = R63[2,2]
    q[4] = np.arccos(c5)
    if solution[2] == 1:
        q[4] = -q[4]
    s5 = np.sin(q[4])
    if np.abs(s5) > 1e-10:
        q[3] = np.arctan2(R63[1,2]/s5, R63[0,2]/s5)
        q[5] = np.arctan2(-R63[2,1]/s5, R63[2,0]/s5)
    else:
        c46 = R63[0,0]
        s46 = R63[0,1]
        q46 = np.arctan2(s46, c46)
        q[3] = q46
        q[5] = 0
    
    return q
    
def task2(solution):
    TTS = np.identity(4)
    TTS[0,3]=0.4	
    TTS[2,3] = 0.05
    TTS[1,3] = -0.2
    
    # Scene
    s = vis.visualizer()
    axes = vtk.vtkAxesActor()
    axes.SetTotalLength(1.5, 1.5, 1.5)
    s.add_actor(axes)

    # Floor.
    set_floor(s, [1, 1])
    
    # Target object.
    target = vis.cube(0.04, 0.02, 0.08) #change size
    vis.set_pose(target, TTS)
    s.add_actor(target)	

    # Robot.
    T0S = np.identity(4)
    T0S[2,3] = 0.170+0.085 
    TWG = np.identity(4)
    TWG[:3, 3] = np.array([0.0, 0.0, -0.25]) 
    T6T = np.identity(4)
    T6T[:3,:3] = roty(np.pi)
    T60 = np.linalg.inv(T0S) @ TTS @ T6T
    rob = robot(s)
    q = invkin(rob.DH, T60, solution)
    rob.set_configuration(q, 0.04, T0S)
    
    # Render scene.
    s.run()
  
# TASK 3
# TASK 3

class simulator:
    def __init__(self, robot, Qc):
        self.timer_count = 0
        self.robot = robot
        self.Qc = Qc
        self.trajW = []
        self.T0S = np.identity(4)
        self.T0S[2, 3] = 0.170 + 0.085

    def execute(self, iren, event):
        T6S = self.robot.set_configuration(
            self.Qc[:, self.timer_count % self.Qc.shape[1]],
            0.03,
            self.T0S
        )
        self.trajW.append(T6S)
        iren.GetRenderWindow().Render()
        self.timer_count += 1


def task3():
    # Scene
    s = vis.visualizer()

    # Floor
    set_floor(s, [2, 2])

    # Robot
    rob = robot(s)

    # Robot velocity and acceleration limits
    dqgr = np.pi * np.ones((1, 6))
    ddqgr = 10 * np.pi * np.ones((1, 6))

    q_home = np.array([0, 0, 0, np.pi/2, np.pi/2, 0])

    

    T60_1 = np.identity(4)
    T60_1[:3, :3] = roty(np.pi)
    T60_1[:3, 3] = np.array([0.304, 0.220, 0.08])
    q1 = invkin(rob.DH, T60_1, [1, 1, 0])

    T60_2 = T60_1.copy()
    T60_2[:3, 3] = np.array([0.3095-0.03, 0.3095-0.03, 0.08])
    q2 = invkin(rob.DH, T60_2, [1, 1, 0])

    T60_3 = T60_1.copy()
    T60_3[:3, 3] = np.array([0.220, 0.304, 0.08])
    q3 = invkin(rob.DH, T60_3, [1, 1, 0])

    T60_4 = T60_1.copy()
    T60_4[:3, 3] = np.array([0.1605, 0.3095-0.03, 0.08])
    q4 = invkin(rob.DH, T60_4, [1, 1, 0])

    T60_5 = T60_1.copy()
    T60_5[:3, 3] = np.array([0.136, 0.220, 0.08])
    q5 = invkin(rob.DH, T60_5, [1, 1, 0])

    T60_6 = T60_1.copy()
    T60_6[:3, 3] = np.array([0.1605, 0.1605, 0.08])
    q6 = invkin(rob.DH, T60_6, [1, 1, 0])

    T60_7 = T60_1.copy()
    T60_7[:3, 3] = np.array([0.220, 0.136, 0.08])
    q7 = invkin(rob.DH, T60_7, [1, 1, 0])

    T60_8 = T60_1.copy()
    T60_8[:3, 3] = np.array([0.3095-0.03, 0.1605, 0.08])
    q8 = invkin(rob.DH, T60_8, [1, 1, 0])

    T60_9 = T60_1.copy()
    T60_9[:3, 3] = np.array([0.304, 0.220, 0.08])
    q9 = invkin(rob.DH, T60_9, [1, 1, 0])


    T60_10 = T60_1.copy()
    T60_10[:3,3] = np.array([0.3122, 0.2472, 0.08]); q10 = invkin(rob.DH, T60_10, [1,1,0]) 
    T60_11 = T60_1.copy()
    T60_11[:3,3] = np.array([0.3254, 0.2740, 0.08])
    #T60_1[:3,3] = np.array([0.25, -0.2, 0.2])
    q11 = invkin(rob.DH, T60_11, [1,1,0])  
    T60_11_up = T60_1.copy()
    T60_11_up[:3,3] = np.array([0.3254, 0.2740, 0.2]);  q11_up = invkin(rob.DH, T60_11_up, [1,1,0])
    T60_12_up = T60_1.copy()
    T60_12_up[:3,3] = np.array([0.3337, 0.2871, 0.2]);        q12_up = invkin(rob.DH, T60_12_up, [1,1,1])
    T60_12 = T60_1.copy()
    T60_12[:3,3] = np.array([0.3337, 0.2871, 0.08]); q12 = invkin(rob.DH, T60_12, [1,1,1])
    T60_13 = T60_1.copy()
    T60_13[:3,3] = np.array([0.3010, 0.2914, 0.08]); q13 = invkin(rob.DH, T60_13, [1,1,1])
    T60_14 = T60_1.copy()
    T60_14[:3,3] = np.array([0.2811,0.2902, 0.08]); q14 = invkin(rob.DH, T60_14, [1,1,1])
    T60_15 = T60_1.copy()
    T60_15[:3,3] = np.array([0.2689, 0.2917, 0.08]); q15 = invkin(rob.DH, T60_15, [1,1,1])
    T60_15_up = T60_1.copy()
    T60_15_up[:3,3] = np.array([0.2689, 0.2917, 0.2]); q15_up = invkin(rob.DH, T60_15_up, [1,1,1])
    T60_16_up = T60_1.copy()
    T60_16_up[:3,3] = np.array([0.2689, 0.2917, 0.2]); q16_up = invkin(rob.DH, T60_16_up, [1,1,0])
    T60_16 = T60_1.copy()
    T60_16[:3,3] = np.array([0.2689, 0.2917, 0.08]); q16 = invkin(rob.DH, T60_16, [1,1,0])
    T60_17 = T60_1.copy()
    T60_17[:3,3] = np.array([0.2605, 0.3057, 0.08]); q17 = invkin(rob.DH, T60_17, [1,1,0])
    T60_17_up = T60_1.copy()
    T60_17_up[:3,3] = np.array([0.2605, 0.3057, 0.2]); q17_up = invkin(rob.DH, T60_17_up, [1,1,0])
    T60_18_up = T60_1.copy()
    T60_18_up[:3,3] = np.array([0.2100, 0.3034, 0.2]); q18_up = invkin(rob.DH, T60_18_up, [0,1,0])
    T60_18 = T60_1.copy()
    T60_18[:3,3] = np.array([0.2100, 0.3034, 0.08]); q18 = invkin(rob.DH, T60_18, [0,1,0])
    T60_19 = T60_1.copy()
    T60_19[:3,3] = np.array([0.2493, 0.3263, 0.08]); q19 = invkin(rob.DH, T60_19, [0,1,0])
    T60_19_up = T60_1.copy()
    T60_19_up[:3,3] = np.array([0.2493, 0.3263, 0.2]); q19_up = invkin(rob.DH, T60_19_up, [0,1,0])
    T60_20_up = T60_1.copy()
    T60_20_up[:3,3] = np.array([0.3142, 0.1797, 0.2]); q20_up = invkin(rob.DH, T60_20_up, [1,1,0]) 
    T60_20 = T60_1.copy()
    T60_20[:3,3] = np.array([0.3142, 0.1797, 0.08]); q20 = invkin(rob.DH, T60_20, [1,1,0])
    T60_21 = T60_1.copy()
    T60_21[:3,3] = np.array([0.2887, 0.1686, 0.08]); q21 = invkin(rob.DH, T60_21, [1,1,0])
    T60_22 = T60_1.copy()
    T60_22[:3,3] = np.array([0.305, 0.1756, 0.08]); q22 = invkin(rob.DH, T60_22, [1,1,0])
    T60_22_up = T60_1.copy()
    T60_22_up[:3,3] = np.array([0.305, 0.1756, 0.2]); q22_up = invkin(rob.DH, T60_22_up, [1,1,0])
    T60_23_up = T60_1.copy()
    T60_23_up[:3,3] = np.array([0.2747, 0.1578, 0.2]); q23_up = invkin(rob.DH, T60_23_up, [1,1,1])
    T60_23 = T60_1.copy()
    T60_23[:3,3] = np.array([0.2747, 0.1578, 0.08]); q23 = invkin(rob.DH, T60_23, [1,1,1])
    T60_24 = T60_1.copy()
    T60_24[:3,3] = np.array([0.2761,0.1286, 0.08]); q24 = invkin(rob.DH, T60_24, [1,1,1])  
    T60_24_up = T60_1.copy()
    T60_24_up[:3,3] = np.array([0.2761,0.1286, 0.2]); q24_up = invkin(rob.DH, T60_24_up, [1,1,1])  
    T60_25_up = T60_1.copy()
    T60_25_up[:3,3] = np.array([0.2779, 0.1142, 0.2]); q25_up = invkin(rob.DH, T60_25_up, [1,1,0]) 
    T60_25 = T60_1.copy()
    T60_25[:3,3] = np.array([0.2779, 0.1142, 0.08]); q25 = invkin(rob.DH, T60_25, [1,1,0])
    T60_26 = T60_1.copy()
    T60_26[:3,3] = np.array([0.2318,0.1364, 0.08]); q26 = invkin(rob.DH, T60_26, [1,1,0]) 
    T60_27 = T60_1.copy()
    T60_27[:3,3] = np.array([0.1651,0.1183,0.08]); q27 = invkin(rob.DH, T60_27, [1,1,0])
    T60_28 = T60_1.copy()
    T60_28[:3,3] = np.array([0.1468,0.1075,0.08]); q28 = invkin(rob.DH, T60_28, [1,1,0])
    T60_28_up = T60_1.copy()
    T60_28_up[:3,3] = np.array([0.1468,0.1075,0.2]); q28_up = invkin(rob.DH, T60_28_up, [1,1,0])
    T60_29_up = T60_1.copy()
    T60_29_up[:3,3] = np.array([0.1567,0.1622,0.2]); q29_up = invkin(rob.DH, T60_29_up, [1,1,1])    
    T60_29 = T60_1.copy()
    T60_29[:3,3] = np.array([0.1567,0.1622,0.08]); q29 = invkin(rob.DH, T60_29, [1,1,1])
    T60_30 = T60_1.copy()
    T60_30[:3,3] = np.array([0.1379,0.1064,0.08]); q30 = invkin(rob.DH, T60_30, [1,1,1])
    T60_31 = T60_1.copy()
    T60_31[:3,3] = np.array([0.1439, 0.1181, 0.08]); q31 = invkin(rob.DH, T60_31, [1, 1, 1])
    T60_31_up = T60_1.copy()
    T60_31_up[:3,3] = np.array([0.1439, 0.1181, 0.2]); q31_up = invkin(rob.DH, T60_31_up, [1, 1, 1])
    T60_32_up = T60_1.copy()
    T60_32_up[:3,3] = np.array([0.1473, 0.1764, 0.2]); q32_up = invkin(rob.DH, T60_32_up, [1, 1, 0])
    T60_32 = T60_1.copy()
    T60_32[:3,3] = np.array([0.1473, 0.1764, 0.08]); q32 = invkin(rob.DH, T60_32, [1, 1, 0])
    T60_33 = T60_1.copy()
    T60_33[:3,3] = np.array([0.0840,0.1876,0.08]); q33 = invkin(rob.DH, T60_33, [1,1,0])
    T60_34 = T60_1.copy()
    T60_34[:3,3] = np.array([0.1362,0.2376,0.08]); q34 = invkin(rob.DH, T60_34, [1,1,0])
    T60_35 = T60_1.copy()
    T60_35[:3,3] = np.array([0.1138,0.3087,0.08]); q35 = invkin(rob.DH, T60_35, [1,1,0])
    T60_35_up = T60_1.copy()
    T60_35_up[:3,3] = np.array([0.1138,0.3087,0.2]); q35_up = invkin(rob.DH, T60_35_up, [1,1,0])    
    T60_36_up = T60_1.copy()
    T60_36_up[:3,3] = np.array([0.1949,0.3057,0.2]); q36_up = invkin(rob.DH, T60_36_up, [0,1,1]) 
    T60_36 = T60_1.copy()
    T60_36[:3,3] = np.array([0.1949,0.3057,0.08]); q36 = invkin(rob.DH, T60_36, [0,1,1])




    # Q matrica waypointa
    Q = np.stack((q_home, q1,q2,q3,q4, q5, q6, q7, q8, q9, q10, 
                  q11, q11_up, q12_up, q12, q13, q14, q15, q15_up,
                    q16_up, q16, q17, q17_up, q18_up, q18, q19, q19_up,
                  q20, q20_up, q21, q22, q22_up, q23_up, q23, q24, 
                  q24_up, q25_up,  q25, q26, q27, q28, q28_up, q29_up,
                 q29, q30, q31, q31_up, q32_up, q32, q33, q34, q35, q35_up, q36_up, q36,  q_home), 1)

    # Time step
    Ts = 0.01
    Qc, dQc, ddQc, tc = hocook(Q, dqgr, ddqgr, Ts)

    plt.plot(tc,Qc[0,:],tc,Qc[1,:],tc,Qc[2,:],tc,Qc[3,:],tc,Qc[4,:],tc,Qc[5,:]) #kutovi
    plt.show()
    plt.plot(tc,dQc[0,:],tc,dQc[1,:],tc,dQc[2,:],tc,dQc[3,:],tc,dQc[4,:],tc,dQc[5,:]) #brzine
    plt.show()
    plt.plot(tc,ddQc[0,:],tc,ddQc[1,:],tc,ddQc[2,:],tc,ddQc[3,:],tc,ddQc[4,:],tc,ddQc[5,:]) #ubrzanja
    plt.show()
    # Create animation callback.
    sim = simulator(rob, Qc)

    # Start animation.
    s.run(animation_timer_callback=sim.execute)

    trajW = np.array(sim.trajW)     # ovo su T6S kroz vrijeme

    trajW = np.array(sim.trajW)
    tool_tip_W = trajW[:,:3,3]

    ax = plt.axes(projection='3d')
    ax.plot3D(tool_tip_W[:,0], tool_tip_W[:,1], tool_tip_W[:,2], 'b')
    plt.show()

    # Display plane contact.
    n_board = np.array([0, 0, 1])
    d_board = 0.255 + 0.08
    board_draw = planecontact(tool_tip_W, n_board, d_board)

    fig, ax = plt.subplots(1, 1)
    ax.plot(board_draw[:,0], board_draw[:,1], 'b.')
    ax.axis('equal')
    plt.show()

    return tool_tip_W


def main():
    #task0()
    #task1([0, np.pi/2, -np.pi/2, 0, 0, 0])
    #task2([0, 1, 0])
    task3()


if __name__ == '__main__':
    main()