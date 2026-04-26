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
		TF1G[:3,3] = np.array([-x, 0.0, -0.715])
		TF1S = TGS @ TF1G
		vis.set_pose(self.finger1, TF1S)
		TF2G = np.identity(4)
		TF2G[:3,3] = np.array([x, 0.0, -0.715])	
		TF2S = TGS @ TF2G
		vis.set_pose(self.finger2, TF2S)
		TPG = np.identity(4)
		TPG[:3,3] = np.array([0, 0, -0.76])
		TPS = TGS @ TPG
		vis.set_pose(self.palm, TPS)
		TWG = np.block([[rotx(np.pi/2), np.array([[0.0], [0], [-0.775]])], [np.zeros((1, 3)), 1]])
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
		q = np.zeros(6)
		d = np.array([0, 0, 0, 0.270, 0, 0.90])
		a = np.array([0, 0.260, 0.0, 0, 0, 0])
		al = np.array([-np.pi/2, 0, np.pi/2, -np.pi/2, np.pi/2, 0])

		self.DH = np.stack((q, d, a, al), 1)
	
		s = scene

		
		# Base.
		#self.base = vis.cylinder(0.025, 0.05)
		self.base = vis.cube(0.170, 0.170, 0.170)
		s.add_actor(self.base)	

		# Link 1.
		#self.link1 = vis.cylinder(0.025, 0.05)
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
		#TB0[:3,:3] = rotx(np.pi/2)
		TB0[2,3] = -0.245 
		TBS = T0S @ TB0
		vis.set_pose(self.base, TBS) 

		# Link 1.
		
		T10 = dh(q[0], d[0], a[0], al[0]) 
		T1S = T0S @ T10
		TL11 = np.identity(4)
		TL11[1,3] = 0.0745 
		#TL11[:3,:3] = rotx(np.pi/2)	
		TL1S = T1S @ TL11
		vis.set_pose(self.link1, TL1S)
		
        #Link 2
		
		T21 = dh(q[1], d[1], a[1], al[1])
		T2S = T1S @ T21
		TL22 = np.identity(4)
		TL22[0,3] =  -0.180 # pomak u x
		#TL22[1,3] = 0.03 # pomak u y
		TL22[2,3] = 0.140 # pomak u z
		TL2S = T2S @ TL22
		vis.set_pose(self.link2, TL2S)
		
		#Link 3...
		
		T32 = dh(q[2], d[2], a[2], al[2]) 
		T3S = T2S @ T32
		TL33 = np.identity(4)
		TL33[2,3] = -0.03 #
		TL3S = T3S @ TL33
		vis.set_pose(self.link3, TL3S)
		
        #Link 4...

		T43 = dh(q[3], d[3], a[3], al[3]) 
		T4S = T3S @ T43
		TL44 = np.identity(4)
		TL44[1,3] = 0.09
		TL4S = T4S @ TL44
		vis.set_pose(self.link4, TL4S)
		
        #Link 5...

		T54 = dh(q[4], d[4], a[4], al[4]) 
		T5S = T4S @ T54
		TL55 = np.identity(4)
		TL55[2,3] = 0.08 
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
	T0S[2,3] = 0.285
	rob = robot(s)
	rob.set_configuration(q, 0.06, T0S)
	T6S = rob.set_configuration(q, 0.06, T0S)
	print("Homogena transformacija alata u odnosu na scenu (T6S):", T6S)
	
    # Work Piece
	wp = work_piece(s, size_xyz=(0.06, 0.06, 0.10), color_rgb=(0.70, 0.10, 0.20))

	TWG = np.identity(4)
	TWG[:3, 3] = np.array([0.0, 0.0, -0.68]) 
	TWS = T6S @ TWG
	wp.set_pose(TWS)
	print("Homogena transformacija objekta s kojim se radi u odnosu na scenu (TWS):", TWS)

	#T6W = T6S @ np.linalg.inv(TWS)
	#print("Homogena transformacija alata u odnosu na objekt (T6W):", T6W)

    # Render scene.
	s.run()	

def main():
	#task0()
	#task1([np.pi/2, -np.pi/2, np.pi/2, 0, 0, -np.pi/2])
	#task1([0, 0, np.pi/2, 0, 0, 0])
	task1([0, 0, 0, 0, -np.pi/2, np.pi/2])
	#task1([0, 0, 0, np.pi/2, -np.pi/2, np.pi/2])


if __name__ == '__main__':
    main()