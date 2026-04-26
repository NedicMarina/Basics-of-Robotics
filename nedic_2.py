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
		q = np.zeros(6) 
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



	#c2 = np.cos(q[1])
	#s2 = np.sin(q[1])

	#c3 = np.cos(q[2])
	#s3 = np.sin(q[2])

	#f1=d[3]*np.sin(al[2])*s3+a[2]*c3+a[1]
	#f1=a[1]+d[3]*np.sin(al[2])*s3
	#f2=a[2]*np.cos(al[1])*s3-d[3]*np.cos(al[1])*np.sin(al[2])*c3-d[3]*np.sin(al[1])*np.cos(al[2])-np.sin(al[1])*d[2]
	#f3=a[2]*np.sin(al[1])*s3-d[3]*np.sin(al[1])*np.sin(al[2])*c3+d[3]*np.cos(al[1])*np.cos(al[2])+np.cos(al[1])*d[2]
	
	#k1 = f1**2+f2**2+f3**2
	#nakon uvrstavanja
	#k1 = a[1]**2 + d[3]**2 + 2*a[1]*d[3]*np.sin(al[2])*s3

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

	########
	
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
	TTS[0,3]= 0.2
	TTS[1,3] = 0.4
	TTS[2,3] = 0.3
	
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

	
def main():
	#task0()
	#task1([np.pi/2, -np.pi/2, np.pi/2, 0, 0, -np.pi/2])
	#task1([0, 0, np.pi/2, 0, 0, 0])
	#task1([0, 0, 0, 0, -np.pi/2, np.pi/2])
	#task1([0, 0, 0, np.pi/2, np.pi/2, 0])
	task2([1, 1, 1])
	#task3()


if __name__ == '__main__':
    main()

