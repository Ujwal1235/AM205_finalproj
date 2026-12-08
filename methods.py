import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar


class OptimizationMethod:

	def __init__(self, tol,a,b,function,max_eval=500):
		self.tol = tol
		self.a = a
		self.b = b
		self.f = function
		self.max_eval = max_eval

	def run(self):
		return 0


class GoldenSectionSearch(OptimizationMethod):
	def run(self):
		tau = (np.sqrt(5)-1)/2
		x1 = self.a + (1-tau)*(self.b-self.a)
		f1 = self.f(x1)
		x2 = self.a + tau*(self.b-self.a)
		f2 = self.f(x2)
		nfev = 1
		history = []

		while (self.b-self.a) > self.tol and nfev < self.max_eval:
			if (f1 > f2):
				self.a = x1
				x1=x2
				f1=f2
				x2 = self.a + tau*(self.b-self.a)
				f2 = self.f(x2)
				history.append((x2,f2))
			else:
				self.b = x2
				x2=x1
				f2=f1
				x1 = self.a+ (1-tau)*(self.b-self.a)
				f1 = self.f(x1)
				history.append((x1,f1))
			nfev +=1

		return (x1,f1,nfev,nfev,history) if f1 <= f2 else (x2,f2,nfev,nfev,history)


class SPI(OptimizationMethod):

	def parabolic_min(self,x,v,w,fx,fv,fw):

		denom= (x-v)*(x-w)*(w-v)

		if denom == 0: 
			return None
		r = (x-w)*(fx-fv)
		q = (x-v)*(fx-fw)
		p = (x-v)*q - (x-w)*r
		q = 2*(q-r)

		if q/denom <=0:
			return None
		if q > 0:
			p=-p

		return p,abs(q)



	def run(self):
		a,b = self.a,self.b
		x = (self.a+self.b)/2
		fa = self.f(a)
		fx = self.f(x)
		fb =  self.f(b)
		nfev = 3
		nfev_acc = None
		history = []

		while nfev < self.max_eval:

			p,q = self.parabolic_min(x,a,b,fx,fa,fb)
			u = x + p/q

			if u is None or not (a < u < b):
				break
			if abs(u-x) < self.tol:
				nfev_acc = nfev
				break

			fu = self.f(u)
			nfev+=1
			history.append((x,fx))

			if u < x:
				if fu <= fx:
					b,fb = x,fx
					x,fx = u,fu
				else:
					a,fa = u,fu
			else:
				if fu <= fx:
					a,fa = x,fx
					x,fx = u,fu
				else:
					b,fb = u,fu


		return x,fx,nfev,nfev_acc,history

class SVI(OptimizationMethod):

	def v_min(self,x,v,w,fx,fv,fw):
		#left slope

		if not v < x < w:
			return None

		ml = (fv-fx)/(x-v)
		mr = (fw-fv)/(w-v)
		m = max(ml,mr)

		if m <=0:
			return None

		return (v+w)/2 + (fv-fw)/(2*m)

	def run(self):
		a,b = self.a,self.b
		x = (self.a+self.b)/2
		fa = self.f(a)
		fx = self.f(x)
		fb =  self.f(b)
		history = []

		nfev = 3
		nfev_acc = None

		while nfev < self.max_eval:

			u = self.v_min(x,a,b,fx,fa,fb)
			history.append((x,fx))

			if u is None or not (a < u < b):
				break
			if abs(u-x) < self.tol:
				nfev_acc = nfev
				break

			fu = self.f(u)
			nfev+=1

			if u < x:
				if fu <= fx:
					b,fb = x,fx
					x,fx = u,fu
				else:
					a,fa = u,fu
			else:
				if fu <= fx:
					a,fa = x,fx
					x,fx = u,fu
				else:
					b,fb = u,fu


		return x,fx,nfev,nfev_acc,history



class Brent(OptimizationMethod):


	def run(self,delta=0.5):

		a,b = self.a,self.b
		num_iters = 0
		g= 1+(1-np.sqrt(5))/2
		sqrt_eps = np.sqrt(np.finfo(np.float64).eps)
		#initial points
		x = a + g*(self.b-self.a)
		v = a + g*(self.b-self.a)
		w = a + g*(self.b-self.a)
		fx= self.f(x)
		fv = fx
		fw = fx
		d=0
		e=0
		nfev = 1
		nfev_acc = None
		history = []

		while nfev < self.max_eval:
			mid = (a+b)/2
			t = sqrt_eps*abs(x) + self.tol/3

			history.append((x,fx))

			#Stopping criterion
			if abs(x-mid) <= 2*t - (b-a)/2:
				nfev_acc=nfev
				break

			golden = True
			#parabolic interpolation
			if abs(e) > t:
				p,q = self.parabolic_interp(x,v,w,fx,fv,fw)
				old_e,e = e,d

				if q > 0 and abs(p) < abs(0.5*q*old_e) and q*(a-x) < p < q*(b-x):
					golden = False
					d = p/q
					u=x+d
					if u-a <2*t or b-u < 2*t:
						d=t if mid >= x else -t

			if golden:
				if x >= mid:
					e = a-x
				else:
					e=b-x
				d=g*e

			u = x + (1 if d >= 0 else -1)*max(abs(d), t)
			fu = self.f(u)
			nfev += 1

			if fu <= fx:
				if u>= x:
					a=x
				else:
					b=x

				v,fv = w,fw
				w,fw = x,fx
				x,fx = u,fu
			else:
				if u < x: 
					a=u
				else:
					b=u

				if fu <= fw or w==x:
					v,fv = w,fw
					w,fw = u,fu
				elif fu <= fv or v == x or v == w:
					v,fv = u,fu

		return x,fx,nfev,nfev_acc,history



	def parabolic_interp(self,x,w,v,fx,fw,fv):
		 r = (x-w)*(fx-fv)
		 q = (x-v)*(fx-fw)
		 p = (x-v)*q - (x-w)*r
		 q = 2*(q-r)
		 if q > 0:
		 	p= -p
		 return p,np.abs(q)



