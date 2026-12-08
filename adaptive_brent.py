from methods import Brent
import numpy as np

class AdaptiveBrent(Brent):


	def quad_error(self,points,z,fz):

		(x1,f1),(x2,f2),(x3,f3) = points
		d1,d2,d3= x1-z,x2-z,x3-z

		if not d1 < d2 < d3:
			return float('-inf')

		c1 = (f2-f1)/(d2-d1)
		c2 = ((f3-f2)/(d3-d2)-c1)/(d3-d1)

		return abs((f1-fz)-c1*d1+c2*d1*d2)



	def v_inter_asym(self, l1, l2, r1, r2, x, fx):

		if l1 is None or l2 is None or r1 is None or r2 is None:
			return None

		xl1,fl1=l1
		xl2,fl2=l2
		xr1,fr1=r1
		xr2,fr2 =r2

		if not xl2 <xl1 < x < xr1 < xr2:
			return None

		ml = (fl1-fl2)/(xl1-xl2)
		mr = (fr1-fr2)/(xr1-xr2)

		if not ml < 0 < mr: 
			return None

		cl = (fl1-fx)-ml*(xl1-x)
		cr = (fr1-fx)-mr*(xr1-x)

		uV = x + (cr-cl)/(ml-mr)

		if not xl1 < uV < xr1:
			return None

		EV = abs(max(cl,cr))

		if x-xl2 <= xr2-x:
			points = (l2,l1,r1)
		else:
			points = (l1,r1,r2)

		EP = self.quad_error(points[:3],x,fx)

		return uV,EV,EP

	def v_inter_sym(self, l1, l2, r1, r2, x, fx):
		if l1 is None or r1 is None:
			return None

		l,fl = l1
		r,fr = r1

		if not l < x < r:
			return None

		ml = (fl-fx)/(x-l) # pos magnitude
		mr = (fr-fx)/(r-x)

		m = max(ml,mr)

		if m <=0 or min(ml,mr) < 0:
			return None

		uV = (l+r)/2 + (fl-fr)/(2*m)
		held = [p for p in (l2,r2) if p is not None]

		if not held:
			return None

		z,fz = min(held,key=lambda p: abs(p[0]-x))

		if z in (l,x,r):
			return None

		EV = abs(m*(abs(z-uV)-abs(x-uV))-(fz-fx))
		EP = self.quad_error([l1,(x,fx),r1],z,fz)

		return uV,EV,EP


	def stopping_criterion(self,x,a,b,tol,sqrt_eps):
		mid = (a+b)/2
		tol1 = sqrt_eps*abs(x) + tol/3
		tol2 = 2*tol1
		return abs(x-mid) <= tol2 - 0.5*(b-a)

	def objective_gap(self, l1, l2, r1, r2, x, fx):
		if any(p is None for p in (l1, l2, r1, r2)):
			return None

		xl1,fl1=l1
		xl2,fl2=l2
		xr1,fr1=r1
		xr2,fr2 =r2

		if not xl2 <xl1 < x < xr1 < xr2:
			return None

		ml = (fl1-fx)/(x-xl1)
		mr = (fr1-fx)/(xr1-x)

		Ml = (fl2-fl1)/(xl1-xl2)
		Mr = (fr2-fr1)/(xr2-xr1)

		if not (0 <= ml <= Ml and 0 <= mr <= Mr):
			return None

		dl = mr*(Ml-ml)*(x-xl1)/(Ml+mr) if Ml+mr > 0 else 0.0
		dr = ml*(Mr-mr)*(xr1-x)/(Mr+ml) if Mr+ml > 0 else 0.0

		return max(dl, dr)


	def run(self,delta=0.5,use_objective_criterion=False):
		a,b = self.a,self.b
		num_iters = 0
		g= 1+(1-np.sqrt(5))/2
		sqrt_eps = np.sqrt(np.finfo(np.float64).eps)
		#initial points
		x = a + g*(self.b-self.a)
		v = a + g*(self.b-self.a)
		w = a + g*(self.b-self.a)
		fx = self.f(x)
		fv = fx
		fw = fx
		d=0
		e=0
		nfev = 1
		nfev_acc = None
		sqrt_eps = np.sqrt(np.finfo(np.float64).eps)
		history = []

		#For the asymmetric interpolation case
		l1,l2,r1,r2 = None,None,None,None

		while nfev < self.max_eval:

			mid = (a+b)/2
			
			t = sqrt_eps*abs(x)+self.tol/3

			history.append((x,fx))

			#Stopping criterion
			if use_objective_criterion:
				res = self.objective_gap(l1, l2, r1, r2, x, fx)
				if res != None and res < self.tol:
					break
			else:
				if self.stopping_criterion(x,a,b,self.tol,sqrt_eps):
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

				#Check V-shaped interpolation
				for interp in (self.v_inter_asym, self.v_inter_sym):
					result = interp(l1,l2,r1,r2,x,fx)

					if result is None:
						continue

					uV,EV,EP = result

			
					if (EV < delta*EP and a+2*t < uV < b -2*t) and t < abs(uV-x) < 0.5*abs(old_e):
						golden = False
						d = uV-x
						break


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
					l2,l1 = l1,(x,fx)
				else:
					b=x
					r2,r1 = r1,(x,fx)

				v,fv = w,fw
				w,fw = x,fx
				x,fx = u,fu
			else:
				if u < x: 
					a=u
					l2,l1 = l1,(u,fu)
				else:
					b=u
					r2,r1 = r1,(u,fu)

				if fu <= fw or w==x:
					v,fv = w,fw
					w,fw = u,fu
				elif fu <= fv or v == x or v == w:
					v,fv = u,fu

		return x,fx,nfev,nfev_acc,history