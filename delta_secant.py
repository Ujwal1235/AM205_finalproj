import numpy as np
from methods import OptimizationMethod


class Delta_Secant(OptimizationMethod):
    def objective_gap(self, P, k, lo, hi):

        x, fx = P[k]

        # Construct secant line in centered coordinates
        def secant(i, j):

            if i < 0 or j >= len(P):
                return None

            xi, fi = P[i]
            xj, fj = P[j]

            m = (fj-fi)/(xj-xi)
            c = (fi-fx)-m*(xi-x)

            return m,c

        # Compute minimum of piecewise-linear lower bound
        def lower_bound(a,b,lines):

            if a == b == 0:
                return 0.0

            lines = [L for L in lines if L is not None]

            if not lines:
                return float('-inf')

            candidates = [a,b]

            if len(lines) == 2:

                m1,c1 = lines[0]
                m2,c2 = lines[1]

                if m1 != m2:
                    u = (c2-c1)/(m1-m2)

                    if a < u < b:
                        candidates.append(u)

            return min(
                max(m*u+c for m,c in lines)
                for u in candidates
            )
            # Lower bound to the left of x
        left = lower_bound(lo-x, 0,[secant(k-2,k-1), secant(k,k+1)])
        # Lower bound to the right of x
        right = lower_bound(0, hi-x,[secant(k-1,k), secant(k+1,k+2)])

        return max(0,-min(left,right))


    def run(self, objective=True):
        history =[]
        a,b = self.a,self.b
        P = [(a,self.f(a)), (b,self.f(b))]
        nfev = 2
        nfev_acc = None
        while True:
            P.sort()

            # Best evaluated point
            k = min(range(len(P)),key=lambda i: P[i][1])

            # Keep at most two points on each side
            P = P[max(0,k-2):k+3]
            k = min(k,2)

            x,fx = P[k]

            lo = P[max(0,k-1)][0]
            hi = P[min(len(P)-1,k+1)][0]

            # Left secant bound
            if k >= 2:

                l2,fl2 = P[k-2]
                l1,fl1 = P[k-1]

                ml = (fl1-fl2)/(l1-l2)

                if ml < 0:
                    lo = max(lo,min(x,l1+(fx-fl1)/ml))

            # Right secant bound
            if k+2 < len(P):

                r1,fr1 = P[k+1]
                r2,fr2 = P[k+2]

                mr = (fr2-fr1)/(r2-r1)

                if mr > 0:
                    hi = min(hi,max(x,r1+(fx-fr1)/mr))



            history.append((x,fx))

            # Stopping criterion
            if objective:
                if self.objective_gap(P,k,lo,hi) <= self.tol:
                    nfev_acc=nfev
                    break
            else:
                if max(x-lo,hi-x) <= self.tol:
                    break

            if nfev >= self.max_eval:
                break

            # Midpoint of optimality interval
            u = (lo+hi)/2

            # Avoid evaluating an existing point
            if any(u == p[0] for p in P):
                u += (hi-lo)/128

            if not lo < u < hi:
                break

            if any(u == p[0] for p in P):
                break

            P.append((u,self.f(u)))
            nfev += 1



        return x,fx,nfev,nfev_acc,history


