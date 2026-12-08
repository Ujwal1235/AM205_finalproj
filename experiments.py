import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from methods import *
from delta_secant import Delta_Secant
from adaptive_brent import AdaptiveBrent
import time


c = 0.3

def huber(x, delta=0.01):
    d = abs(x-c)
    if d <= delta:
        return d**2/(2*delta)
    return d-delta/2


convex_functions = [
    ("Quadratic",
     lambda x: (x-c)**2, (-1,1), c),

    ("Quartic",
     lambda x: (x-c)**4, (-1,1), c),

    ("Sixth Power",
     lambda x: (x-c)**6, (-1,1), c),

    ("Absolute Value",
     lambda x: abs(x-c), (-1,1), c),

    ("Asymmetric V",
     lambda x: 2*abs(x-c)+(x-c), (-1,1), c),

    ("Rounded V",
     lambda x: (x-c)**2 / (np.sqrt((x-c)**2+1e-6)+1e-3), (-1,1), c),

    ("Fractional Power",
     lambda x: abs(x-c)**1.5, (-1,1), c),

    ("Exponential V",
     lambda x: np.expm1(abs(x-c)), (-1,1), c),

    ("Elastic Net",
     lambda x: abs(x-c)+(x-c)**2, (-1,1), c),

    ("Maximum of Quadratics",
     lambda x: max((x-c)**2+(x-c),
                   (x-c)**2-2*(x-c)), (-1,1), c),

    ("Huber",
     huber, (-1,1), c),

    ("Log Cosh",
     lambda x: np.log1p(2*np.sinh((x-c)/2)**2), (-1,1), c),

    ("Rastrigin Local",
     lambda x: (x-c)**2+20*np.sin(np.pi*(x-c))**2,
     (c-0.2,c+0.19), c)
]

nonconvex_functions = [
    ("Nonconvex Fractional Power",
     lambda x: abs(x-c)**0.5, (-1,1), c),

    ("Inverted Gaussian",
     lambda x: -np.expm1(-(x-c)**2), (-1,1), c),

    ("Mifflin",
     lambda x: max(-np.sin(np.pi*(x-c)/2),
                   2*np.sin(np.pi*(x-c)/4)**2),
     (-0.6,1), c)
]

orseau_functions = [
    ("Asymmetric V - Wide",
     lambda x: max(-x, 2*x),
     (-0.01, 100), 0),

    ("Square Root",
     lambda x: np.sqrt(1+x**2),
     (-1000, 900), 0),

    ("Entropy",
     lambda x: x*np.log(x)-x,
     (0.001, 20), 1),

    ("Max Quadratics - Asymmetric",
     lambda x: max(x**2, (x/2-3)**2),
     (-5, 55), 2),

    ("Reciprocal Quadratic",
     lambda x: 1/x**2+x**2,
     (0.001, 100), 1)
]

plot_functions = [ ("Quadratic", lambda x: (x-c)**2, (-1,1), c),
    ("Sixth Power",
     lambda x: (x-c)**6, (-1,1), c),
    ("Absolute Value",
     lambda x: abs(x-c), (-1,1), c),
    ("Asymmetric V",
     lambda x: 2*abs(x-c)+(x-c), (-1,1), c),
    ("Rounded V",
     lambda x: (x-c)**2 / (np.sqrt((x-c)**2+1e-6)+1e-3), (-1,1), c),
    ("Mifflin",lambda x: max(-np.sin(np.pi*(x-c)/2),2*np.sin(np.pi*(x-c)/4)**2),(-0.6,1), c)
    ]

selected_functions = [
    "Quadratic",
    "Sixth Power",
    "Absolute Value",
    "Asymmetric V",
    "Rounded V",
    "Mifflin"
]

styles = {
    "GSS":            ("gray", "--"),
    "SPI":            ("tab:orange", ":"),
    "SVI":            ("tab:purple", ":"),
    "Brent":          ("tab:blue", "-"),
    "Adaptive Brent": ("tab:green", "-"),
    "Delta_Secant":   ("tab:red", "-.")
}



def plot_convergence(results, ylabel, filename, 
                     tol=1e-6, floor=1e-16):

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))

    for ax, name in zip(axes.flat, selected_functions):

        for history, method in results[name]:

            color, style = styles[method]
            history = np.maximum(np.abs(history), floor)
            evaluations = np.arange(1, len(history)+1)

            ax.semilogy(
                evaluations,
                history,
                color=color,
                linestyle=style,
                linewidth=2.5 if method == "Adaptive Brent" else 1.5,
                label=method,
                drawstyle="steps-post"
            )

        ax.axhline(tol, color="black", linestyle="-", alpha=0.5)

        ax.set_title(name)
        ax.set_xlabel("Function Evaluations")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=6,
        frameon=False
    )

    fig.tight_layout(rect=[0, 0.06, 1, 1])

    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.show()

if __name__ == "__main__":

	print("Running experiments...")
	tol = 1e-6
	functions = convex_functions + nonconvex_functions + orseau_functions
   
	results_x = {}
	results_fx = {}

	for name,f,(a,b),true_value in functions:


		optimization_methods = [("GSS",GoldenSectionSearch(tol,a,b,f)),("Delta_Secant",Delta_Secant(tol,a,b,f)),("Adaptive Brent",AdaptiveBrent(tol,a,b,f)),("SPI",SPI(tol,a,b,f)),
		("Brent",Brent(tol,a,b,f)),("SVI",SVI(tol,a,b,f))]

		results_x[name] = []
		results_fx[name] = []


		for meth_name,opt in optimization_methods:
			tstart = time.perf_counter_ns()
			if meth_name == "Adaptive Brent w/ obj":
				x_computed_min,fx_computed,nfev,nfev_acc,history= opt.run(use_objective_criterion=True)
			else:
				x_computed_min,fx_computed,nfev,nfev_acc,history= opt.run()

			tend = time.perf_counter_ns()

			x_err = abs(x_computed_min-true_value)
			f_err = abs(fx_computed-f(true_value))

			success = True if x_err < tol or f_err < tol else False

			x_history = np.array([x for x,fx in history]) - true_value
			fx_history = np.array([fx for x,fx in history]) - f(true_value)

			results_x[name].append((x_history,meth_name))
			results_fx[name].append((fx_history,meth_name))

			print(f"Method: {meth_name} | Function: {name} |  x-error: {x_err} | Success: {success} | f-error: {f_err} | nfev: {nfev} | time: {(tend-tstart)//1000} micros")



	#Creating Plots for average number of evaluations for each point
	#plot_convergence(results_x,ylabel=r"$|x_k-x^*|$",filename="convergence_x.pdf",tol=tol,floor=1e-16)
	#plot_convergence(results_fx,ylabel=r"$f(x_k)-f(x^*)$",filename="convergence_fx.pdf",floor=1e-16)







	
