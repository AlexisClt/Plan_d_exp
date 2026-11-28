"""
this example must be run in example directory
"""

import sys
from pathlib import Path
from typing import Mapping

import matplotlib.pyplot as plt
import numpy as np

Plan_d_exp_dir = (Path.cwd() / Path("../")).resolve().as_posix()

sys.path.append(Plan_d_exp_dir)

from Plan_d_exp.src.equations import Equations, Plan

nb_var = 48
variables = [f"X_{i}" for i in range(nb_var)]  # !!! first var is 1, last is nb_var-1
m = len(variables)
len_coef = int(1 + 3 * m / 2 + m**2 / 2)

E = Equations(variables, 2)
pos_col_names = {a: i for i, a in enumerate(E.col_names)}
Coef_interp = np.zeros(len(E.col_names))
mean = [0.0, 0.0, 0.0, 0.0]

# création des coefficients  (first coef is the mean, here = 1)
y = np.linspace(-1.0, -5.0, num=(len_coef - 1), endpoint=True)
Coef = np.insert(np.power(10.0, y), 0, 1.0)  # first coef must 1.


# fonction F
def F(data: Mapping[str, float]) -> float:
    return np.sum(Coef * np.array(E.generate_line(data)))


P = Plan(variables)
P.E = Equations(variables, 2)

# splitting variables indexes
lindexes = [
    (list(range(i, 48, 12)) + list(range(i + 4, 48, 12)) + list(range(i + 8, 48, 12)))
    for i in range(4)
]
llinv_indexes = [
    list(filter(lambda k: (not k in lindexes[i]), range(nb_var))) for i in range(4)
]
llinv_variables = [[variables[j] for j in llinv_indexes[i]] for i in range(4)]

# splitting variables name list
lvariables = [[variables[j] for j in lindexes[i]] for i in range(4)]

# generating 4 definitive screening plan (P is updated)
for i in range(4):
    P.generate_def_scr(
        {j: 0 for j in llinv_variables[i]},
        lvariables[i],
        f"P{i}",
    )

    # calculating vector F value of each experiment
    b_vector = {
        name: F(a)
        for a, name in zip(P.Equations_table, P.Equations_name)
        if name.startswith(f"P{i}")
    }

    # calculating best fitting coef
    best_coef, LEq_name, E1, lConst, max_diff, min_diff, rank = P.solve2(2, b_vector)
    print(f"partie {i}")
    print("**********")
    # print(f"E1.col_names = {E1.col_names}")
    # print(f"lConst = {lConst}")
    assert lConst == [(j, 0) for j in llinv_variables[i]]
    # print(f"LEq_name = {LEq_name}")
    assert len(LEq_name) == 25
    mean[i] = best_coef[0]
    for j, col_name in enumerate(E1.col_names[1:], start=1):
        Coef_interp[pos_col_names[col_name]] = best_coef[j]

    # reinit
    P.clear()
    P.E = Equations(variables, 2)

# drawing results
Coef_interp[0] = sum(mean) / len(mean)
# plotting
fig, ax = plt.subplots(figsize=(6, 4))
x = np.linspace(1, len_coef, num=len_coef, endpoint=True)
plt.scatter(x, Coef, label="Coeficients", c="blue")
plt.scatter(x, Coef_interp, label="Best Coeficients", c="red")
ax.set_yscale("log", base=10)
plt.ylabel("Coefficient")
plt.xlabel("Var Number")
plt.grid(True)
plt.legend()
plt.show()
