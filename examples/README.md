# Examples

### plan.py

In this example based on [this link](https://fr.wikipedia.org/wiki/Plan_d%27exp%C3%A9riences#Matrices_de_Hadamard), 
we are evaluating the accuracy of the design of experiments. 
We display the rank and the error of the 2 factors and 3 factors under the `Matrices de Hadamard` section. 
This example only requires the class `Equations`.

### plan3.py

How to manage a design study with plan_d_exp. This example deals with 12 variables.
It shows how to identify variables with the most influence.
It deals with Plan and Equations classes.

### plan4.py

How to manage a design study with plan_d_exp. This example deals with 48 variables.
This plan divide the study in 4. Each one deal with 12 variables (as plan3.py).
It deals with Plan and Equations classes.

### plan5.py
This example is plan3.py modified. The signs of the coefficient of the F function
are modified alternatively (minus for odd plus for even). The plot of errors is
transformed in error percentage
