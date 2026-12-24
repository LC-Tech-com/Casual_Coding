import numpy
import math

e = math.e
log = math.log  

# loss = - (sum of taget class value * log (predicted class value , which is the logit of an output layer))

output_of_a_layer = [0.2, 0.3, 0.5]

# One-Hot encoding of the above layer's output is :

label = [0, 0, 1]


loss = -(label[0]*log(output_of_a_layer[1]) + label[1] * log(output_of_a_layer[2]) + label[2] * log(output_of_a_layer[2]))

print(loss)
