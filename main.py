import numpy as np
import pandas as pd
import matplotlib.pyplot as plt



class linear_regression():
    xs =[]
    ys=[]
    def set_data(self,xs,ys):
        self.xs = xs
        self.ys = ys

    def loss_func(self,lr=0.001,epochs=1000):
        m,b=0,0
    
        n = len(self.xs)
        for _ in range(epochs):
            dm,db=0,0

            for i in range(n):
                ys_curr = m * self.xs[i] + b
                error = ys_curr-self.ys[i]
                dm+= (error*self.xs[i])
                db+=error

            m = m- (lr *(2/n) * dm) 
            b = b- (lr *(2/n) * db   )  

        self.m = m
        self.b = b
        return m,b

    def predict(self,x):
        return self.m * x + self.b
    
    def print_data(self):
        print(self.m,self.b,self.xs,self.ys)

xs = np.array([1,2,3,4,5],dtype=np.float64)
ys = np.array([20,30,40,50,60],dtype=np.float64)


model = linear_regression()
model.set_data(xs, ys)

m, b = model.loss_func()

# regression line
x_line = np.linspace(xs.min(), xs.max(), 100)
y_line = m * x_line + b

print(model.predict(10))
# plt.scatter(xs, ys, label="data")
# plt.plot(x_line, y_line, label=f"y = {m:.2f}x + {b:.2f}")
# plt.legend()
# plt.show()
