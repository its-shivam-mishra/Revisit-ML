import pandas as pd
import numpy as np
from sklearn import linear_model
import matplotlib.pyplot as plt

df = pd.read_csv('homeprices.csv')
#print(df)

price = df.price
new_df = df.drop('price',axis='columns')

type(price)

# Create linear regression object
reg = linear_model.LinearRegression()
reg.fit(new_df,price)
print(reg.predict([[3300]]) )