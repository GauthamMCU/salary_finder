import pandas as pd
import matplotlib.pyplot as pt
import sklearn.linear_model as lm
from sklearn.preprocessing import LabelEncoder
mydata = pd.read_csv("salary_data.csv")
le = LabelEncoder()
mydata["education_qualification_encoded"] = le.fit_transform(mydata[['education_qualification']])
x = mydata[["education_qualification_encoded"]]
y = mydata[["salary"]]
pt.scatter(x,y)
pt.show()
model = lm.LinearRegression()
model.fit(x,y)
print("Coefficient:",model.coef_[0])
print("intercept:",model.intercept_[0])
print(model.predict([[0]]))