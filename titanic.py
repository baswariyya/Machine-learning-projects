# MACHINE lEARNING
#Supervised Machine Learning 
#Nave Bayes Algorithm

import pandas as pa
import numpy as np

dataset=pa.read_csv ("titanicsurvival.csv")

income_set = set(dataset ['Sex'])
dataset['Sex']=dataset ['Sex'].map({'female':0,'male':1}).astype(int)

x=dataset.drop('Survived',axis='columns')
y=dataset.Survived

x.columns [x.isna().any()]
x.Age=x.Age.fillna (x.Age.mean())
x.columns[x.isna().any()]

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split (x,y,test_size=0.25,random_state=0)
from sklearn.naive_bayes import GaussianNB
model= GaussianNB()
model.fit (x_train,y_train)


pclassNo=int ( input ("Enter the persons class number :"))
gender= int ( input ("Enter persons gender : 0 for females and 1 for males - "))
age= int (input ("Enter persons age:"))
fare = int ( input ("Enter persons ticket fare:"))
person =[[pclassNo,gender,age,fare]]
result =model.predict (person)
print (result)
if (result==1):
    print ("The Person may Survive")
else:
    print ("The Person might Not Survive")
          
             