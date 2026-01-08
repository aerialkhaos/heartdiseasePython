from __future__ import division, print_function, unicode_literals
import numpy as np
import os
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn import svm
from sklearn.neighbors import KNeighborsClassifier # type: ignore
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

heart = pd.read_csv('heart.csv')
heart.head()

heart.shape

heart.head()
heart.rename(columns={'age':'Age','sex':'Sex','cp':'ChestPainSeverity','trestbps':'RestingBloodPressure','chol':'Cholesterol','fbs':'FastingBloodSugar'
                     ,'restecg':'RestingECG','thalach':'MaximumHeartRate','exang':'ExerciseInducedAngina','oldpeak':'OldPeak','ca':'ColoredVessels',
                   'thal':'ThalassemiaType','target':'HeartAttack','slope':'Slope'},
inplace = True) #replaces given table titles with new ones
heart.head() #shows updated table

heart.describe()

heart.nunique() #shows unique number of entries in each catagory

x = heart.drop('HeartAttack',axis=1)         #Training the Data
y = heart['HeartAttack']

x_TrainingSet, x_TestingSet = train_test_split(x,test_size=0.2, random_state=42)

y_TrainingSet, y_TestingSet = train_test_split(y,test_size=0.2, random_state=42) #Answer to the Ultimate Question of Life...


print('Training Set: {},{} '.format(x_TrainingSet.shape, y_TrainingSet.shape))
print('Testing Set: {},{} '.format(x_TestingSet.shape, y_TestingSet.shape))

scale = StandardScaler()
x_TrainingSet = scale.fit_transform(x_TrainingSet)
x_TestingSet = scale.transform(x_TestingSet)

# KNN
#-------

knn = KNeighborsClassifier(n_neighbors=20)
 
knn.fit(x_TrainingSet, y_TrainingSet)
 
print(knn.predict(x_TestingSet))

print(knn.score(x_TestingSet,y_TestingSet))

neighbors = np.arange(13, 31)
training_accuracy = np.empty(len(neighbors))
testing_accuracy = np.empty(len(neighbors))

for x, k in enumerate(neighbors):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(x_TrainingSet, y_TrainingSet)
     
    training_accuracy[x] = knn.score(x_TrainingSet, y_TrainingSet)
    testing_accuracy[x] = knn.score(x_TestingSet, y_TestingSet)
    
plt.figure(figsize=(8, 5))
plt.plot(neighbors, testing_accuracy, label='Testing Accuracy')
plt.plot(neighbors, training_accuracy, label='Training Accuracy')
plt.xlabel('Nearest Neighbors')
plt.ylabel('Accuracy')
plt.legend()
plt.title('k-NN Accuracy vs Number of Neighbors')
plt.show()

plt.close('all')

heart_plot = heart.copy()
heart_plot['Sex'] = heart_plot['Sex'].map({0: 'Female', 1: 'Male'})

# Decision Tree
#-----------------

param_grid_tree = {
    "max_depth": [3, 4, 5, 6, None],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 5, 10],
    "criterion": ["gini", "entropy"],
}

grid_tree = GridSearchCV(
    estimator=DecisionTreeClassifier(random_state=42),
    param_grid=param_grid_tree,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
)

grid_tree.fit(x_TrainingSet, y_TrainingSet)

print("Best Decision Tree params:", grid_tree.best_params_)
print("Best CV accuracy (Decision Tree):", grid_tree.best_score_)

best_tree = grid_tree.best_estimator_
print("Decision Tree - training accuracy:", best_tree.score(x_TrainingSet, y_TrainingSet))
print("Decision Tree - test accuracy:", best_tree.score(x_TestingSet, y_TestingSet))

# Random Forest
#-----------------

param_dist = {
    "n_estimators": [100, 200, 300, 400],
    "max_depth": [None, 4, 6, 8, 10],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"]
}

rand_rf = RandomizedSearchCV(
    estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
    param_distributions=param_dist,
    n_iter=15,
    cv=3,
    scoring="accuracy",
    random_state=42,
    n_jobs=-1
)

rand_rf.fit(x_TrainingSet, y_TrainingSet)

print("Best Random Forest params:", rand_rf.best_params_)
print("Best CV accuracy (Random Forest):", rand_rf.best_score_)

best_rf = rand_rf.best_estimator_
print("Random Forest - training accuracy:", best_rf.score(x_TrainingSet, y_TrainingSet))
print("Random Forest - test accuracy:", best_rf.score(x_TestingSet, y_TestingSet))

# Graphs
#-----------------

g1 = sns.relplot(
    x='Age',
    y='RestingBloodPressure',
    col='Sex',
    data=heart_plot,
    color='Purple'
)
g1.set_axis_labels("Age", "Resting Blood Pressure")
g1.set_titles(col_template="{col_name}")
g1.fig.suptitle("Resting Blood Pressure by Age and Sex", fontsize=14)
g1.fig.subplots_adjust(top=0.8)

plt.show()
plt.close('all')

g2 = sns.relplot(
    x='Age',
    y='MaximumHeartRate',
    col='Sex',
    data=heart_plot,
    color='blue'
)
g2.set_axis_labels("Age", "Maximum Heart Rate")
g2.set_titles(col_template="{col_name}")
g2.fig.suptitle("Maximum Heart Rate by Age and Sex",fontsize=14)
g2.fig.subplots_adjust(top=0.8)

plt.show()
plt.close('all')

plt.figure(figsize=(12,6))
sns.countplot(y=heart['HeartAttack'])
plt.title('Individuals That Experienced a Heart Attack')
plt.xlabel('Number of Individuals')
plt.ylabel('Heart Attack')
plt.legend(["0 = No Attack, 1= Previous Attack"])

plt.figure(figsize=(12,6))
sns.countplot(y=heart['ChestPainSeverity'])
plt.title('Individuals with Chest Pain')
plt.xlabel('Number of Individuals')
plt.ylabel('Chest Pain Severity')
plt.legend(["0 = None, 1= Minor, 2= Moderate, 3= Severe"])

plt.figure(figsize=(10,8))
plt.title('Cholesterol by Age')
plt.xlabel('Age')
plt.ylabel('Cholesterol')
plt.scatter(x='Age',y='Cholesterol',data=heart,marker='o')
plt.show()

plt.figure(figsize=(2,12))
plt.title('Relation between Heart Rate and Angina')
plt.xlabel('Exercise Induced Angina')
plt.ylabel('Maximum Heart Rate')
plt.boxplot([heart[heart['ExerciseInducedAngina']==0]['MaximumHeartRate'],
    heart[heart['ExerciseInducedAngina']==1]['MaximumHeartRate']],
    tick_labels=['No Angina (0)', 'Yes Angina (1)']
)
plt.show()

heart['Sex'] = heart['Sex'].replace({1:'Male', 0:'Female'})
heart['ExerciseInducedAngina'] = heart['ExerciseInducedAngina'].replace({1:'Yes', 0:'No'})
heart['FastingBloodSugar'] = heart['FastingBloodSugar'].replace({1:'High', 0:'Normal'})
heart['HeartAttack'] = heart['HeartAttack'].replace({1:'Yes', 0:'No'})