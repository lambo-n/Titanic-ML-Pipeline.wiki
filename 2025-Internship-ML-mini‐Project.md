This ML pipeline is designed entirely in python, and has 3 main parts:
* A **data pipeline** for cleaning and preprocessing data
* An **analysis pipeline** that plots the data in various representations
* A **machine learning pipeline** that trains and evaluates various models/algorithms/methods using the dataset

The datasets used to test this pipeline were sideloaded manually without any external database integration. The datasets were configured such that the singular target variables was places as the right-most column. All querying was done through panda DataFrames. This is the list of libraries and packages this pipeline utilizes:
```
from data_pipeline import DataPipeline
from analyze_pipeline import AnalyzePipeline
from ml_pipeline import ML_Pipeline

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

import os 
import random

import pandas as pd

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import label_binarize

import numpy as np

import plotly.graph_objects as go
```

The main method of the pipeline includes several parameters that can be configured for the data and machine learning sections before execution:
```
def main():
    # DATA PARAMETERS
    test_size = 0.3
    random_state = 42
    directoryPath = "C:/VSCode/Titanic-ML-Pipeline/datasets/"
    csvList = [f for f in os.listdir(directoryPath) if f.endswith('.csv')]
    #randomCSV = random.choice(csvList)
    randomCSV = "titanic(in).csv"

    # ML PARAMETERS
    dt_max_depth = 2                # Decision tree
    forest_num_estimators = 100     # Random Forest
    num_neighbors = 5               # Random forest
    kn_hidden_layer_sizes = (10,)   # KNeighbors
    nn_max_iter = 200               # MLP (NN)
    boosting_num_estimators = 100   # Random Forest
    svm_probability = True          # SVM
```

# Data Pipeline

The python data pipeline is used to clean data by:
* Dropping unnecessary columns
* Using One-hot encoding to convert categorical feature variables
* Handling null/missing values 
* Creating a train-test-split with a test size of 0.3

First, the data pipeline separates the target variable (the right-most column for these datasets) from the rest of the features. This target column gets appended to the cleaned dataset before the train-test-split. The data pipeline is configured to drop any column that has more than 50% of its values missing. It will also drop any columns that exceed the low variance threshold of 0.05 (<5% or >95%).

# Analysis Pipeline

After cleaning and splitting the data, we begin the exploratory data analysis (EDA) section of the pipeline. This section focuses on using Plotly to visualize the data in a variety of representations. Each graph is saved as a .html file and stored in a subdirectory named "plots." 

This step was crucial as it is important to be able to quickly identify patterns, correlations, and potential outliers within the data. Using this knowledge, we can tweak the machine learning models prior to training and evaluation to achieve a more accurate and robust prediction. These are the representations I chose to plot:

### Violin Plots
- Combines box plot and kernel density
- Displays median, quartiles, and data density with wider points representing higher data density

<img width="903" height="800" alt="image" src="https://github.com/user-attachments/assets/1bf15acd-d58f-4353-ae9b-92051c489d4f" />

### Histogram Plots
- Simple bar graph with count as the Y-axis

<img width="927" height="887" alt="image" src="https://github.com/user-attachments/assets/3a7f2dfb-7c19-4563-a943-14b0f024d3b2" />

### Scatter Pairs Matrix
- Displays relationships between all combinations of 2 feature variables
- Used for finding patterns, correlations, and potential outliers across all combinations

<img width="841" height="807" alt="image" src="https://github.com/user-attachments/assets/d298fa85-b8df-4723-83f3-c3f82e2e3080" />

### Correlation Heatmap
- Displays strength and direction of relationships between variables

<img width="1643" height="650" alt="image" src="https://github.com/user-attachments/assets/42652764-89fe-4cb8-a7ab-e37d9ad0ed37" />

# ML Pipeline

The final section of the pipeline the training and evaluating of various machine learning models. Before executing the model testing and evaluation, the different models that we plan on using with a dataset are defined and appended to a list.
```
    # test and evaluate with ML models
    ml_pipeline = ML_Pipeline(X_train, X_test, y_train, y_test, cleanedDF, targetY)

    ml_pipeline.add_model("Decision Tree", DecisionTreeClassifier(max_depth=dt_max_depth))
    ml_pipeline.add_model("Random Forest", RandomForestClassifier(n_estimators=forest_num_estimators))
    ml_pipeline.add_model("K-Nearest Neighbors", KNeighborsClassifier(n_neighbors=num_neighbors))
    ml_pipeline.add_model("Neural Network", MLPClassifier(hidden_layer_sizes=kn_hidden_layer_sizes, max_iter=nn_max_iter))
    ml_pipeline.add_model("Gradient Boosting", GradientBoostingClassifier(n_estimators=boosting_num_estimators))
    ml_pipeline.add_model("Support Vector Machine", SVC(probability=svm_probability))  # Needed for AUC
    ml_pipeline.add_model("PCA Projection", None)
    ml_pipeline.add_model("t-SNE Clustering", None)
    ml_pipeline.run()
```
```
class ML_Pipeline:
    def __init__(self, X_train, X_test, y_train, y_test, cleanedDF, targetY):
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.cleanedDF = cleanedDF
        self.targetY = targetY
        
        self.models = []

    def add_model(self, name, model):
        self.models.append((name, model))

```

The pipeline then iterates through the list of models, first training and then evaluating before appending the results to a DataFrame. The only exception occurs if the pipeline includes models/methods for PCA and t-SNE clustering. The pipeline will check beforehand and handle these edge cases separately from the rest of the model list. The inherent reason for this is that these two methods output a 2-dimensional representation rather than a 1-dimensional prediction classification.

```
 def run(self):
        # check for PCA and t-SNE as these output plots rather than accuracy/AUC values
        pca_model = ("PCA Projection", None)
        if pca_model in self.models:
            print(f"\nPCA found")
            self.models.remove(pca_model)
            self.run_pca_projection()
            
        tsne_model = ("t-SNE Clustering", None)
        if tsne_model in self.models:
            print("t-SNE found")
            self.models.remove(tsne_model)
            self.run_tsne_projection()
            
        # train/eval rest of the models
        self.train_and_evaluate()
        self.display_results_table()
```
## Models

Given the iris, titanic, and heart test datasets I was provided, these are the models I chose to utilize:

### Classification decision tree
The three datasets included only have binary classification targets, hence why we use a classification decision tree rather than regression. This is also considered a "weak learner."

The main components are:
* Root node: starting point representing the entire dataset
* Internal nodes: represent features or attributes along with a condition ("Is age > 30?")
* Branches: represent the possible outcomes to the posited question of each internal node
* Leaf/Terminal nodes: Final output or prediction, represented by a class label which in this case is either 0 (false) or 1 (true)

Given a max depth size, the decision tree recursively partitions the data. The tree uses the feature variables to identify optimal split points and create homogeneous subsets until the max depth is reached, or all records are classified.

For the smaller datasets like iris, using a max depth of 2 helped prevent overfitting. For the higher-volume datasets like titanic, using a max depth of 3 appeared to be better at avoiding underfilling.

### Random Forests

Given that decision trees by themselves are often considered "weak learners," the Random Forests modeling method attempts to make a more accurate prediction by combining the results of multiple individual decision trees.

The subsets used for training each individual decision tree is chosen by **bootstrapping**, which involves random sampling **with replacement**. The motivation for this is that decision trees by themselves are often prone to overfitting (like the case with the iris dataset), so by averaging across multiple diverse trees the model becomes more generalized. 

### k-Nearest Neighbors (KNN)

This algorithm stores the labeled training data rather than having a traditional training phase. Classifying a new data point involves calculating the distance between the new point and all points in the dataset, then identifying the 'k' nearest neighbors based on that distance. The algorithm then assigns that data point to a class that is most frequent among its k nearest neighbors.

Some benefits are:
* Non-parametric, meaning it doesn't assume any underlying data distribution
* No training phase, making it suitable for datasets that change frequently

### Principal Component Analysis 2d Projection (PCA)

This algorithm transforms a large dataset into a set of uncorrelated variables called principal components. The goal is to maintain most of the information while creating an effective visualization tool for high-dimensional data. The algorithm computes these principal components by calculating the eigenvalues and eigenvectors of the covariance matrix.

The first principal component PC1 has the most variance, followed by PC2. With these two variables, the algorithm can then project the data onto 2D plane. This methodology reveals trends, clusters, or outliers that are obscured by higher dimensions.

### t-distributed Stochastic Neighbor Embedding (t-SNE)

Another dimensionality reduction technique, this algorithm first measures similarity between data points in the high-dimensional space. These similarities are then converted into probability distributions using methods like Gaussian kernel, resulting in similar points having a higher probability of being neighbors. It then attempts to match similar probability distributions in lower-dimensional space as closely as possible. The algorithm uses iterative optimization like gradient descent to adjust data points with each pass.

This algorithm can be used for clustering, but distances in low-dimensional space are not always directly comparable to the distances in high-dimensional space. It happens to be more computationally expensive compared to PCA and can be sensitive to the choice of parameters like perplexity. I chose to map the data onto a 2D plane with a perplexity value of 30.

### Neural Network (NN)

Uses artificial neurons that act as interconnected nodes across multiple layers. Each NN has an input layer, one or multiple hidden layers, and an output layer. The edges that connect each node have associated weights that determine the strength and influence of the connection. 

Each neuron applies an activation function to its inputs before outputting to the next node. Training involves forward propagation (input data travels through each layer of the network) and back propagation (NN output gets compared to the desired output to adjust the weights). These two processes repeat many times to train the NN on the dataset.

This pipeline uses a Multilayer Perceptron Classifier given that the datasets have a classification target. A max iteration value of 200 also seemed to work well with the training method.

### Gradient Boosting Classifier (GBC)

Another ensemble learning algorithm, this process starts with an initial prediction and builds multiple trees to predict "pseudo-residuals." These residuals represent the difference between the observed values and the current predicted probabilities, and they also indicate where the model's predictions were incorrect/inaccurate. 

GBC iteratively builds decision trees and predicts pseudo-residuals, where the current tree uses these residuals to learn from the errors of the last iteration. The final prediction is made by combining the prediction from all the trees in the ensemble. The number of maximum number of iterations is determined by the n_estimators parameter, and I found success with using a value of 100. 

### Support Vector Machine (SVM)

Given that each column in a dataset represents a dimension, SVM aims to find a hyperplane in n-dimensional space that best separates data points. The margin is the distance between the hyperplane and the closest data points, with the goal being to maximize this margin for better generalization. Support vectors are data points closest to the hyperplane and influence the position of the hyperplane itself.

SVM handles the classification target by determining which side of the hyperplane the data point falls on. This algorithm works best with datasets that have a large number of features like the titanic dataset.

# Results

The accuracy and AUC of these models are compiled into a single dataframe that is visualized with Plotly. This file gets outputted to the "outputs" subdirectory. This output folder also contains the graphical representations from applying the PCA and t-SNE clustering methods.

<img width="1311" height="293" alt="image" src="https://github.com/user-attachments/assets/0fd4ae47-2c9c-4e8a-9778-ffb6eb507ab7" />
<img width="1387" height="700" alt="image" src="https://github.com/user-attachments/assets/e3840383-bcea-4bdc-973e-32759b1f400a" />
<img width="1391" height="700" alt="image" src="https://github.com/user-attachments/assets/4778673f-4829-4aea-b934-4b16a24e9fb2" />

# Problems/Debugging

Throughout this project, I encountered issues and roadblocks across all sections of the pipeline.

## Data Pipeline Bugs

By far the most time-consuming bug occurred before I made the decision to separate the target column from the rest of the dataset prior to cleaning. This didn't have an effect on certain datasets, but for the other cases my preprocessing functions unintentionally dropped the target column from the table for a various reason. This led to quite a complicated refactoring session, which resulted in a process of saving the target column, dropping it from the DataFrame, and appending it back before performing the train-test-split.

## Analysis Pipeline Bugs

This section gave me the least problems; however, I had some dilemmas over whether or not PCA and t-SNE should be included in this particular pipeline. This pipeline differs from the machine learning pipeline in that it is not as flexible with choosing which graphical representations get saved to the plots folder. The variation in the parameters of the functions imported from Plotly made it difficult to iterate through a list of visualizations. Given that PCA and t-SNE are not great at generalizing all datasets, I decided to implement it in the machine learning pipeline instead. This allows the user to decide whether or not they want to load the PCA and t-SNE algorithms to the model list, avoiding the expensive computation time if it's not relevant to the dataset.

## Machine Learning Pipeline Bugs

By far the most challenging hurdle was creating the edge cases of handling PCA and t-SNE if the pipeline encounters these two instances in the model list. There was an issue after finding that PCA/t-SNE was present in the model list, I forgot to remove these instances from the list even after handling them separately. 

The lack of parameters required for the two dimensionality reduction algorithms also gave me some trouble, as the model list happens to be a list of pairs. It was quite challenging to debug and pinpoint exactly where the error was being thrown, however this was easily fixed by passing a null value as the second number in the pair.

There was also much time spent researching the various benefits and trade-offs of the parameters for each of the model training methods. The iris dataset only has 150 rows, which often lead to several instances of overfilling. It took lots of research to find the parameters that work best for such a low-volume dataset.

