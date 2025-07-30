This ML pipeline is designed entirely in python, and has 3 main parts:
* A **data pipeline** for cleaning and preprocessing data
* An **analysis pipeline** that plots the data in various representations
* A **model pipeline that** trains and evaluates various models using the dataset

This pipeline includes several parameters that can be configured before running:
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

The datasets used to test this pipeline were sideloaded manually without any external database integration. The datasets were configured such that the singular target variables was places as the right-most column. All querying was done through panda DataFrames.

# Data Pipeline

The python data pipeline is used to clean data by:
* Dropping unnecessary columns
* Using One-hot encoding to convert categorical feature variables
* Handling null/missing values 
* Creating a train-test-split with a test size of 0.3

# Analysis Pipeline

After cleaning and splitting the data, we begin the exploratory data analysis (EDA) section of the pipeline. This section focuses on using Plotly to visualize the data in a variety of representations. These graphs get outputted to an html file and stored in a subdirectory named "plots". These are the representations I chose:

### Violin Plots
- combines box plot and kernel density
- Displays median, quartiles, and data density with wider points representing higher data density

<img width="903" height="800" alt="image" src="https://github.com/user-attachments/assets/1bf15acd-d58f-4353-ae9b-92051c489d4f" />

### Histogram Plots
- simple bar graph with count as the Y-axis

<img width="927" height="887" alt="image" src="https://github.com/user-attachments/assets/3a7f2dfb-7c19-4563-a943-14b0f024d3b2" />

### Scatter Pairs Matrix
- displays relationships between multiple variables
- used for finding patterns, correlations, and potential outliers across all combinations

<img width="800" height="800" alt="image" src="https://github.com/user-attachments/assets/7cd98bf0-0404-4442-94a0-77e6cd1f2478" />

### Correlation Heatmap
- displays strength and direction of relationships between variables

<img width="1643" height="650" alt="image" src="https://github.com/user-attachments/assets/42652764-89fe-4cb8-a7ab-e37d9ad0ed37" />

# ML Pipeline



Only 1 target variable and 4 feature vars

## Exploratory Data Analysis





## Models

### Decision trees
- very low data volume causing 100% accuracy
### Random Forests

### KNN

### Principal Component Analysis 2d Projection (PCA)
- identifies uncorrelated vars called principal components
- PC1 has the most variance followed by PC2
- Projects data onto 2D plane defined by PC1 and PC2
- reveals trends, clusters, or outliers that are obscured by higher dimensions

### t-distributed Stochastic Neighbor Embedding (t-SNE)
- first measures similarity between data points in the high-dimensional space
- often uses Gaussian kernel to define a probability distribution, meaning similar points have higher probability of being neighbors
- attempts to match similar probability distribution in lower-dimensional space as close as possible
- uses iterative optimization like gradient descent to adjust data points with each pass
- can be used for clustering, but distances in low-dimensional space are not always directly comparable to the distances in high-dimensional space

### NN

### Boosting Algorithms

### SVM


