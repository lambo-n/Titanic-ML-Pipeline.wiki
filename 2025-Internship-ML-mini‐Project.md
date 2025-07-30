This ML pipeline is designed entirely in python, and has 3 main parts:
* A **data pipeline** for cleaning and preprocessing data
* An **analysis pipeline** that plots the data in various representations
* A **model pipeline that** trains and evaluates various models using the dataset

The datasets used to test this pipeline were sideloaded manually without any SQL integration. All querying was done through panda DataFrames

# Data Pipeline

Use python data pipeline to clean data:
* drop unnecessary columns
* encode categorical variables to numbers
* handle null/missing values 

Only 1 target variable and 4 feature vars

## Exploratory Data Analysis

### violin plot
- combines box plot and kernel density
- Displays median, quartiles, and data density with wider points representing higher data density

### histogram plot
- simple bar graph

### scatter pairs matrix
- displays relationships between multiple variables
- used for finding patterns, correlations, and potential outliers across all combinations

### correlation heatmap
- displays strength and direction of relationships between variables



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


