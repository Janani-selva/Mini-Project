
## Analysing Fairness Metrics and Bias Mitigation Using Graph Neural Networks Compared with Random Forest Algorithm

## Project Overview

Machine Learning algorithms are widely used in applications such as social networks, healthcare, education and financial services. However, these algorithms may produce biased predictions because of differences in the training data.

This project focuses on analysing fairness and reducing bias in machine learning models by comparing Graph Convolutional Networks (GCN) with the Random Forest algorithm.

The project uses the Pokec Social Network Dataset, which contains user profile information and friendship relationships.

Three models are implemented:

1. Random Forest
2. Graph Convolutional Network (GCN)
3. Fairness-Aware Graph Convolutional Network (Fair GCN)

The models are evaluated using performance metrics and fairness metrics to understand their prediction accuracy and fairness across different gender groups.

## Objectives

- To analyse bias in machine learning predictions.
- To implement Random Forest classification.
- To implement Graph Convolutional Networks for social network data.
- To develop a fairness-aware GCN model using a fairness penalty.
- To evaluate fairness across different gender groups.
- To compare the accuracy and fairness of all three models.
- To understand the relationship between model performance and algorithmic fairness.

## Technologies Used

| Technology        | Purpose                             |
| ----------------- | ----------------------------------- |
| Python            | Programming language                |
| Jupyter Notebook  | Development environment             |
| PyTorch           | Deep learning framework             |
| PyTorch Geometric | Graph Neural Network implementation |
| Scikit-learn      | Random Forest and evaluation        |
| Pandas            | Data processing                     |
| NumPy             | Numerical operations                |
| Matplotlib        | Result visualization                |

##  Dataset Description

**Dataset Name:** Pokec Social Network Dataset

**Source:** Stanford Network Analysis Project (SNAP)

Dataset links:

- User Profiles: [https://snap.stanford.edu/data/soc-pokec-profiles.txt.gz](https://snap.stanford.edu/data/soc-pokec-profiles.txt.gz)
- User Relationships: [https://snap.stanford.edu/data/soc-pokec-relationships.txt.gz](https://snap.stanford.edu/data/soc-pokec-relationships.txt.gz)

The dataset contains information about users and their social relationships.

### Dataset Preprocessing

- Selected 20,000 users randomly from the user profile dataset.
- Removed missing and invalid records.
- Selected users with ages between 13 and 100.
- Considered gender values 0 and 1.
- Used the median age (23 years) to create two age groups.
- Constructed a friendship graph using user relationships.

### Dataset Information

| Description                 |  Value |
| --------------------------- | -----: |
| Total sampled users         | 20,000 |
| Median age                  |     23 |
| Gender group 0              |  9,875 |
| Gender group 1              | 10,125 |
| Graph nodes                 | 20,000 |
| Undirected friendship edges |  3,625 |
| Training data               |    75% |
| Testing data                |    25% |

##  Proposed Methodology

The project follows these steps:

1. **Data Collection:** Download the Pokec profile and relationship datasets.
2. **Data Preprocessing:** Clean the dataset and select 20,000 user records.
3. **Target Creation:** Divide users into younger and older groups based on the median age.
4. **Graph Construction:** Represent users as nodes and friendships as edges.
5. **Feature Extraction:** Extract public profile status, profile completion percentage and number of friends.
6. **Random Forest:** Train a Random Forest classifier as the baseline model.
7. **GCN Implementation:** Train a Graph Convolutional Network using user features and friendship connections.
8. **Bias Mitigation:** Introduce a fairness penalty into GCN training.
9. **Evaluation:** Calculate performance and fairness metrics.
10. **Visualization:** Generate graphs to compare all three models.

##  Algorithms Used

### 1. Random Forest

Random Forest is a machine learning algorithm that combines multiple decision trees to make predictions.

In this project, Random Forest is used as the baseline classification model.

Configuration:

- Number of estimators: 200
- Maximum depth: 15
- Class weight: Balanced

### 2. Graph Convolutional Network (GCN)

GCN is a deep learning algorithm designed for graph-structured data.

It uses information from neighbouring nodes to learn relationships and make predictions.

In this project, GCN uses:

- Three input features.
- Two graph convolutional layers.
- 32 hidden units in each layer.
- ReLU activation.
- Dropout of 0.3.
- Adam optimizer.
- 80 training epochs.

### 3. Fairness-Aware GCN

Fairness-Aware GCN is an extension of the normal GCN model.

A fairness penalty is added to the training loss to reduce the difference in average predicted probabilities between gender groups.

The fairness penalty weight used in this project is 0.5.

This approach aims to reduce demographic prediction differences while maintaining model performance.

##  Evaluation Metrics

### Performance Metrics

| Metric    | Description                                        |
| --------- | -------------------------------------------------- |
| Accuracy  | Measures the percentage of correct predictions.    |
| Precision | Measures the correctness of positive predictions.  |
| Recall    | Measures the ability to identify positive cases.   |
| F1-Score  | Measures the balance between precision and recall. |

### Fairness Metrics+++++++++

| Metric                        | Description                                                                                             |
| ----------------------------- | ------------------------------------------------------------------------------------------------------- |
| Demographic Parity Difference | Measures the difference in positive prediction rates between gender groups.                             |
| Equal Opportunity Difference  | Measures the difference in positive prediction rates among actual positive cases.                       |
| Equalized Odds Difference     | Measures the maximum difference in positive prediction rates across actual positive and negative cases. |

**Note:** Lower fairness difference values indicate smaller disparities between groups.

##  Experimental Results

The three models were evaluated using the same test dataset.

### Performance Comparison

| Model         | Accuracy | Precision | Recall | F1-Score |
| ------------- | -------: | --------: | -----: | -------: |
| Random Forest |   0.5718 |    0.5764 | 0.6910 |   0.6285 |
| GCN           |   0.5932 |    0.5857 | 0.7654 |   0.6636 |
| Fair GCN      |   0.5934 |    0.5859 | 0.7654 |   0.6637 |

### Fairness Comparison

| Model         | DP Difference | EO Difference | Equalized Odds Difference |
| ------------- | ------------: | ------------: | ------------------------: |
| Random Forest |        0.0192 |        0.0244 |                    0.0244 |
| GCN           |        0.0184 |        0.0065 |                    0.0065 |
| Fair GCN      |        0.0188 |        0.0065 |                    0.0068 |

### Result Analysis

- Random Forest achieved an accuracy of 57.18%.
- Normal GCN achieved an accuracy of 59.32%.
- Fairness-Aware GCN achieved the highest accuracy of 59.34%.
- GCN and Fair GCN achieved higher F1-scores than Random Forest.
- GCN reduced the equal opportunity difference compared with Random Forest.
- Fair GCN achieved a slightly better demographic parity difference than Random Forest, but its value was slightly higher than normal GCN.
- Fair GCN maintained almost the same predictive performance as normal GCN.

Overall, the GCN-based models showed better predictive performance and lower equal opportunity differences than the Random Forest baseline in this experiment.

## 📊 Result Visualization

The project generates visual comparisons using Matplotlib.

Two bar charts are created:

**1. Performance Comparison**

Compares Accuracy, Precision, Recall and F1-Score across the three models.


<img width="936" height="612" alt="Screenshot 2026-12-23 215218" src="https://github.com/user-attachments/assets/4d9e419a-cf7c-4fdf-b744-bd05fc519aca" />



**2. Fairness Comparison**

Compares Demographic Parity Difference, Equal Opportunity Difference and Equalized Odds Difference.


<img width="982" height="618" alt="Screenshot 2026-12-23 215232" src="https://github.com/user-attachments/assets/7c00dd7c-f381-4820-8b5a-b6663de55bf7" />


##  Conclusion

This project analyses fairness and bias in machine learning using the Pokec Social Network Dataset.

Random Forest, Graph Convolutional Network and Fairness-Aware GCN models are implemented and compared using performance and fairness metrics.

The experimental results show that GCN-based models achieve better prediction performance and smaller equal opportunity differences than the Random Forest baseline.

The Fairness-Aware GCN achieves a slightly higher accuracy than normal GCN while maintaining similar fairness results.

This project demonstrates the importance of considering both prediction performance and fairness when developing responsible machine learning systems.

##  Future Enhancements

- Experiment with different fairness penalty values.
- Explore advanced fairness-aware graph neural network architectures.
- Evaluate the models using additional social network datasets.
- Study fairness across multiple sensitive attributes.
- Improve model performance and fairness simultaneously.
- Develop a user-friendly interface for fairness analysis.

##  Project Information

Project Domain: Artificial Intelligence and Machine Learning

Department: Artificial Intelligence and Data Science

Institution: Saveetha Engineering College

Project Type: Mini Project

Team Members: JANANI S, ABDUL RAWOOF, MANOJ R

##  References

1. Stanford Network Analysis Project (SNAP) – Pokec Dataset: [https://snap.stanford.edu/data/](https://snap.stanford.edu/data/)
2. PyTorch Documentation: [https://pytorch.org/docs/](https://pytorch.org/docs/)
3. PyTorch Geometric Documentation: [https://pytorch-geometric.readthedocs.io/](https://pytorch-geometric.readthedocs.io/)
4. Scikit-learn Documentation: [https://scikit-learn.org/](https://scikit-learn.org/)

