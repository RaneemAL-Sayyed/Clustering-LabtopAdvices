# Laptop Stories Data Mining & Clustering

A Data Mining and Natural Language Processing project that analyzes a large collection of laptop-related scenario stories using text preprocessing, TF-IDF feature extraction, dimensionality reduction, clustering algorithms, and similarity analysis.

The project explores how unsupervised machine learning can be used to discover patterns and groups within textual data.

## 📌 Project Overview

The project uses a dataset containing approximately **20,000 laptop scenario stories**.

The main objective is to transform unstructured text into meaningful numerical representations and apply different clustering techniques to identify groups of similar stories.

The complete workflow includes:

* Text preprocessing
* TF-IDF feature extraction
* N-gram analysis
* Dimensionality reduction
* Clustering
* Cluster evaluation
* Similarity analysis
* Network visualization
* Interactive Streamlit interface

## 🗂️ Dataset

The project uses the `laptop_scenarios_story_text.csv` dataset, containing approximately **20,000 textual records** describing laptop-related scenarios.

The text data was processed and transformed into numerical features before applying unsupervised learning techniques.

## 🔄 Data Preprocessing

The text preprocessing pipeline prepares the raw stories for feature extraction and clustering.

The process includes:

* Text cleaning
* Normalization
* Tokenization
* Removing unnecessary text elements
* Preparing text for vectorization

## 🔢 Feature Extraction

### TF-IDF

**TF-IDF (Term Frequency–Inverse Document Frequency)** was used to represent the textual data numerically.

The project used:

* Up to **5,000 features**
* Unigrams and bigrams
* `TfidfVectorizer`

Using both unigrams and bigrams allows the model to capture individual terms as well as meaningful two-word expressions.

## 📉 Dimensionality Reduction

**Principal Component Analysis (PCA)** was used to reduce the dimensionality of the TF-IDF representation for visualization and analysis.

PCA allowed the high-dimensional text data to be represented in a lower-dimensional space while preserving important patterns in the dataset.

## 🤖 Clustering

Several unsupervised clustering algorithms were investigated and compared.

### K-Means

K-Means clustering was applied with **k = 5** to divide the stories into five groups based on their TF-IDF representations.

### Agglomerative Clustering

Hierarchical Agglomerative Clustering was also investigated to explore relationships between groups of similar stories.

### DBSCAN

DBSCAN was evaluated as a density-based clustering approach capable of identifying clusters while also detecting potential noise or outliers.

## 📊 Cluster Evaluation

The clustering approaches were evaluated using multiple metrics:

* **Silhouette Score**
* **Calinski-Harabasz Index**
* **Adjusted Rand Index (ARI)**
* **Adjusted Mutual Information (AMI)**

Using multiple evaluation metrics provides a more comprehensive comparison of clustering quality.

## 🔗 Similarity Analysis

Similarity relationships between stories were further investigated using text representations and similarity measures.

A similarity network was created using **NetworkX**, allowing relationships between similar stories to be visualized as a graph.

This provides another perspective on how stories relate to one another beyond traditional cluster assignments.

## 🖥️ Interactive Interface

A **Streamlit** interface was developed to make the project more interactive.

The interface allows users to interact with the processed data and explore relevant results, including evidence retrieval from the dataset.

## 🧠 Project Workflow

```text
Laptop Scenario Stories
          │
          ▼
   Text Preprocessing
          │
          ▼
      TF-IDF
   (1-2 N-grams)
          │
          ▼
   Feature Matrix
          │
          ├───────────────┐
          ▼               ▼
        PCA          Clustering
          │          ┌────┼─────┐
          │          ▼    ▼     ▼
          │       K-Means  Agglomerative  DBSCAN
          │
          ▼
   Visualization
          │
          ▼
 Cluster Evaluation
          │
          ▼
Similarity Analysis
          │
          ▼
   Streamlit Interface
```

## 🛠️ Technologies Used

### Programming

* Python

### Data Processing

* Pandas
* NumPy

### Natural Language Processing

* TF-IDF
* Scikit-learn

### Machine Learning

* K-Means
* Agglomerative Clustering
* DBSCAN
* PCA

### Evaluation

* Silhouette Score
* Calinski-Harabasz Index
* Adjusted Rand Index
* Adjusted Mutual Information

### Visualization

* Matplotlib
* Seaborn
* NetworkX

### Interface

* Streamlit

### Development

* Jupyter Notebook
* Google Colab
* GPU acceleration

## 📂 Project Structure

```text
Laptop-Stories-Data-Mining/
│
├── data/
│   └── laptop_scenarios_story_text.csv
│
├── notebooks/
│   └── Data_Mining_Project.ipynb
│
├── app/
│   └── app.py
│
├── results/
│   ├── clustering/
│   ├── visualizations/
│   └── similarity_network/
│
├── README.md
└── requirements.txt
```

> The exact folder structure may vary depending on the files included in the repository.

## 🎯 Key Takeaways

* Processed approximately **20,000 textual records** for data mining.
* Applied **TF-IDF with unigram and bigram features**.
* Investigated multiple clustering algorithms.
* Used **PCA** to visualize high-dimensional text representations.
* Compared clustering performance using multiple evaluation metrics.
* Built a **similarity network using NetworkX**.
* Developed an interactive **Streamlit interface** for exploring the project results.

## ⚠️ Note

This project was developed as an academic Data Mining project and focuses on applying unsupervised machine learning techniques to textual data.

## 👩‍💻 Author

**Raneem Osama AlSayyed**

Data Science & Artificial Intelligence Undergraduate
Al Hussein Technical University (HTU)
