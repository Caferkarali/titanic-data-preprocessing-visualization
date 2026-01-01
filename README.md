# Titanic Data Preprocessing & Visualization Pipeline

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Educational-orange)

## 📌 Project Overview
This project demonstrates a complete **Data Preprocessing** and **Exploratory Data Analysis (EDA)** pipeline using the famous Titanic dataset.

It covers essential steps in a data science workflow, including handling missing values, feature scaling, encoding categorical variables, and generating comprehensive visualizations to understand data distribution and relationships.

## 🚀 Key Features

### 1. Data Cleaning & Handling Missing Values
* **Numerical Data:** Missing values in numerical columns (e.g., `age`) are filled with the **median** to be robust against outliers.
* **Categorical Data:** Missing values in categorical columns (e.g., `deck`, `embark_town`) are filled with the **mode** (most frequent value).
* **Result:** Reduced missing data from initial counts to **zero**.

### 2. Feature Scaling
Implementation of two scaling techniques to normalize numerical features (`age`, `fare`):
* **Standardization (Z-Score):** Scales data to have a mean of 0 and a standard deviation of 1.
* **Min-Max Normalization:** Scales data to a fixed range of [0, 1].

### 3. Categorical Encoding
Transformation of categorical variables into machine-readable formats:
* **Label Encoding:** Used for the `sex` column (e.g., male/female -> 0/1).
* **One-Hot Encoding:** Used for the `embarked` column (creating binary columns for each category).

### 4. Data Visualization
The project automatically generates and saves the following plots to the `grafikler/` folder:

* **Histogram:** Distribution of passenger ages.
* **Boxplot:** Detection of outliers in fare prices.
* **Scatter Plot:** Relationship between Age and Fare, colored by survival status.
* **Bar Plot:** Survival rates comparison by Gender.
* **Pie Chart:** Distribution of Passenger Classes.
* **Heatmap:** Correlation matrix of numerical variables.

## 🛠 Installation & Usage

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/](https://github.com/)[YOUR_USERNAME]/titanic-data-preprocessing-visualization.git
    cd titanic-data-preprocessing-visualization
    ```

2.  **Install requirements:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the pipeline:**
    ```bash
    python main.py
    ```

## 📊 Sample Visualizations

After running the script, the `grafikler` folder will contain high-quality images like:

### All-in-One Dashboard
*(You can add the `tum_grafikler.png` here after running the code)*

### Correlation Heatmap
*(You can add the `korelasyon_heatmap.png` here)*

## 📈 Results Summary
The script outputs a detailed report to the console, including:
* Before/After statistics of missing values.
* Statistical summary of scaled features.
* Encoding mappings.
* Final readiness of the dataset for Machine Learning models.

## 🤝 Contribution
Contributions are welcome. Please open an issue or submit a pull request.

## 📝 License
This project is open-source and available under the MIT License.
