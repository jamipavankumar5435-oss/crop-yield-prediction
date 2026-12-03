# Scalable Big Data Analytics for Crop Yield Prediction

## 1. Project Overview

Scalable Big Data Analytics for Crop Yield Prediction is a machine learning-based project developed to estimate agricultural crop yield in India using agricultural and weather-related data.

Crop yield depends on several factors, including crop type, season, cultivated area, rainfall, temperature, humidity, fertilizer usage and pesticide usage. Analyzing these factors can help identify patterns in agricultural production and support data-driven crop yield estimation.

This project combines an India Crop Yield Prediction dataset with state-wise weather information. The data is collected, cleaned, integrated and analyzed using Python libraries. Multiple regression algorithms are trained and evaluated to compare their prediction performance.

The project also includes a web-based crop yield prediction application. Users can provide farm and environmental details, select a machine learning model and obtain an estimated crop yield in tonnes per hectare. The application includes SHAP-based feature explanations for supported tree-based models.

**GitHub Repository:**  
https://github.com/jamipavankumar5435-oss/crop-yield-prediction

**Deployed Application:**  
https://pavan-1-8rb2.onrender.com/

## 2. Project Objectives

- To collect agricultural and weather-related datasets from multiple sources.
- To clean and preprocess the collected datasets.
- To integrate crop information with state-wise weather information.
- To analyze the relationship between agricultural and environmental factors and crop yield.
- To perform feature engineering using fertilizer and pesticide usage.
- To implement and compare multiple machine learning regression algorithms.
- To identify a suitable model based on evaluation metrics.
- To develop a web application for crop yield prediction.
- To display predicted crop yield in tonnes per hectare.
- To provide feature impact explanations using SHAP in the Streamlit application.

## 3. Technologies Used

| Component | Technology |
|---|---|
| Programming Language | Python |
| Development Environment | Google Colab |
| Data Collection | Hugging Face Datasets, Requests |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Machine Learning Algorithms | Linear Regression, Decision Tree, Random Forest, Gradient Boosting, Extra Trees |
| Explainable AI | SHAP |
| Data Visualization | Matplotlib, Seaborn |
| Web Application | Streamlit |
| Additional Web Implementation in Notebook | Flask, HTML, CSS |
| Model Storage | Pickle, Joblib |
| Version Control | Git and GitHub |
| Deployment Link Provided | Render |

## 4. Machine Learning Algorithms

The project notebook trains and compares the following regression algorithms:

1. **Linear Regression:** A regression algorithm that models the relationship between input features and crop yield.
2. **Decision Tree Regressor:** Uses decision-making rules to estimate crop yield from the input features.
3. **Random Forest Regressor:** Combines multiple decision trees to produce a prediction.
4. **Gradient Boosting Regressor:** Builds decision trees sequentially to improve prediction performance.
5. **Extra Trees Regressor:** Uses an ensemble of randomized decision trees to estimate crop yield.

### Model Evaluation

The models in the notebook are evaluated using the following metrics:

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted values.
- **MSE (Mean Squared Error):** Measures the average squared prediction error.
- **RMSE (Root Mean Squared Error):** Represents the square root of the mean squared error.
- **R² Score:** Indicates how well the model explains the variation in the target values.

### Model Performance Comparison

The following results are from the model evaluation output in the project notebook.

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Extra Trees | 7.7697 | 108.7801 | 0.9876 |
| Random Forest | 9.9754 | 130.5980 | 0.9821 |
| Gradient Boosting | 12.2613 | 148.5275 | 0.9768 |
| Decision Tree | 12.7330 | 182.0821 | 0.9652 |
| Linear Regression | 60.4538 | 284.1025 | 0.9153 |

### Best Model Selected in the Notebook

The Extra Trees Regressor achieved the lowest RMSE among the five models evaluated in the notebook and was selected as the best-performing model.

- Selected Model: Extra Trees Regressor
- Prediction Target: Crop Yield
- Prediction Unit: Metric tonnes per hectare
- MAE: 7.7697
- RMSE: 108.7801
- R² Score: 0.9876

*Note: These performance values refer to the model evaluation in the Colab notebook. The model bundle included with the Streamlit GitHub application is a separate application artifact.*

## 5. Datasets Used

This project uses two main datasets.

### 1. India Crop Yield Prediction Dataset

The crop dataset contains agricultural information for different crops, states, seasons and years in India.

**Dataset Details:**

- Dataset Name: India Crop Yield Prediction
- Source: Hugging Face
- Hugging Face Dataset: `dhyann2815/india-crop-yield-prediction`
- Data Format: Dataset loaded and converted to Pandas DataFrames
- Training Split Records: 17,400
- Testing Split Records: 4,350
- Total Records Before Cleaning: 21,750
- Number of Attributes: 10

**Important Attributes:**

- Year
- State
- Crop
- Season
- Area
- Production
- Annual_Rainfall
- Fertilizer
- Pesticide
- Yield

**Dataset Source:**

https://huggingface.co/datasets/dhyann2815/india-crop-yield-prediction

### 2. State-wise Weather Dataset

The weather dataset contains state-wise weather information used to supplement the agricultural data.

**Dataset Details:**

- Dataset Name: State-wise Weather Dataset
- Data Format: CSV
- Number of Records: 720
- Number of Attributes: 5

**Important Attributes:**

- `state` – State name
- `year` – Year of the weather record
- `avg_temp_c` – Average temperature in Celsius
- `total_rainfall_mm` – Total rainfall in millimetres
- `avg_humidity_percent` – Average humidity percentage

**Dataset Source:**

https://github.com/akshatVerse/Indian-Crop-Yield-Prediction/blob/main/data/state_weather_data_1997_2020.csv

### Data Integration and Preprocessing

The two datasets are integrated using matching state and year values. The notebook reports 15,702 records after integration. Data cleaning removes invalid or unsuitable records, resulting in 15,602 records for analysis and model development.

The preprocessing steps include:

- Removing duplicate records.
- Handling invalid and missing values.
- Converting year and numeric columns into appropriate data types.
- Matching state names and years across datasets.
- Removing records with invalid area or yield values.
- Creating fertilizer-per-hectare and pesticide-per-hectare features.
- Applying median imputation and scaling to numerical features.
- Applying most-frequent imputation and one-hot encoding to categorical features.

## 6. Features Used for Prediction

The project notebook uses 13 input features to predict crop yield.

**Numerical Features:**

1. Year
2. Area
3. Annual_Rainfall
4. Fertilizer
5. Pesticide
6. Avg_Temperature
7. Avg_Humidity
8. Weather_Rainfall
9. Fertilizer_per_ha
10. Pesticide_per_ha

**Categorical Features:**

11. State
12. Crop
13. Season

**Prediction Target:**

- `Yield` – Crop yield in metric tonnes per hectare.

The notebook divides the integrated data into training and testing sets using an 80:20 split, with a random state of 42.

- Training Records: 12,481
- Testing Records: 3,121

## 7. System Modules

### 1. Data Collection Module
Collects the India Crop Yield Prediction dataset from Hugging Face and the state-wise weather dataset from a public GitHub repository.

### 2. Data Preprocessing Module
Cleans the collected data, handles missing or invalid values, removes duplicates and prepares the datasets for further analysis.

### 3. Data Integration Module
Combines agricultural and weather information using common state and year fields.

### 4. Exploratory Data Analysis Module
Analyzes crop yield distributions, crop-wise yield patterns, temperature relationships and correlations between agricultural features.

### 5. Feature Engineering Module
Creates additional features such as fertilizer usage per hectare and pesticide usage per hectare.

### 6. Machine Learning Model Training Module
Trains and evaluates Linear Regression, Decision Tree, Random Forest, Gradient Boosting and Extra Trees regression models in the project notebook.

### 7. Model Evaluation Module
Compares the trained models using MAE, MSE, RMSE and R² Score to identify the best-performing model.

### 8. Crop Yield Prediction Module
Uses the trained model to estimate crop yield based on the input agricultural and environmental details.

### 9. Web Application Module
Provides a web interface for entering farm details, selecting a model and viewing the predicted crop yield. The GitHub application source includes a Streamlit implementation.

### 10. Explainable AI Module
Uses SHAP to display feature contributions for supported tree-based models in the Streamlit application.

## 8. Software Requirements

**Hardware Requirements:**

- Computer or laptop
- Minimum 4 GB RAM (8 GB recommended)
- Internet connection

**Software Requirements:**

- Python 3.11
- pip package installer
- Web browser
- Git
- Google Colab (for running the notebook)
- Streamlit and required Python libraries (for running the GitHub application locally)

## 9. Installation Instructions

### Step 1: Clone the GitHub Repository

Open a terminal or command prompt and run:

```bash
git clone https://github.com/jamipavankumar5435-oss/crop-yield-prediction.git
```

### Step 2: Open the Project Folder

```bash
cd crop-yield-prediction
```

### Step 3: Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install the Required Libraries

```bash
pip install -r requirements.txt
```

The repository requirements include Streamlit, Scikit-learn, NumPy, Pandas, SHAP and Matplotlib.

## 10. Execution Instructions

### Run the GitHub Streamlit Application

From the project folder, execute:

```bash
streamlit run app.py
```

Streamlit will display a local address in the terminal. Open that address in a web browser to access the application.

### Run the Project Notebook in Google Colab

1. Open Google Colab: https://colab.research.google.com/
2. Upload the project notebook.
3. Run the notebook cells in sequence.
4. The notebook downloads and processes the datasets, trains and evaluates the models, and saves the selected model.
5. The notebook also creates a Flask-based application. To run that generated Flask application in a local environment, install its generated `requirements.txt` and execute:

```bash
python app.py
```

6. Open `http://127.0.0.1:5000/` in a browser when running locally.

*Implementation note: The notebook creates a Flask application, while the supplied GitHub project ZIP contains a Streamlit application. Follow the Streamlit instructions above when running the GitHub repository.*

## 11. Expected Output

After running the application successfully, users can:

- Enter agricultural and environmental information.
- Select a crop, season and location from the available options.
- Choose a machine learning model.
- Generate an estimated crop yield.
- View the prediction in **tonnes per hectare**.
- View SHAP feature impact explanations for supported models in the Streamlit application.

The notebook also produces data analysis visualizations, model comparison results and an actual-versus-predicted plot.

## 12. Project Links

- **GitHub Repository:** https://github.com/jamipavankumar5435-oss/crop-yield-prediction
- **Deployed Application:** https://pavan-1-8rb2.onrender.com/

## 13. Student Details

| Field | Details |
|---|---|
| Student Name | JAMI PAVAN KUMAR |
| Register Number | Y26MC20029 |
| Course | Master of Computer Applications (MCA) |
| Project Guide | Dr. U. SURYA KAMESWARI |
| Department | DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING |
| College | UNIVERSITY COLLEGE OF SCIENCES, ANU |
| Academic Year | 2026–2027 |

---

**Note:** This project is developed for academic and educational purposes. Predicted crop yield values are estimates generated by machine learning models and should not be treated as official agricultural forecasts.
