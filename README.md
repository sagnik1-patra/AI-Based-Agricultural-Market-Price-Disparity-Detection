# AI-Based Agricultural Market Price Disparity Detection

## Project Overview

The AI-Based Agricultural Market Price Disparity Detection
project is a machine learning and deep learning framework
designed to analyze agricultural commodity prices, estimate
benchmark market prices, and identify unusual pricing
patterns across different agricultural markets in India.

The system utilizes Random Forest Regression and Artificial
Neural Networks (ANN) along with two nature-inspired
optimization algorithms:

- Artificial Immune System (AIS)
- Particle Swarm Optimization (PSO)

The framework analyzes agricultural commodities based on
their geographical location, market, variety, grade, and
arrival date to estimate benchmark prices and detect
potential price disparities.

The project aims to support farmers, agricultural traders,
market analysts, researchers, and policymakers through
data-driven agricultural market intelligence.

---

## Project Objectives

- Analyze agricultural commodity prices across Indian markets.
- Estimate benchmark prices using machine learning.
- Identify potentially undervalued agricultural commodities.
- Identify potentially overvalued agricultural commodities.
- Detect unusual market pricing patterns.
- Calculate agricultural price disparity scores.
- Optimize machine learning models using AIS.
- Optimize deep learning models using PSO.
- Compare baseline and optimized model performance.
- Generate agricultural market intelligence reports.
- Visualize price distributions and prediction performance.
- Support data-driven agricultural market decisions.

---

## Project Visualization

### Model Accuracy and Training Performance

![Agricultural Market Price Prediction Accuracy](accuracy_graph.png)

The accuracy graph presents the training and validation
performance of the Artificial Neural Network and the
prediction accuracy of the baseline models.

Since agricultural price prediction is a regression problem,
accuracy is defined as the percentage of predictions that
fall within a 15% relative error margin of the actual price.

---

## Dataset Description

The dataset contains agricultural commodity market price
information collected from different states, districts,
and agricultural markets across India.

### Dataset File

`9ef84268-d588-465a-a308-a864a43d0070.csv`

### Dataset Statistics

| Attribute | Value |
|---|---:|
| Original Records | 10,054 |
| Total Columns | 10 |
| States | 24 |
| Districts | 329 |
| Markets | 890 |
| Commodities | 199 |
| Varieties | 326 |
| Grades | 13 |
| Unique Arrival Dates | 1 |

The statistics represent the original dataset before
data cleaning and preprocessing.

### Dataset Attributes

| Attribute | Description |
|---|---|
| State | State in which the agricultural market is located |
| District | District containing the agricultural market |
| Market | Name of the agricultural market |
| Commodity | Agricultural commodity name |
| Variety | Variety of the agricultural commodity |
| Grade | Quality grade of the commodity |
| Arrival_Date | Date of commodity arrival |
| Min_x0020_Price | Minimum reported commodity price |
| Max_x0020_Price | Maximum reported commodity price |
| Modal_x0020_Price | Modal or representative market price |

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| Pandas | Dataset processing and analysis |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning and evaluation |
| TensorFlow | Deep learning implementation |
| Keras | Neural network development |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Joblib | Machine learning model serialization |
| PyYAML | Configuration management |
| JSON | Model metadata storage |
| H5Py | Neural network model storage |
| Jupyter Notebook | Experimental development |

---

## System Architecture

```mermaid
flowchart TD
    A[Agricultural Market Dataset] --> B[Data Cleaning]
    B --> C[Feature Engineering]
    C --> D[Data Preprocessing]
    D --> E[Train Validation Test Split]

    E --> F[Baseline Models]
    E --> G[AIS Optimization]
    E --> H[PSO Optimization]

    F --> I[Random Forest and ANN]
    G --> J[AIS Optimized RF and ANN]
    H --> K[PSO Optimized RF and ANN]

    I --> L[Model Evaluation]
    J --> L
    K --> L

    L --> M[Benchmark Price Estimation]
    M --> N[Price Disparity Calculation]
    N --> O[Market Price Classification]
    O --> P[Anomaly Detection]
    P --> Q[Graphs and CSV Reports]
    Q --> R[Agricultural Market Intelligence]
```

---

## Project Methodology

### 1. Data Collection

The agricultural market dataset is loaded from a CSV file
containing geographical, commodity-specific, and market
price information.

### 2. Data Cleaning

The preprocessing stage performs:

- Missing value handling
- Duplicate record removal
- Invalid price removal
- Numerical data conversion
- Categorical data normalization
- Date format conversion
- Column name standardization
- Minimum and maximum price validation
- Modal price consistency validation

Records containing invalid or inconsistent prices are
removed before model training.

### 3. Feature Engineering

Additional analytical features are generated from the
original dataset.

| Feature | Description |
|---|---|
| Year | Year extracted from arrival date |
| Month | Month extracted from arrival date |
| Day | Day extracted from arrival date |
| Price_Spread | Difference between maximum and minimum prices |
| Average_Price | Average of minimum and maximum prices |
| Relative_Price_Spread | Normalized market price spread |

#### Price Spread

$$
PriceSpread = P_{max} - P_{min}
$$

#### Average Price

$$
AveragePrice = \frac{P_{max}+P_{min}}{2}
$$

#### Relative Price Spread

$$
RelativeSpread =
\frac{P_{max}-P_{min}}{AveragePrice}
$$

Price-derived features are used for descriptive analysis
but excluded from benchmark model inputs to reduce
target leakage.

### 4. Data Preprocessing

The framework uses:

- Ordinal encoding for categorical variables.
- Standard scaling for numerical variables.
- Additional feature scaling for neural networks.
- Logarithmic transformation of neural network targets.
- Training-only fitting of preprocessing components.

### 5. Dataset Splitting

| Dataset Partition | Percentage |
|---|---:|
| Training Dataset | 70% |
| Validation Dataset | 15% |
| Testing Dataset | 15% |

Random seed 42 is used for reproducible dataset splitting.

The validation dataset is used for hyperparameter
optimization and model selection, while the test dataset
is reserved for final performance evaluation.

---

## Machine Learning Models

### Random Forest Regression

Random Forest Regression is an ensemble learning algorithm
that combines multiple decision trees to estimate
agricultural benchmark prices.

#### Advantages

- Handles nonlinear relationships.
- Supports complex agricultural datasets.
- Reduces individual decision tree variance.
- Provides feature importance information.
- Supports regression-based price estimation.
- Requires relatively little feature scaling.

### Artificial Neural Network

The Artificial Neural Network learns nonlinear
relationships between agricultural market characteristics
and commodity prices.

The baseline neural network contains multiple fully
connected hidden layers.

| Layer | Configuration |
|---|---|
| Input Layer | Encoded agricultural market features |
| Hidden Layer 1 | 256 neurons |
| Hidden Layer 2 | 128 neurons |
| Hidden Layer 3 | 64 neurons |
| Hidden Layer 4 | 32 neurons |
| Output Layer | 1 neuron |
| Activation Function | ReLU |
| Output Activation | Linear |
| Optimizer | Adam |
| Loss Function | Mean Squared Error |

Dropout, batch normalization, and early stopping are
used in the original baseline ANN implementation.

The AIS and PSO implementations use configurable
three-hidden-layer neural network architectures.

---

## Artificial Immune System Optimization

Artificial Immune System (AIS) is a nature-inspired
optimization technique based on the adaptive behavior
of biological immune systems.

This project implements a Clonal Selection Algorithm
(CLONALG) to optimize Random Forest and Artificial
Neural Network hyperparameters.

### AIS Optimization Process

1. Initialize the antibody population.
2. Decode antibody hyperparameters.
3. Evaluate validation prediction error.
4. Calculate antibody affinity.
5. Select high-affinity antibodies.
6. Generate antibody clones.
7. Apply affinity-dependent hypermutation.
8. Preserve the best antibodies.
9. Introduce new antibodies to maintain diversity.
10. Repeat until the maximum generation count.
11. Train the optimized models.
12. Evaluate performance on the held-out test dataset.

### AIS Fitness Function

$$
F(a_i)=
\sqrt{
\frac{1}{N}
\sum_{j=1}^{N}
(y_j-\hat{y}_j)^2
}
$$

### Antibody Affinity

$$
Affinity(a_i)=\frac{1}{1+F(a_i)}
$$

Higher affinity represents lower validation prediction
error.

### AIS Hypermutation

$$
a_i'=a_i+\sigma_i R Z
$$

Where:

- $a_i$ represents the original antibody.
- $a_i'$ represents the mutated antibody.
- $\sigma_i$ represents mutation strength.
- $R$ represents the hyperparameter search range.
- $Z$ represents Gaussian random noise.

### AIS Configuration

| Parameter | Value |
|---|---:|
| Population Size | 6 |
| Generations | 5 |
| Selected Antibodies | 3 |
| Base Clones per Antibody | 2 |
| Mutation Rate | 0.25 |
| Fitness Function | Validation RMSE |
| Memory Retention | Enabled |
| Population Replacement | Enabled |

### AIS Workflow

```mermaid
flowchart TD
    A[Initialize Antibodies] --> B[Evaluate Fitness]
    B --> C[Calculate Affinity]
    C --> D[Select Best Antibodies]
    D --> E[Clonal Expansion]
    E --> F[Hypermutation]
    F --> G[Evaluate Mutated Clones]
    G --> H[Immune Memory Retention]
    H --> I[Population Replacement]
    I --> J{Maximum Generations?}
    J -->|No| B
    J -->|Yes| K[Optimized Hyperparameters]
    K --> L[AIS Optimized Models]
```

### AIS Accuracy Visualization

![AIS Model Accuracy](ais_accuracy_graph.png)

### AIS Convergence Analysis

![AIS Convergence](ais_convergence_graph.png)

---

## Particle Swarm Optimization

Particle Swarm Optimization (PSO) is a population-based
optimization algorithm inspired by the collective
movement of birds and fish.

Each particle represents a candidate combination of
machine learning hyperparameters.

Particles improve their positions using individual
experience and the best solution discovered by the
entire swarm.

### PSO Optimization Process

1. Initialize particle positions.
2. Initialize particle velocities.
3. Decode particle hyperparameters.
4. Evaluate validation RMSE.
5. Update personal best positions.
6. Update global best position.
7. Calculate adaptive inertia weight.
8. Update particle velocities.
9. Update particle positions.
10. Repeat until the maximum iteration count.
11. Train the PSO-optimized models.
12. Evaluate held-out test performance.

### PSO Fitness Function

$$
F(x_i)=
\sqrt{
\frac{1}{N}
\sum_{j=1}^{N}
(y_j-\hat{y}_j)^2
}
$$

### Velocity Update Equation

$$
v_i^{t+1}=
wv_i^t+
c_1r_1(p_i-x_i^t)+
c_2r_2(g-x_i^t)
$$

### Position Update Equation

$$
x_i^{t+1}=x_i^t+v_i^{t+1}
$$

### Adaptive Inertia Weight

$$
w(t)=w_{max}-
(w_{max}-w_{min})
\frac{t}{T-1}
$$

### PSO Configuration

| Parameter | Value |
|---|---:|
| Swarm Size | 8 |
| Maximum Iterations | 7 |
| Maximum Inertia Weight | 0.9 |
| Minimum Inertia Weight | 0.4 |
| Cognitive Coefficient | 1.5 |
| Social Coefficient | 1.5 |
| Velocity Limit Fraction | 0.20 |
| Fitness Function | Validation RMSE |

### PSO Workflow

```mermaid
flowchart TD
    A[Initialize Particle Swarm] --> B[Evaluate Fitness]
    B --> C[Update Personal Best]
    C --> D[Update Global Best]
    D --> E[Calculate Inertia Weight]
    E --> F[Update Particle Velocity]
    F --> G[Update Particle Position]
    G --> H{Maximum Iterations?}
    H -->|No| B
    H -->|Yes| I[Optimal Hyperparameters]
    I --> J[PSO Optimized Models]
```

### PSO Accuracy Visualization

![PSO Model Accuracy](pso_accuracy_graph.png)

### PSO Convergence Analysis

![PSO Convergence](pso_convergence_graph.png)

---

## Hyperparameter Search Space

### Random Forest Hyperparameters

| Hyperparameter | Search Range |
|---|---|
| Number of Estimators | 50–300 |
| Maximum Depth | 5–35 |
| Minimum Samples Split | 2–15 |
| Minimum Samples Leaf | 1–10 |
| Maximum Features | 0.30–1.00 |

### Artificial Neural Network Hyperparameters

| Hyperparameter | Search Range |
|---|---|
| First Hidden Layer | 32–256 neurons |
| Second Hidden Layer | 16–128 neurons |
| Third Hidden Layer | 8–64 neurons |
| Dropout Rate | 0.05–0.40 |
| Learning Rate | 0.0001–0.003162 |
| Batch Size | 16, 32, 64 |

---

## Agricultural Price Disparity Detection

The system calculates the difference between the actual
agricultural market price and the estimated benchmark
price.

### Price Deviation

$$
D=P_{actual}-P_{benchmark}
$$

### Percentage Price Deviation

$$
D_{\%}=
\frac{P_{actual}-P_{benchmark}}
{P_{benchmark}}
\times100
$$

### Price Disparity Score

$$
PDS=|D_{\%}|
$$

A higher disparity score indicates a larger difference
between the observed market price and the estimated
benchmark price.

### Market Price Classification

| Price Deviation | Market Status |
|---|---|
| Below -15% | Potentially Undervalued |
| -15% to +15% | Normally Priced |
| Above +15% | Potentially Overvalued |

### Disparity Severity Classification

| Disparity Score | Severity |
|---|---|
| 0–15% | Normal |
| Above 15–30% | Moderate |
| Above 30–50% | High |
| Above 50% | Critical |

These thresholds are configurable analytical heuristics
and do not represent officially established fair-price
standards.

### Illustrative Example

| Commodity | Actual Price | Benchmark Price | Deviation | Status |
|---|---:|---:|---:|---|
| Rice | 2500 | 2000 | +25% | Potentially Overvalued |
| Wheat | 1800 | 2400 | -25% | Potentially Undervalued |
| Potato | 1050 | 1000 | +5% | Normally Priced |
| Onion | 3200 | 2000 | +60% | Potentially Overvalued |

The values above are illustrative examples and are not
actual experimental results.

---

## Model Evaluation Metrics

### Mean Absolute Error

$$
MAE=\frac{1}{N}
\sum_{i=1}^{N}|y_i-\hat{y}_i|
$$

### Mean Squared Error

$$
MSE=\frac{1}{N}
\sum_{i=1}^{N}(y_i-\hat{y}_i)^2
$$

### Root Mean Squared Error

$$
RMSE=
\sqrt{
\frac{1}{N}
\sum_{i=1}^{N}(y_i-\hat{y}_i)^2
}
$$

### R-Squared Score

$$
R^2=
1-
\frac{
\sum_{i=1}^{N}(y_i-\hat{y}_i)^2
}{
\sum_{i=1}^{N}(y_i-\bar{y})^2
}
$$

### Mean Absolute Percentage Error

$$
MAPE=
\frac{100}{N}
\sum_{i=1}^{N}
\left|
\frac{y_i-\hat{y}_i}{y_i}
\right|
$$

### Tolerance-Based Accuracy

$$
Accuracy=
\frac{
N_{\text{predictions within 15 percent error}}
}{
N_{\text{total predictions}}
}
\times100
$$

Tolerance-based accuracy measures the percentage of
predictions within the configured relative error margin.

It should not be confused with conventional
classification accuracy.

### Performance Interpretation

| Metric | Preferred Value |
|---|---|
| MAE | Lower |
| MSE | Lower |
| RMSE | Lower |
| MAPE | Lower |
| R-Squared | Higher |
| Tolerance-Based Accuracy | Higher |

---

## Data Visualization

### Baseline Accuracy Graph

![Baseline Accuracy Graph](accuracy_graph.png)

### Correlation Heatmap

![Correlation Heatmap](heatmap.png)

The heatmap visualizes relationships between numerical
agricultural market attributes.

### Baseline Model Comparison

![Model Comparison](comparison_graph.png)

The comparison graph presents Random Forest and ANN
performance across multiple regression evaluation metrics.

### Actual vs Predicted Results

![Result Graph](result_graph.png)

The result graph presents actual market prices,
estimated benchmark prices, prediction residuals,
and market price classifications.

### Agricultural Market Predictions

![Prediction Graph](prediction_graph.png)

The prediction graph presents:

- Agricultural market price classifications.
- State-wise median price disparity.
- Price deviation distributions.
- Disparity severity distributions.

### AIS Model Comparison

![AIS Comparison](ais_comparison_graph.png)

### AIS Prediction Analysis

![AIS Prediction](ais_prediction_graph.png)

### AIS Feature Importance

![AIS Feature Importance](ais_feature_importance_graph.png)

### PSO Model Comparison

![PSO Comparison](pso_comparison_graph.png)

### PSO Prediction Analysis

![PSO Prediction](pso_prediction_graph.png)

### PSO Feature Importance

![PSO Feature Importance](pso_feature_importance_graph.png)

---

## Baseline vs AIS vs PSO

| Feature | Baseline | AIS | PSO |
|---|---|---|---|
| Random Forest | Yes | Yes | Yes |
| Artificial Neural Network | Yes | Yes | Yes |
| Hyperparameter Optimization | Fixed Parameters | Clonal Selection | Particle Swarm |
| Population-Based Search | No | Yes | Yes |
| Adaptive Search | No | Yes | Yes |
| Benchmark Price Estimation | Yes | Yes | Yes |
| Price Disparity Detection | Yes | Yes | Yes |
| Anomaly Detection | Yes | Yes | Yes |
| Optimization History | No | Yes | Yes |
| Model Serialization | Yes | Yes | Yes |
| CSV Report Generation | Yes | Yes | Yes |
| Graph Generation | Yes | Yes | Yes |

Actual performance values are generated during execution
and stored in the corresponding model metadata files.

Optimization does not guarantee better performance on
unseen test data.

---

## Project Directory Structure

```text
AI-Based Agricultural Market Price Disparity Detection/
│
├── 9ef84268-d588-465a-a308-a864a43d0070.csv
├── README.md
│
├── model.h5
├── model.pkl
├── config.yaml
├── model_metadata.json
├── accuracy_graph.png
├── heatmap.png
├── comparison_graph.png
├── result.csv
├── result_graph.png
├── prediction.csv
├── prediction_graph.png
│
├── ais_model.h5
├── ais_model.pkl
├── ais_config.yaml
├── ais_model_metadata.json
├── ais_accuracy_graph.png
├── ais_heatmap.png
├── ais_comparison_graph.png
├── ais_result.csv
├── ais_result_graph.png
├── ais_prediction.csv
├── ais_prediction_graph.png
├── ais_convergence_graph.png
├── ais_optimization_history.csv
├── ais_model_comparison.csv
├── ais_feature_importance_graph.png
├── ais_feature_importance.csv
├── ais_improvement.csv
│
├── pso_model.h5
├── pso_model.pkl
├── pso_config.yaml
├── pso_model_metadata.json
├── pso_accuracy_graph.png
├── pso_heatmap.png
├── pso_comparison_graph.png
├── pso_result.csv
├── pso_result_graph.png
├── pso_prediction.csv
├── pso_prediction_graph.png
├── pso_convergence_graph.png
├── pso_optimization_history.csv
├── pso_model_comparison.csv
├── pso_feature_importance_graph.png
├── pso_feature_importance.csv
└── pso_improvement.csv
```

---

## Generated Output Files

### Model Files

| File | Description |
|---|---|
| model.h5 | Baseline ANN model |
| model.pkl | Baseline Random Forest and preprocessing |
| ais_model.h5 | AIS-optimized ANN model |
| ais_model.pkl | AIS-optimized Random Forest and preprocessing |
| pso_model.h5 | PSO-optimized ANN model |
| pso_model.pkl | PSO-optimized Random Forest and preprocessing |

### Configuration Files

| File | Description |
|---|---|
| config.yaml | Baseline configuration |
| ais_config.yaml | AIS optimization configuration |
| pso_config.yaml | PSO optimization configuration |

### Metadata Files

| File | Description |
|---|---|
| model_metadata.json | Baseline model evaluation |
| ais_model_metadata.json | AIS model evaluation |
| pso_model_metadata.json | PSO model evaluation |

### Result Files

| File | Description |
|---|---|
| result.csv | Baseline held-out test results |
| ais_result.csv | AIS held-out test results |
| pso_result.csv | PSO held-out test results |
| prediction.csv | Baseline complete dataset predictions |
| ais_prediction.csv | AIS complete dataset predictions |
| pso_prediction.csv | PSO complete dataset predictions |
| ais_model_comparison.csv | AIS performance comparison |
| pso_model_comparison.csv | PSO performance comparison |
| ais_improvement.csv | AIS performance changes |
| pso_improvement.csv | PSO performance changes |

---

## Prediction Output Attributes

| Attribute | Description |
|---|---|
| State | Agricultural market state |
| District | Agricultural market district |
| Market | Agricultural market name |
| Commodity | Agricultural commodity |
| Variety | Commodity variety |
| Grade | Commodity quality grade |
| Actual_Price | Observed modal price |
| Benchmark_Price | Estimated benchmark price |
| Price_Deviation | Actual price minus benchmark price |
| Absolute_Error | Absolute prediction error |
| Price_Deviation_Percentage | Percentage benchmark deviation |
| Price_Disparity_Score | Absolute percentage deviation |
| Market_Status | Estimated price classification |
| Anomaly_Detected | Binary disparity indicator |
| Severity | Disparity severity level |
| Selected_Model | Model used for benchmark estimation |
| Data_Split | Training, validation, or test partition |
| Prediction_Type | Type of prediction record |

The result CSV files contain held-out test predictions.

The prediction CSV files contain predictions for the
complete cleaned dataset, including training records.

---

## Installation and Setup

### Prerequisites

- Python compatible with the installed TensorFlow version
- Jupyter Notebook or JupyterLab
- pip package manager
- Sufficient RAM for model training
- Agricultural market dataset

### Step 1: Open the Project Directory

```bash
cd "C:\Users\sagni\Downloads\AI-Based Agricultural Market Price Disparity Detection"
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 3: Activate the Virtual Environment

For Windows Command Prompt:

```bash
venv\Scripts\activate
```

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

For Linux or macOS:

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow joblib pyyaml h5py notebook
```

### Step 5: Launch Jupyter Notebook

```bash
jupyter notebook
```

### Step 6: Execute the Project

Execute the project implementation cells in the following
order:

1. Baseline model training.
2. Baseline visualization and evaluation.
3. Artificial Immune System optimization.
4. Particle Swarm Optimization.

All generated models, graphs, configuration files,
metadata files, and prediction reports are automatically
saved inside the configured project directory.

Update the BASE_DIR variable in each implementation
when running the project on a different computer.

---

## Loading the Saved Machine Learning Model

```python
import joblib

model_bundle = joblib.load("model.pkl")

rf_model = model_bundle["random_forest_pipeline"]

print("Model loaded successfully")
print("Selected model:", model_bundle["best_model"])
```

Only load PKL files from trusted sources because
pickle-based deserialization can execute arbitrary code.

---

## Loading the Saved Deep Learning Model

```python
from tensorflow.keras.models import load_model

ann_model = load_model(
    "model.h5",
    compile=False
)

ann_model.summary()
```

---

## Making Agricultural Price Predictions

```python
import numpy as np
import pandas as pd
import joblib

from tensorflow.keras.models import load_model

bundle = joblib.load("model.pkl")

sample = pd.DataFrame([{
    "State": "Uttar Pradesh",
    "District": "Ghaziabad",
    "Market": "Ghaziabad",
    "Commodity": "Wheat",
    "Variety": "Other",
    "Grade": "FAQ",
    "Year": 2026,
    "Month": 11,
    "Day": 28
}])

sample = sample[bundle["feature_columns"]]

if bundle["best_model"] == "Random Forest":

    predicted_price = bundle[
        "random_forest_pipeline"
    ].predict(sample)[0]

else:

    ann_model = load_model(
        bundle["ann_model_filename"],
        compile=False
    )

    encoded = bundle[
        "preprocessor"
    ].transform(sample)

    scaled = bundle[
        "ann_scaler"
    ].transform(encoded).astype("float32")

    log_prediction = ann_model.predict(
        scaled,
        verbose=0
    )[0][0]

    predicted_price = np.expm1(
        np.clip(log_prediction, -20, 30)
    )

predicted_price = max(float(predicted_price), 1.0)

actual_price = 2500

deviation = (
    (actual_price - predicted_price)
    / predicted_price
) * 100

threshold = bundle["disparity_threshold"]

if deviation > threshold:
    status = "Potentially Overvalued"

elif deviation < -threshold:
    status = "Potentially Undervalued"

else:
    status = "Normally Priced"

print("Actual Price:", actual_price)
print("Benchmark Price:", round(predicted_price, 2))
print("Price Deviation:", round(deviation, 2), "%")
print("Market Status:", status)
```

The input values and actual price in this example are
illustrative. Predictions for unseen categorical values
may be less reliable.

---

## Key Features

- Automated agricultural dataset preprocessing.
- Machine learning-based benchmark price estimation.
- Deep learning-based commodity price prediction.
- Artificial Immune System optimization.
- Particle Swarm Optimization.
- Adaptive hyperparameter search.
- Agricultural price disparity scoring.
- Market price anomaly detection.
- State-wise market disparity analysis.
- Commodity-specific price analysis.
- Feature importance visualization.
- Optimization convergence monitoring.
- Regression performance evaluation.
- Automated model serialization.
- Automated CSV report generation.
- High-resolution graph generation.
- Reproducible experimental configuration.
- Separate baseline, AIS, and PSO output files.

---

## Real-World Applications

### Agricultural Market Intelligence

Analyze agricultural market pricing patterns across
different states, districts, and markets.

### Farmer Decision Support

Help farmers identify markets where commodity prices
differ substantially from estimated benchmarks.

### Commodity Trading Analysis

Support traders in understanding market price variation
and identifying unusual pricing patterns.

### Agricultural Policy Research

Assist researchers and policymakers in investigating
regional agricultural price disparities.

### Market Monitoring

Flag unusual commodity prices for further investigation
by agricultural market authorities.

### Supply Chain Management

Support agricultural supply chain analysis by identifying
market-level pricing differences.

### Agricultural Economics

Provide a computational framework for studying
agricultural price distributions and regional variation.

---

## Research Contributions

The project provides an experimental framework combining
agricultural market analysis with machine learning,
deep learning, and bio-inspired optimization.

Its main technical contributions include:

1. Integration of agricultural market characteristics
   into a benchmark price estimation framework.

2. Implementation of Random Forest and Artificial
   Neural Network regression models.

3. Application of Clonal Selection-based Artificial
   Immune System optimization to model hyperparameters.

4. Application of adaptive Particle Swarm Optimization
   to agricultural price estimation models.

5. Development of a benchmark-residual-based agricultural
   price disparity scoring mechanism.

6. Comparative evaluation of baseline and optimized
   regression models.

7. Automated generation of model artifacts,
   optimization histories, and analytical reports.

8. Visualization of agricultural price disparities
   across geographical regions.

These contributions describe the implemented experimental
framework and do not independently establish research
novelty or superiority over existing published methods.

---

## Advantages

- Automated agricultural price analysis.
- Supports multiple agricultural commodities.
- Supports geographically distributed markets.
- Uses both machine learning and deep learning.
- Includes two independent optimization algorithms.
- Provides interpretable disparity scores.
- Supports comparative experimental evaluation.
- Generates reusable trained models.
- Produces structured prediction reports.
- Supports further agricultural economics research.

---

## Limitations

- Prediction performance depends on dataset quality.
- The supplied dataset contains only one unique date.
- The current implementation performs cross-sectional
  price estimation rather than future price forecasting.
- Seasonal trends cannot be reliably learned from a
  single-date dataset.
- Weather, transportation, supply, and demand information
  are not included in the current model.
- Ordinal encoding may introduce artificial ordering
  between categorical attributes.
- Random row-level splitting does not establish
  generalization to completely unseen markets.
- AIS and PSO optimization can be computationally expensive.
- AIS and PSO do not guarantee improved test performance.
- Default AIS and PSO computational budgets are different.
- Full dataset predictions include in-sample records.
- The 15% disparity threshold is a configurable heuristic.
- An estimated benchmark price is not necessarily a
  verified fair market price.
- Detected price anomalies do not prove market manipulation
  or unfair pricing practices.
- No independently labeled anomaly dataset is available
  for measuring anomaly detection accuracy.

For rigorous research comparisons, AIS and PSO should
be evaluated using equivalent computational budgets,
identical baseline architectures, multiple random seeds,
and consistent evaluation protocols.

---

## Future Enhancements

- Integration with real-time agricultural market APIs.
- Collection of historical multi-year agricultural data.
- Time-series commodity price forecasting.
- Weather-based agricultural price analysis.
- Supply and demand forecasting.
- Transportation cost integration.
- Market recommendation systems.
- Agricultural commodity profitability analysis.
- Geographic Information System integration.
- Interactive agricultural market dashboards.
- Explainable AI using SHAP and LIME.
- Group-based and temporal cross-validation.
- Automated hyperparameter optimization.
- Hybrid AIS-PSO optimization framework.
- Integration with XGBoost and LightGBM.
- Transformer-based agricultural price prediction.
- Cloud-based agricultural intelligence platforms.
- Mobile applications for farmers and agricultural traders.

---

## Reproducibility

The project uses a fixed random seed of 42 for dataset
splitting and model initialization where applicable.

Model configurations, evaluation metrics, optimized
hyperparameters, and training histories are stored in
YAML and JSON files.

Exact numerical reproducibility may vary depending on
hardware, TensorFlow versions, parallel processing,
and GPU operations.

Experimental results should be reported using held-out
test data rather than complete dataset predictions.

---

## Conclusion

The AI-Based Agricultural Market Price Disparity Detection
project demonstrates the application of machine learning,
deep learning, and nature-inspired optimization techniques
to agricultural market price analysis.

Random Forest and Artificial Neural Network models are
used to estimate agricultural benchmark prices, while
Artificial Immune System and Particle Swarm Optimization
algorithms explore improved model hyperparameters.

The framework identifies unusual agricultural price
deviations, generates market classifications, and provides
visual analytical reports for agricultural market research.

The project establishes a foundation for further
development of intelligent agricultural market monitoring,
commodity price estimation, and data-driven agricultural
decision-support systems.

---

## Author

**Sagnik Patra**

Department of Computer Science and Engineering

KIET Group of Institutions, Ghaziabad, Uttar Pradesh, India

### Research Interests

- Artificial Intelligence
- Machine Learning
- Deep Learning
- Artificial Immune Systems
- Particle Swarm Optimization
- Agricultural Data Analytics
- Nature-Inspired Optimization
- Intelligent Decision Support Systems

---

## Keywords

`Artificial Intelligence`
`Machine Learning`
`Deep Learning`
`Agricultural Market`
`Price Disparity Detection`
`Commodity Price Prediction`
`Artificial Immune System`
`AIS`
`Particle Swarm Optimization`
`PSO`
`Random Forest`
`Artificial Neural Network`
`Anomaly Detection`
`Agricultural Analytics`
`Hyperparameter Optimization`
`Benchmark Price Estimation`
`Precision Agriculture`
`Data Science`

---

## License

No license is currently specified.

Add an appropriate LICENSE file before distributing or
reusing the project under an open-source license.

---

## Acknowledgements

This project acknowledges the agricultural market data
providers and the open-source Python ecosystem, including
TensorFlow, Keras, Scikit-learn, Pandas, NumPy, Matplotlib,
and Seaborn, for supporting the development of intelligent
agricultural data analysis systems.

---

## Support

If you find this project useful for agricultural data
analytics, machine learning, or optimization research,
consider giving the repository a star on GitHub.

**AI-Based Agricultural Market Price Disparity Detection
using Machine Learning, Deep Learning, AIS and PSO.**
