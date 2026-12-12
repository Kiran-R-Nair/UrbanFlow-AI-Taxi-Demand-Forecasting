
# UrbanFlow AI
## NYC Zone-Level Taxi Demand Forecasting

### Project Overview

UrbanFlow AI is an end-to-end machine learning and deep learning project designed to forecast NYC taxi pickup demand at the zone level in 30-minute intervals.

The project integrates historical demand analysis, feature engineering, predictive modeling, an interactive Streamlit application, FastAPI, and AWS EC2 deployment.

### Business Problem

Taxi demand varies across locations, days, and hours.

Accurate demand forecasting can support transportation operators in anticipating pickup demand and improving vehicle allocation decisions.

### Dataset

- Source: NYC Taxi and Limousine Commission (TLC)
- Dataset: NYC Yellow Taxi Trip Records
- Period: January–March 2024
- Forecasting regions: 262 taxi zones
- Forecasting frequency: 30 minutes
- Target variable: Pickup count

### Technologies

- Python, Pandas, NumPy
- Scikit-learn and XGBoost
- LSTM Deep Learning
- FastAPI and Pydantic
- Streamlit and Plotly
- AWS EC2 and Ubuntu
- systemd and SSH

### Forecasting Approach

The project uses chronological data preparation and evaluation to prevent future information leakage.

Machine learning and LSTM models were evaluated, with XGBoost selected for final deployment based on predictive performance.

The deployed model uses historical pickup counts, temporal features, and engineered lag and rolling features to forecast demand.

### Final Model Performance

- Selected Model: XGBoost
- Test MAE: 1.74 pickups
- Test RMSE: 5.38 pickups
- Test WAPE: 19.39%

### Web Application

The Streamlit application supports:

- Taxi-zone selection
- Forecast date and time selection
- 30-minute demand prediction
- Historical pickup-demand visualization
- Actual-versus-predicted demand comparison

### Cloud Deployment

UrbanFlow AI was deployed on AWS EC2 using separate FastAPI and Streamlit services managed by systemd.

The cloud application was tested successfully using SSH port forwarding.


### System Architecture

```mermaid
flowchart TD
    A["User Browser"]
    B["Secure SSH Tunnel"]
    C["Streamlit Dashboard - AWS EC2"]
    D["Historical Taxi Demand Dataset"]
    E["Taxi Zone Lookup"]
    F["FastAPI Prediction Endpoint"]
    G["Trained XGBoost Model"]
    H["30-Minute Demand Forecast"]

    A --> B
    B --> C
    D --> C
    E --> C
    C -->|"Zone, UTC time, 336 historical counts"| F
    F --> G
    G --> F
    F --> H
    H --> C
```


### Running the Application Locally

**Prerequisites**
- Python environment with the required dependencies
- Trained XGBoost model and metadata
- Processed historical taxi demand dataset
- Taxi zone lookup dataset

**1. Activate the Python environment**

```powershell
conda activate urbanflow_env
```

**2. Start the FastAPI backend**

From the project root:

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Verify the backend at:

http://127.0.0.1:8000/health

**3. Start the Streamlit dashboard**

Open a separate terminal:

```powershell
python -m streamlit run dashboard/app.py
```

**4. Open the application**

Navigate to:

http://localhost:8501

Select a taxi zone, historical forecast date, and time, then click **Predict Taxi Demand**.

**Note:** The local application uses the saved model and processed datasets. The AWS deployment is configured separately and is accessible through an SSH tunnel.

### Limitations

- The application currently demonstrates historical forecasting using January–March 2024 data.
- Each prediction requires 336 preceding half-hour pickup observations.
- Live data ingestion is not implemented.
- The AWS-hosted application currently uses private SSH access rather than a public website.