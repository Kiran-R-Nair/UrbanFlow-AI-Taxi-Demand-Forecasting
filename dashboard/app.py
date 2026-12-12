# Import libraries for dashboard development.
import streamlit as st
import pandas as pd
from pathlib import Path

# Import date utilities for dashboard input controls.
from datetime import date

# Import Requests for FastAPI communication.
import requests


# Import Plotly for interactive demand visualizations.
import plotly.express as px

# Configure the Streamlit application.
st.set_page_config(
    page_title="UrbanFlow AI",
    page_icon="🚕",
    layout="wide"
)

# Define project paths.
project_path = Path(__file__).resolve().parent.parent
demand_path = project_path / "Dataset" / "Processed" / "zone_30min_demand_2024_01_03.parquet"

# Load zone information once and cache the results.
@st.cache_data
def load_zone_options():

    # Identify zones supported by the forecasting dataset.
    supported_zones = pd.read_parquet(
        demand_path,
        columns=["PULocationID"]
    )["PULocationID"].unique()

    # Locate and load the taxi zone lookup file.
    lookup_path = next(
        (project_path / "Dataset").rglob("taxi_zone_lookup.csv")
    )
    lookup = pd.read_csv(lookup_path)

    # Retain supported zones and create readable labels.
    lookup = lookup.loc[
        lookup["LocationID"].isin(supported_zones)
    ].copy()

    lookup["label"] = (
        lookup["LocationID"].astype(str)
        + " - " + lookup["Zone"]
        + " (" + lookup["Borough"] + ")"
    )

    # Return a mapping from display labels to zone IDs.
    return dict(zip(lookup["label"], lookup["LocationID"]))


# Prepare the taxi-zone dropdown options.
zone_options = load_zone_options()

# Display dashboard title.
st.title("🚕 UrbanFlow AI")
st.subheader("NYC Taxi Demand Forecasting")

st.write("Select a taxi zone to begin exploring demand.")

# Create the interactive zone selector.
selected_label = st.selectbox(
    "Select Taxi Pickup Zone",
    options=sorted(zone_options)
)

# Retrieve the numeric ID for the selected zone.
selected_zone_id = int(zone_options[selected_label])

# Display the selected zone information.
st.success(f"Selected Zone: {selected_label}")
st.write(f"Zone ID: {selected_zone_id}")


# Display the forecast date and time selection section.

# Display forecast date and time selection controls.
st.subheader("Forecast Date and Time")

# Organize date and time inputs into two columns.
date_col, time_col = st.columns(2)

# Create the forecast date selector.
with date_col:
    selected_date = st.date_input(
        "Select Forecast Date",
        value=date(2024, 3, 18),
        min_value=date(2024, 1, 8),
        max_value=date(2024, 3, 31),
        format="YYYY-MM-DD"
    )

# Generate 30-minute forecasting intervals.
time_options = [
    f"{hour:02d}:{minute:02d}"
    for hour in range(24)
    for minute in (0, 30)
]

# Create the forecast time selector.
with time_col:
    selected_time = st.selectbox(
        "Select Forecast Time (New York)",
        options=time_options
    )

# Display the selected forecast inputs.
st.write("Selected Date:", selected_date)
st.write("Selected Time:", selected_time)

# Inform users about the timezone.
st.info("Forecast times use the America/New_York timezone.")



# Load and cache the historical demand dataset.
@st.cache_data
def load_historical_demand():
    return pd.read_parquet(demand_path)


# Convert the selected New York date and time to UTC.
local_timestamp = pd.Timestamp(
    f"{selected_date} {selected_time}"
).tz_localize(
    "America/New_York",
    ambiguous="NaT",
    nonexistent="NaT"
)

# Reject invalid or ambiguous local timestamps.
if pd.isna(local_timestamp):
    st.error("The selected local time is invalid or ambiguous.")
    st.stop()

forecast_utc = local_timestamp.tz_convert("UTC")

# Retrieve historical observations for the selected taxi zone.
historical_df = load_historical_demand()

zone_history = historical_df.loc[
    (historical_df["PULocationID"] == selected_zone_id)
    & (historical_df["pickup_interval"] < forecast_utc)
].sort_values("pickup_interval").tail(336)

# Construct the expected sequence of historical timestamps.
expected_timestamps = pd.date_range(
    end=forecast_utc - pd.Timedelta(minutes=30),
    periods=336,
    freq="30min",
    tz="UTC"
)

# Verify that all required historical intervals are available.
if not pd.DatetimeIndex(
    zone_history["pickup_interval"]
).equals(expected_timestamps):
    st.warning("Complete historical data is unavailable for this selection.")
    st.stop()

# Extract chronologically ordered pickup counts.
historical_pickups = zone_history["pickup_count"].astype(int).tolist()


# Keep technical verification details available without
# overcrowding the main prediction interface.
with st.expander("Historical Data Details", expanded=False):

    # Display the validated forecast timestamp.
    st.write("Forecast Time (UTC):", forecast_utc)

    # Display the historical observation count.
    st.write("Historical Observations:", len(historical_pickups))

    # Display the historical lag values used for verification.
    st.write("Lag 1:", historical_pickups[-1])
    st.write("Lag 48:", historical_pickups[-48])
    st.write("Lag 336:", historical_pickups[0])

    # Confirm successful historical data validation.
    st.success("Historical demand data validated successfully.")


# Display the demand prediction section.
st.subheader("Taxi Demand Prediction")

# Define the local FastAPI prediction endpoint.
api_url = "http://127.0.0.1:8000/predict"

# Create a button to request a forecast.
if st.button("Predict Taxi Demand", type="primary"):

    # Prepare the request using validated dashboard inputs.
    prediction_request = {
        "zone_id": selected_zone_id,
        "forecast_time_utc": forecast_utc.isoformat(),
        "historical_pickups": historical_pickups
    }

    try:
        # Send the forecasting request to the FastAPI backend.
        response = requests.post(
            api_url,
            json=prediction_request,
            timeout=30
        )

        # Raise an exception if the API returns an HTTP error.
        response.raise_for_status()

        # Extract the model prediction from the API response.
        prediction_result = response.json()
        predicted_pickups = float(
            prediction_result["predicted_pickups"]
        )

        # Display the predicted demand.
        st.metric(
            label="Predicted Taxi Pickups (30 Minutes)",
            value=f"{predicted_pickups:.2f}"
        )

        # Display the forecasting details.
        st.write("Taxi Zone:", selected_label)
        st.write("Forecast Date:", selected_date)
        st.write("Forecast Time (New York):", selected_time)
        st.write("Model:", prediction_result["model_name"])

        st.success("Demand prediction generated successfully.")

        
        # Retrieve the actual pickup count for the forecast interval.
        actual_data = historical_df.loc[
            (historical_df["PULocationID"] == selected_zone_id)
            & (historical_df["pickup_interval"] == forecast_utc),
            "pickup_count"
        ]

        # Compare predictions only when actual observations exist.
        if len(actual_data) == 1:

            actual_pickups = int(actual_data.iloc[0])

            # Prepare actual and predicted values for visualization.
            comparison_df = pd.DataFrame({
                "Demand Type": ["Actual", "Predicted"],
                "Pickup Count": [actual_pickups, predicted_pickups],
                "Display Value": [
                    str(actual_pickups),
                    f"{predicted_pickups:.2f}"
                ]
            })

            # Create the interactive comparison chart.
            comparison_fig = px.bar(
                comparison_df,
                x="Demand Type",
                y="Pickup Count",
                color="Demand Type",
                title="Actual vs. Predicted Taxi Pickups",
                text="Display Value"
            )

            comparison_fig.update_layout(
                showlegend=False,
                yaxis_title="Number of Pickups",
                xaxis_title="Demand Type"
            )

            # Display the comparison chart.
            st.plotly_chart(comparison_fig, width="stretch")

            # Calculate the absolute prediction error.
            absolute_error = abs(actual_pickups - predicted_pickups)

            st.write("Actual Pickups:", actual_pickups)
            st.write("Predicted Pickups:", round(predicted_pickups, 2))
            st.write("Absolute Prediction Error:", round(absolute_error, 2))

        else:
            st.info("Actual pickup data is unavailable for this interval.")


    except requests.exceptions.RequestException as error:
        # Handle API connection failures and HTTP errors.
        st.error(f"FastAPI request failed: {error}")

    except (KeyError, TypeError, ValueError) as error:
        # Handle missing or invalid prediction response values.
        st.error(f"Invalid prediction response: {error}")


# Display the historical demand visualization section.
st.subheader("Historical Taxi Pickup Demand")

# Select the previous 48 half-hour intervals (24 hours).
chart_data = zone_history.tail(48).copy()

# Convert UTC timestamps to New York local time.
chart_data["pickup_time_ny"] = (
    chart_data["pickup_interval"]
    .dt.tz_convert("America/New_York")
)

# Create an interactive historical demand line chart.
historical_fig = px.line(
    chart_data,
    x="pickup_time_ny",
    y="pickup_count",
    markers=True,
    title="Taxi Pickup Demand - Previous 24 Hours",
    labels={
        "pickup_time_ny": "Time (New York)",
        "pickup_count": "Number of Pickups"
    }
)

# Improve the chart layout and readability.
historical_fig.update_layout(
    hovermode="x unified",
    xaxis_title="Time (New York)",
    yaxis_title="Taxi Pickups"
)

# Display the interactive chart in Streamlit.
st.plotly_chart(
    historical_fig,
    width="stretch"
)

# Display historical demand summary.
st.write("Historical Intervals Displayed:", len(chart_data))
st.write("Total Pickups:", int(chart_data["pickup_count"].sum()))
st.write("Average Pickups per Interval:",
         round(chart_data["pickup_count"].mean(), 2))
