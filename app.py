import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

# ---------------------------------------
# Page Configuration
# ---------------------------------------

st.set_page_config(
    page_title="Used Car Price Prediction",
    page_icon="🚗",
    layout="centered"
)

st.title("🚗 Used Car Price Prediction")
st.write("### Ridge Regression Model")

st.divider()

# ---------------------------------------
# Load Dataset
# ---------------------------------------

df = pd.read_csv("used_car_price_ridge.csv")

X = df.drop("price", axis=1)
y = df["price"]

# ---------------------------------------
# Train Test Split
# ---------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------------------------------
# Feature Scaling
# ---------------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------
# Train Ridge Model
# ---------------------------------------

model = Ridge(alpha=1.0)

model.fit(X_train_scaled, y_train)

st.success("✅ Ridge Regression Model Trained Successfully")

st.divider()

st.subheader("Enter Car Details")

car_id = st.number_input(
    "Car ID",
    min_value=1,
    value=16
)

car_age = st.slider(
    "Car Age (Years)",
    0,
    20,
    5
)

mileage = st.number_input(
    "Mileage (km)",
    min_value=0,
    max_value=300000,
    value=50000,
    step=1000
)

engine_size = st.selectbox(
    "Engine Size (cc)",
    [1200,1300,1400,1500,1600,1700,1800,1900,2000]
)

horsepower = st.slider(
    "Horsepower",
    50,
    250,
    120
)

torque = st.slider(
    "Torque",
    80,
    300,
    160
)

fuel_efficiency = st.slider(
    "Fuel Efficiency (km/l)",
    8,
    30,
    18
)

service_history = st.slider(
    "Service History",
    1,
    10,
    7
)

owner_count = st.slider(
    "Number of Owners",
    1,
    5,
    2
)

insurance_score = st.slider(
    "Insurance Score",
    50,
    100,
    85
)

st.divider()

# ---------------------------------------
# Prediction
# ---------------------------------------

if st.button("Predict Car Price"):

    input_df = pd.DataFrame({

        "car_id":[car_id],
        "car_age":[car_age],
        "mileage":[mileage],
        "engine_size":[engine_size],
        "horsepower":[horsepower],
        "torque":[torque],
        "fuel_efficiency":[fuel_efficiency],
        "service_history":[service_history],
        "owner_count":[owner_count],
        "insurance_score":[insurance_score]

    })

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]

    prediction = max(100000, prediction)

    st.success("### 🚘 Estimated Used Car Price")

    st.metric(
        label="Predicted Price",
        value=f"₹ {prediction:,.0f}"
    )

    st.progress(min(int(prediction/10000),100))

    st.divider()

    if prediction >= 700000:

        st.success("🌟 Excellent Market Value")

    elif prediction >= 550000:

        st.success("😊 High Market Value")

    elif prediction >= 400000:

        st.info("👍 Good Market Value")

    elif prediction >= 250000:

        st.warning("🙂 Average Market Value")

    else:

        st.error("⚠ Low Market Value")

    st.subheader("Recommendation")

    if car_age > 10:
        st.write("✔ Older cars generally have lower resale value.")

    if mileage > 100000:
        st.write("✔ High mileage reduces resale price.")

    if owner_count > 2:
        st.write("✔ Multiple owners may reduce buyer confidence.")

    if service_history >= 8:
        st.write("✔ Excellent service history increases resale value.")

    if insurance_score >= 90:
        st.write("✔ High insurance score positively affects resale value.")

st.divider()

if st.checkbox("Show Dataset"):
    st.dataframe(df)

if st.checkbox("Dataset Statistics"):
    st.write(df.describe())