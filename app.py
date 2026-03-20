import streamlit as st
import pickle
import numpy as np

# Load model
model = pickle.load(open("model.pkl", "rb"))

st.set_page_config(page_title="🚗 Vehicle Price Predictor", layout="wide")

# 🎨 PREMIUM UI CSS
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #141e30, #243b55);
    color: white;
}

.title {
    text-align: center;
    font-size: 50px;
    font-weight: bold;
    color: #00FFD1;
}

.card {
    background: rgba(255,255,255,0.08);
    padding: 20px;
    border-radius: 20px;
    backdrop-filter: blur(10px);
}

.result {
    background: linear-gradient(135deg, #00c853, #64dd17);
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    font-size: 28px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">🚗 AI Vehicle Price Predictor</div>', unsafe_allow_html=True)
st.markdown("---")

# Layout
col1, col2, col3 = st.columns(3)

with col1:
    km = st.slider("KMs Driven", 0, 500000, 20000)
    owner = st.selectbox("Owner", ["First Owner","Second Owner","Third Owner","Fourth & Above Owner"])

with col2:
    fuel = st.selectbox("Fuel Type", ["Petrol","Diesel","CNG","LPG"])
    seller = st.selectbox("Seller Type", ["Dealer","Individual","Trustmark Dealer"])

with col3:
    transmission = st.selectbox("Transmission", ["Manual","Automatic"])
    age = st.slider("Car Age (Years)", 0, 20, 5)

# Encoding maps
fuel_map = {"Petrol":0, "Diesel":1, "CNG":2, "LPG":3}
seller_map = {"Dealer":0, "Individual":1, "Trustmark Dealer":2}
trans_map = {"Manual":0, "Automatic":1}
owner_map = {
    "First Owner":0,
    "Second Owner":1,
    "Third Owner":2,
    "Fourth & Above Owner":3
}

# Predict
if st.button("🚀 Predict Price"):

    features = np.array([[km,
                          fuel_map[fuel],
                          seller_map[seller],
                          trans_map[transmission],
                          owner_map[owner],
                          age]])

    price = model.predict(features)[0]

    st.markdown(
        f'<div class="result">💰 Estimated Price: ₹ {round(price,2)}</div>',
        unsafe_allow_html=True
    )