import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# ------------------------------------------------
# Load Model and Scaler
# ------------------------------------------------

model = joblib.load("Random_Forest_income.pkl")
scaler = joblib.load("scaler.pkl")

# ------------------------------------------------
# Page Config
# ------------------------------------------------

st.set_page_config(
    page_title="Income Prediction Dashboard",
    page_icon="💰",
    layout="wide"
)

# ------------------------------------------------
# Custom Styling
# ------------------------------------------------

st.markdown("""
<style>

.stApp{
background: linear-gradient(to right,#eef2f3,#d9e4f5);
}

.main-title{
text-align:center;
font-size:42px;
font-weight:700;
color:#1f4e79;
margin-bottom:10px;
}

.project-desc{
text-align:center;
font-size:18px;
color:#0b3d91;
margin-bottom:25px;
font-weight:500;
}

.stat-card{
background:white;
padding:12px;
border-radius:10px;
box-shadow:0px 3px 10px rgba(0,0,0,0.07);
text-align:center;
height:95px;
}

.stat-title{
font-size:14px;
color:#555;
}

.stat-value{
font-size:22px;
font-weight:bold;
color:#1f4e79;
}

.card{
background:white;
padding:25px;
border-radius:12px;
box-shadow:0px 4px 15px rgba(0,0,0,0.08);
}

.sidebar-title{
text-align:center;
font-size:20px;
font-weight:bold;
margin-bottom:10px;
}

</style>
""", unsafe_allow_html=True)

# ------------------------------------------------
# Footer (LEFT ABOVE TITLE)
# ------------------------------------------------

st.markdown("""
Created by **Archit Tomar**  
Machine Learning Project • Streamlit Deployment
""")

# ------------------------------------------------
# Title
# ------------------------------------------------

st.markdown(
'<div class="main-title">💰 Income Prediction Dashboard</div>',
unsafe_allow_html=True
)

# ------------------------------------------------
# Description
# ------------------------------------------------

st.markdown(
"""
<div class="project-desc">
Predict whether a person's income exceeds 50K using demographic and employment features processed through machine learning.<br>
Random Forest classification with preprocessing and scaling enables accurate predictions from real-world census-based income data.
</div>
""",
unsafe_allow_html=True
)

# ------------------------------------------------
# Banner
# ------------------------------------------------

st.markdown(
"""
<div style="
background: linear-gradient(90deg,#e3f2fd,#f1f8ff);
padding:40px;
border-radius:12px;
text-align:center;
margin-bottom:25px;
">

<h3 style="color:#1f4e79;">
Predict Income Using Machine Learning
</h3>

<p style="color:#444;font-size:16px;">
Enter demographic and employment details in the sidebar to estimate whether an individual's income exceeds 50K using a trained Random Forest model.
</p>

</div>
""",
unsafe_allow_html=True
)

# ------------------------------------------------
# Statistics Row
# ------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="stat-card">
    <div class="stat-title">Dataset Size</div>
    <div class="stat-value">32537</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="stat-card">
    <div class="stat-title">Model Used</div>
    <div class="stat-value">Random Forest</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="stat-card">
    <div class="stat-title">Accuracy</div>
    <div class="stat-value">86%</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ------------------------------------------------
# Sidebar Title
# ------------------------------------------------

st.sidebar.markdown('<div class="sidebar-title">Input Features</div>', unsafe_allow_html=True)

# ------------------------------------------------
# Sidebar Inputs
# ------------------------------------------------

age = st.sidebar.slider("**Age**",18,70,30)

workclass = st.sidebar.selectbox("**Workclass**",
["Private","Self-emp-not-inc","Self-emp-inc","Federal-gov",
"Local-gov","State-gov","Without-pay"])

education = st.sidebar.selectbox("**Education**",
["Bachelors","HS-grad","Masters","Doctorate","11th","12th",
"1st-4th","5th-6th","7th-8th","9th","Assoc-acdm","Assoc-voc",
"Prof-school","Preschool"])

marital_status = st.sidebar.selectbox("**Marital Status**",
["Married-civ-spouse","Married-AF-spouse","Married-spouse-absent",
"Never-married","Separated","Widowed"])

occupation = st.sidebar.selectbox("**Occupation**",
["Armed-Forces","Craft-repair","Exec-managerial","Farming-fishing",
"Handlers-cleaners","Machine-op-inspct","Other-service",
"Priv-house-serv","Prof-specialty","Protective-serv",
"Sales","Tech-support","Transport-moving"])

relationship = st.sidebar.selectbox("**Relationship**",
["Husband","Not-in-family","Own-child","Unmarried",
"Wife","Other-relative"])

race = st.sidebar.selectbox("**Race**",
["White","Black","Asian-Pac-Islander","Other"])

sex = st.sidebar.selectbox("**Sex**",["Male","Female"])

capital_gain = st.sidebar.number_input("**Capital Gain**",0,100000,0)
capital_loss = st.sidebar.number_input("**Capital Loss**",0,5000,0)

hours_per_week = st.sidebar.slider("**Hours per Week**",1,100,40)

native_country = st.sidebar.text_input("**Native Country**","United-States")

# ------------------------------------------------
# DataFrame
# ------------------------------------------------

df = pd.DataFrame({
"age":[age],
"workclass":[workclass],
"education":[education],
"marital-status":[marital_status],
"occupation":[occupation],
"relationship":[relationship],
"race":[race],
"sex":[sex],
"capital-gain":[capital_gain],
"capital-loss":[capital_loss],
"hours-per-week":[hours_per_week],
"native-country":[native_country]
})

# ------------------------------------------------
# Transformations
# ------------------------------------------------

df["capital-gain_log"] = np.cbrt(df["capital-gain"])
df["capital-loss_log"] = np.sqrt(df["capital-loss"])

df.drop(["capital-gain","capital-loss"],axis=1,inplace=True)

df = pd.get_dummies(df,drop_first=True)

df = df.reindex(columns=scaler.feature_names_in_,fill_value=0)

scaled_df = pd.DataFrame(
    scaler.transform(df),
    columns=scaler.feature_names_in_
)

# ------------------------------------------------
# Prediction
# ------------------------------------------------

if st.sidebar.button("Predict Income"):

    prediction = model.predict(scaled_df)[0]
    probability = model.predict_proba(scaled_df)[0][1]

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="card">',unsafe_allow_html=True)

        st.subheader("Prediction Result")

        if prediction == 1:
            st.markdown("<h2 style='color:#0b8457;'>Income > 50K 💰</h2>",unsafe_allow_html=True)
        else:
            st.markdown("<h2 style='color:#b00020;'>Income ≤ 50K</h2>",unsafe_allow_html=True)

        st.metric("Probability of High Income",f"{probability*100:.2f}%")

        st.caption(
        "This probability indicates how confident the model is that the individual's income is greater than 50K based on the provided information."
        )

        st.markdown('</div>',unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card">',unsafe_allow_html=True)

        st.subheader("Model Feature Importance")

        importance_df = pd.DataFrame({
        "Feature":scaler.feature_names_in_,
        "Importance":model.feature_importances_
        }).sort_values(by="Importance",ascending=False).head(12)

        fig, ax = plt.subplots()
        ax.barh(importance_df["Feature"],importance_df["Importance"])
        ax.invert_yaxis()

        st.pyplot(fig)

        st.markdown('</div>',unsafe_allow_html=True)