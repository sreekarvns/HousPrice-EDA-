import streamlit as st
import pickle
import numpy as np

import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --- Load model, scaler, and data ---
@st.cache_resource
def load_all():
    model = pickle.load(open('models/model.pkl', 'rb'))
    scaler = pickle.load(open('models/scaler.pkl', 'rb'))
    df = pd.read_csv(r"C:\Users\Lenovo\Downloads\india_housing_prices.csv")
    city_map = {v: k for k, v in enumerate(sorted(df['City'].astype(str).str.title().unique()))}
    property_type_map = {v: k for k, v in enumerate(sorted(df['Property_Type'].astype(str).str.title().unique()))}
    state_map = {v: k for k, v in enumerate(sorted(df['State'].astype(str).str.title().unique()))}
    furnished_map = {v: k for k, v in enumerate(sorted(df['Furnished_Status'].astype(str).str.title().unique()))}
    return model, scaler, df, city_map, property_type_map, state_map, furnished_map

model, scaler, df, city_map, property_type_map, state_map, furnished_map = load_all()

st.title('🏠 House Price Prediction App')
st.write('Enter the details below to predict the house price:')

# --- Sidebar: Project summary and cleaning ---
st.sidebar.title('🏠 Agent-based House Prediction Assistant')
st.sidebar.markdown('''
**Project:** Analyze the Indian housing market and predict house prices for the next 5 years.

**Goal:** Forecast residential property prices to support investment planning and decision-making.

**Data Cleaning:**
- Handled missing values
- Removed duplicates
- Treated outliers
- Standardized location, property type, and price units
''')

# --- Main tabs ---
tab1, tab2, tab3 = st.tabs(["Prediction", "EDA", "5-Year Forecast"])

with tab1:
    st.header('Predict House Price')
    st.write('Enter the details below to predict the house price:')
    size = st.number_input('Size in Sq.Ft', min_value=100, max_value=10000, value=1000, key='size_input')
    bhk = st.number_input('BHK', min_value=1, max_value=10, value=2, key='bhk_input')
    age = st.number_input('Age of Property', min_value=0, max_value=100, value=5, key='age_input')
    floor_no = st.number_input('Floor No', min_value=0, max_value=100, value=1, key='floor_no_input')
    total_floors = st.number_input('Total Floors', min_value=1, max_value=100, value=5, key='total_floors_input')
    price_per_sqft = st.number_input('Price per Sq.Ft', min_value=100, max_value=100000, value=5000, key='price_per_sqft_input')
    city_names = list(city_map.keys())
    city_selected = st.selectbox('City', city_names, help='Select the city. Encoded value will be used for prediction.', key='city_select_tab1')
    city = city_map[city_selected]
    property_type_names = list(property_type_map.keys())
    property_type_selected = st.selectbox('Property Type', property_type_names, help='Select the property type. Encoded value will be used for prediction.', key='property_type_select_tab1')
    property_type = property_type_map[property_type_selected]
    state_names = list(state_map.keys())
    state_selected = st.selectbox('State', state_names, help='Select the state. Encoded value will be used for prediction.', key='state_select_tab1')
    state = state_map[state_selected]
    furnished_names = list(furnished_map.keys())
    furnished_selected = st.selectbox('Furnished Status', furnished_names, help='Select the furnished status. Encoded value will be used for prediction.', key='furnished_select_tab1')
    furnished = furnished_map[furnished_selected]
    if st.button('Predict Price', key='predict_button_tab1'):
        features = np.array([[size, bhk, age, floor_no, total_floors, price_per_sqft, city, property_type, state, furnished]])
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        st.success(f'Predicted House Price: ₹{prediction:.2f} Lakhs')
        # 5-year forecast
        st.markdown('---')
        st.subheader('5-Year Price Forecast')
        growth_rate = 0.08
        years = [2026, 2027, 2028, 2029, 2030, 2031]
        prices = [prediction * (1 + growth_rate) ** i for i in range(0, 6)]
        forecast_df = pd.DataFrame({'Year': years, 'Predicted Price (Lakhs)': prices})
        st.line_chart(forecast_df.set_index('Year'))
        st.table(forecast_df)

with tab2:
    st.header('Exploratory Data Analysis (EDA)')
    st.markdown('---')
    st.subheader('Price Distribution')
    fig1, ax1 = plt.subplots()
    ax1.hist(df['Price_in_Lakhs'], bins=50, color='skyblue', edgecolor='black')
    ax1.set_xlabel('Price (Lakhs)')
    ax1.set_ylabel('Count')
    st.pyplot(fig1)

    st.subheader('Price by City (Top 10)')
    top_cities = df.groupby('City')['Price_in_Lakhs'].mean().nlargest(10)
    fig2, ax2 = plt.subplots()
    top_cities.plot(kind='bar', ax=ax2, color='purple')
    ax2.set_ylabel('Avg Price (Lakhs)')
    st.pyplot(fig2)

    st.subheader('Price by Property Type')
    fig3, ax3 = plt.subplots()
    df.groupby('Property_Type')['Price_in_Lakhs'].mean().plot(kind='bar', ax=ax3, color='coral')
    ax3.set_ylabel('Avg Price (Lakhs)')
    st.pyplot(fig3)

    st.subheader('Price by BHK')
    fig4, ax4 = plt.subplots()
    df.groupby('BHK')['Price_in_Lakhs'].mean().plot(kind='bar', ax=ax4, color='green')
    ax4.set_ylabel('Avg Price (Lakhs)')
    st.pyplot(fig4)

    st.subheader('Correlation Heatmap')
    fig5, ax5 = plt.subplots(figsize=(8, 6))
    sns.heatmap(df.select_dtypes(include=[np.number]).corr(), annot=True, cmap='coolwarm', fmt='.2f', ax=ax5)
    st.pyplot(fig5)

with tab3:
    st.header('5-Year Price Forecast (Example)')
    st.write('Enter a base price to see a sample 5-year forecast:')
    base_price = st.number_input('Base Price (Lakhs)', min_value=1.0, value=100.0, key='base_price_input')
    growth_rate = 0.08
    years = [2026, 2027, 2028, 2029, 2030, 2031]
    prices = [base_price * (1 + growth_rate) ** i for i in range(0, 6)]
    forecast_df = pd.DataFrame({'Year': years, 'Predicted Price (Lakhs)': prices})
    st.line_chart(forecast_df.set_index('Year'))
    st.table(forecast_df)

age = st.number_input('Age of Property', min_value=0, max_value=100, value=5)
floor_no = st.number_input('Floor No', min_value=0, max_value=100, value=1)
total_floors = st.number_input('Total Floors', min_value=1, max_value=100, value=5)
price_per_sqft = st.number_input('Price per Sq.Ft', min_value=100, max_value=100000, value=5000)



# Selectboxes for encoded categorical fields
city_names = list(city_map.keys())
city_selected = st.selectbox('City', city_names, help='Select the city. Encoded value will be used for prediction.', key='city_select_outside')
city = city_map[city_selected]

property_type_names = list(property_type_map.keys())
property_type_selected = st.selectbox('Property Type', property_type_names, help='Select the property type. Encoded value will be used for prediction.', key='property_type_select_outside')
property_type = property_type_map[property_type_selected]

state_names = list(state_map.keys())
state_selected = st.selectbox('State', state_names, help='Select the state. Encoded value will be used for prediction.', key='state_select_outside')
state = state_map[state_selected]

furnished_names = list(furnished_map.keys())
furnished_selected = st.selectbox('Furnished Status', furnished_names, help='Select the furnished status. Encoded value will be used for prediction.', key='furnished_select_outside')
furnished = furnished_map[furnished_selected]

if st.button('Predict Price', key='predict_button_outside'):
    features = np.array([[size, bhk, age, floor_no, total_floors, price_per_sqft, city, property_type, state, furnished]])
    st.write('Input features:', features)
    features_scaled = scaler.transform(features)
    st.write('Scaled features:', features_scaled)
    prediction = model.predict(features_scaled)[0]
    st.success(f'Predicted House Price: ₹{prediction:.2f} Lakhs')