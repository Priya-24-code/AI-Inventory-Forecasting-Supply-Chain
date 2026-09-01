import streamlit as st
import pandas as pd
import numpy as np
import os

from sklearn.ensemble import RandomForestRegressor


# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="AI Inventory Forecasting",
    page_icon="📦",
    layout="wide"
)


# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("📦 AI-Powered Inventory Forecasting & Supply Chain Intelligence")

st.write(
    "An AI-based system for demand forecasting, inventory monitoring "
    "and intelligent reorder recommendations."
)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():

    orders = pd.read_csv("orders.csv")
    inventory = pd.read_csv("inventory.csv")

    orders["Order_Date"] = pd.to_datetime(
        orders["Order_Date"],
        errors="coerce"
    )

    return orders, inventory


try:

    orders, inventory = load_data()

except Exception as e:

    st.error("❌ CSV files could not be loaded.")

    st.info(
        "Make sure orders.csv and inventory.csv are present "
        "in the same folder as app.py."
    )

    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.header("🔎 Product Selection")

product_ids = inventory["Product_ID"].unique()

selected_product = st.sidebar.selectbox(
    "Select Product",
    product_ids
)


# --------------------------------------------------
# FILTER DATA
# --------------------------------------------------

product_orders = orders[
    orders["Product_ID"] == selected_product
].copy()

product_inventory = inventory[
    inventory["Product_ID"] == selected_product
].copy()


# --------------------------------------------------
# CURRENT STOCK
# --------------------------------------------------

current_stock = product_inventory["Current_Stock"].sum()


# --------------------------------------------------
# DEMAND FORECASTING
# --------------------------------------------------

if len(product_orders) >= 3:

    monthly_demand = (
        product_orders
        .set_index("Order_Date")
        .resample("ME")["Quantity"]
        .sum()
        .reset_index()
    )

    monthly_demand["Month_Number"] = np.arange(
        len(monthly_demand)
    )

    X = monthly_demand[["Month_Number"]]
    y = monthly_demand["Quantity"]

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X, y)

    next_month_number = len(monthly_demand)

    future_X = pd.DataFrame({
        "Month_Number": [next_month_number]
    })

    predicted_demand = model.predict(future_X)[0]

else:

    predicted_demand = product_orders["Quantity"].mean()


predicted_demand = max(0, round(predicted_demand))


# --------------------------------------------------
# REORDER RECOMMENDATION
# --------------------------------------------------

if current_stock < predicted_demand:

    recommendation = "🚨 REORDER REQUIRED"

    recommended_order = predicted_demand - current_stock

else:

    recommendation = "✅ STOCK SUFFICIENT"

    recommended_order = 0


# --------------------------------------------------
# KPI CARDS
# --------------------------------------------------

col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "Product ID",
        selected_product
    )


with col2:

    st.metric(
        "Current Stock",
        int(current_stock)
    )


with col3:

    st.metric(
        "Predicted Demand",
        int(predicted_demand)
    )


with col4:

    st.metric(
        "Recommended Order",
        int(recommended_order)
    )


# --------------------------------------------------
# RECOMMENDATION
# --------------------------------------------------

st.subheader("📢 Inventory Recommendation")

if current_stock < predicted_demand:

    st.error(recommendation)

else:

    st.success(recommendation)


# --------------------------------------------------
# DEMAND HISTORY
# --------------------------------------------------

st.subheader("📈 Historical Demand")

if len(product_orders) > 0:

    monthly_chart = (
        product_orders
        .set_index("Order_Date")
        .resample("ME")["Quantity"]
        .sum()
    )

    st.line_chart(monthly_chart)

else:

    st.warning("No order history available for this product.")


# --------------------------------------------------
# INVENTORY DETAILS
# --------------------------------------------------

st.subheader("📦 Inventory Details")

st.dataframe(
    product_inventory,
    use_container_width=True
)


# --------------------------------------------------
# ORDER DETAILS
# --------------------------------------------------

st.subheader("🧾 Recent Orders")

st.dataframe(
    product_orders.tail(10),
    use_container_width=True
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.caption(
    "AI-Powered Inventory Forecasting & Supply Chain Intelligence | "
    "Python • Pandas • Scikit-learn • Random Forest • Streamlit"
)