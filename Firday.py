import streamlit as st
import joblib
import numpy as np
import matplotlib.pyplot as plt

# 加载训练好的随机森林模型
model = joblib.load("rf.pkl")

# 页面标题
st.title("Brucellosis Chronicity Predictor (Random Forest)")  

# Sidebar 输入
st.sidebar.header("Input Patient Data")  

# 输入特征（范围统一设置为 0.01 - 10000）
BUN = st.sidebar.number_input("Blood Urea Nitrogen (BUN, mmol/L):", 
                              min_value=0.01, max_value=10000.0, value=5.0, step=0.1)
HDL_C = st.sidebar.number_input("HDL-C (mmol/L):", 
                                min_value=0.01, max_value=10000.0, value=1.2, step=0.1)
ALT = st.sidebar.number_input("Alanine Aminotransferase (ALT, U/L):", 
                              min_value=0.01, max_value=10000.0, value=30.0, step=0.1)
Eosinophils = st.sidebar.number_input("Eosinophils (×10⁹/L):", 
                                      min_value=0.01, max_value=10000.0, value=0.2, step=0.01)
TG = st.sidebar.number_input("Triglycerides (TG, mmol/L):", 
                             min_value=0.01, max_value=10000.0, value=1.5, step=0.1)
UA = st.sidebar.number_input("Uric Acid (UA, µmol/L):", 
                             min_value=0.01, max_value=10000.0, value=350.0, step=1.0)
PA = st.sidebar.number_input("Prealbumin (PA, mg/L):", 
                             min_value=0.01, max_value=10000.0, value=300.0, step=1.0)
GLB = st.sidebar.number_input("Globulin (GLB, g/L):", 
                              min_value=0.01, max_value=10000.0, value=30.0, step=0.1)

# 收集特征，顺序要与训练时一致
feature_values = [BUN, HDL_C, ALT, Eosinophils, TG, UA, PA, GLB]
features = np.array([feature_values])  # shape (1, n_features)

# 预测按钮
if st.button("Make Prediction"):
    predicted_class = model.predict(features)[0]
    predicted_proba = model.predict_proba(features)[0]

    st.subheader("Prediction Results")
    st.write(f"**Predicted Class:** {predicted_class}")
    st.write(f"**Prediction Probabilities:** {predicted_proba}")

    probability = predicted_proba[predicted_class] * 100
    if predicted_class == 1:
        advice = f"High risk of chronic Brucellosis ({probability:.1f}%). Please seek medical consultation."
    else:
        advice = f"Low risk of chronic Brucellosis ({probability:.1f}%). Maintain healthy lifestyle."
    st.write(advice)

    # 可视化预测概率
    sample_prob = {'Not chronic': predicted_proba[0], 'Chronic': predicted_proba[1]}
    fig, ax = plt.subplots(figsize=(8,3))
    ax.barh(list(sample_prob.keys()), list(sample_prob.values()), 
            color=['#512b58','#fe346e'])
    ax.set_title("Prediction Probability", fontsize=16, fontweight='bold')
    ax.set_xlabel("Probability", fontsize=12, fontweight='bold')
    ax.set_ylabel("Classes", fontsize=12, fontweight='bold')
    for i, v in enumerate(sample_prob.values()):
        ax.text(v + 0.01, i, f"{v:.2f}", va='center', fontsize=12, fontweight='bold')
    st.pyplot(fig)


