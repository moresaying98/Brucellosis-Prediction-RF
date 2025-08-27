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

# 输入特征（注意顺序必须与训练模型一致）
Ures = st.sidebar.number_input("Urea (Ures):", min_value=10.0, max_value=200.0, value=50.0, step=0.1)
HDL_C = st.sidebar.number_input("HDL-C:", min_value=20.0, max_value=150.0, value=50.0, step=0.1)
ALT = st.sidebar.number_input("Alanine Aminotransferase (ALT):", min_value=0.0, max_value=200.0, value=35.0, step=0.1)
Eosinophil = st.sidebar.number_input("Eosinophil Count:", min_value=0.0, max_value=500.0, value=80.0, step=0.1)
TG = st.sidebar.number_input("Triglycerides (TG):", min_value=0.0, max_value=1000.0, value=150.0, step=0.1)
UA = st.sidebar.number_input("Uric Acid (UA):", min_value=1.0, max_value=15.0, value=5.0, step=0.1)
PA = st.sidebar.number_input("Prothrombin Activity (PA):", min_value=40.0, max_value=150.0, value=100.0, step=0.1)
GLB = st.sidebar.number_input("Globulin (GLB):", min_value=10.0, max_value=50.0, value=20.0, step=0.1)

# 收集特征，顺序要与训练时一致
feature_values = [Ures, HDL_C, ALT, Eosinophil, TG, UA, PA, GLB]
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
