# ✍️ Handwritten Digit Recognition



![Python](https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python)




![Streamlit](https://img.shields.io/badge/Streamlit-App-red?style=for-the-badge&logo=streamlit)




![ML](https://img.shields.io/badge/Accuracy-99.4%25-brightgreen?style=for-the-badge)



> Draw a digit (0-9) and ML model predicts it instantly!

---

## 🖥️ App Screenshots

### Prediction Result


![Prediction](reports/SS1.png)



### Result Output


![Result](reports/SS2.png)



---

## 🎯 Features
- ✅ Draw on canvas — predict instantly
- ✅ 99.4% accuracy
- ✅ Top 3 predictions shown
- ✅ Random Forest model

## 🚀 How To Run
```bash
pip install -r requirements.txt
python data/generate_dataset.py
python src/train.py
streamlit run app.py
