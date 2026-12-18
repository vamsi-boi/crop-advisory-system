# 🌾 Crop Advisory System (Streamlit App)

A simple and interactive web application that recommends the most suitable crop to grow based on input soil parameters and environmental conditions, built using Streamlit and machine learning.

📊 Project presentation: [CropAdvisoryPresentation.pptx](https://github.com/user-attachments/files/21392550/CropAdvisoryPresentation.pptx)

## 👥 Team Members

-  Member 1: 24CSEAIML137
             24UG010633
             VAMSI KRISHNA PATNAIK
-  Member 2: 24CSEAIML180
             24UG010676
             DANDU TARUN VARMA
-  Member 3: 24CSE321
             24UG010381
             SURU NILAKANTHA SHIVA SAI
-  Member 4: 24CSE385
             24UG010442
             ASHWIN KUMAR PANIGRAHY


## 🚀 Features

- ✅ Predicts the most suitable crop based on user input
- 📈 Uses a machine learning model trained on agricultural data
- 🖥️ Built with Streamlit for fast and interactive UI
- 💡 Lightweight and easy to run locally

## 📊 Dataset & Model

- **Dataset:** [Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) (Kaggle), 2,200 samples covering 22 crops
- **Features:** Nitrogen (N), Phosphorous (P), Potassium (K), temperature, humidity, soil pH and rainfall
- **Model:** Random Forest classifier
- **Accuracy:** 99.5% on a held-out 20% test split (99.4% with 5-fold cross-validation)

## 🛠️ Tech Stack

- Python 3.8+
- Streamlit
- scikit-learn
- pandas
- numpy

## 🚀 How to Run the App

```bash
git clone https://github.com/vamsi-boi/crop-advisory-system.git
cd crop-advisory-system
pip install -r requirements.txt
python -m streamlit run crop_recommendation_app.py
```



   
