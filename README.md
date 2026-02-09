# StudyMoni-AI
# EduMoni AI – Multi-Model Educational Analytics System

EduMoni AI is an end-to-end machine learning project that focuses on predicting key educational and academic outcomes using real-world datasets. The project integrates multiple independent ML models into a single interactive application, demonstrating not just model training but full ML system design and deployment.

Unlike typical single-dataset ML projects, EduMoni AI is built as a multi-model system, where each model solves a different problem while sharing a common deployment architecture.

---

## Project Objectives

The goal of this project is to analyze how academic habits, lifestyle factors, and skill-based attributes influence educational outcomes. EduMoni AI addresses three core prediction tasks:

- Student stress level prediction based on daily habits and academic performance  
- Exam success prediction using study behavior and practice performance  
- College placement chance prediction based on academic results, skills, and experience  

Each task is handled by a separate trained model to ensure clarity, modularity, and scalability.

---

## Machine Learning Approach

The project uses LightGBM (Gradient Boosting) models for all prediction tasks due to their efficiency on structured tabular data and strong performance without heavy feature scaling.

Key ML engineering practices applied include:

- Feature selection and preprocessing  
- Proper handling of categorical variables using label encoding  
- Decoding model outputs back into human-readable labels  
- Saving and loading trained models and encoders for deployment  
- Strict separation between training logic and inference logic  

---

## System Design Philosophy

EduMoni AI is designed following real-world ML deployment principles:

- Training and inference are completely separated  
- Models are trained once and reused during deployment  
- Encoders are fitted only during training and reused safely during prediction  
- Streamlit is used purely for inference and user interaction  

This approach avoids data leakage and ensures consistent predictions.

---

## Application Features

- Single Streamlit application hosting multiple ML models  
- Real-time predictions based on user input  
- Human-readable prediction results using inverse decoding  
- Modular architecture allowing easy model extension  
- Clean and structured ML workflow beyond notebooks  

---

## Technologies Used

- Python  
- LightGBM  
- scikit-learn  
- pandas & NumPy  
- Streamlit  
- joblib  

---

## Learning Outcomes

This project demonstrates practical skills in:

- Building multi-model ML systems  
- Managing ML artifacts (models and encoders)  
- Deploying ML models with a user interface  
- Debugging and improving ML pipeline logic  
- Applying ML engineering best practices  

---

## Project Level

EduMoni AI is an advanced student-level machine learning project that goes beyond basic prediction notebooks. It focuses on real-world ML system design, deployment, and reliability, making it suitable for portfolios, internships, and applied ML learning.
