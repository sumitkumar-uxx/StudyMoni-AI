import pandas as pd
from sklearn.preprocessing import LabelEncoder
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
#from sklearn.metrics import accuracy_score , precision_score
import joblib 
file  = pd.read_csv(r"C:\Users\sumit\OneDrive\Pictures\Documents\student_lifestyle_dataset.csv")
frame =  pd.DataFrame(file)
label = LabelEncoder()
frame["Stress_Level"]=label.fit_transform(frame["Stress_Level"])
inputs = frame[["Study_Hours_Per_Day","Extracurricular_Hours_Per_Day","Sleep_Hours_Per_Day","Social_Hours_Per_Day",
                "Physical_Activity_Hours_Per_Day","GPA"]]
output = frame["Stress_Level"]
x_train , x_test , y_train , y_test = train_test_split(inputs,output,random_state=42,train_size=0.8)
model = LGBMClassifier()
model.fit(x_train,y_train)
pred = model.predict(x_test)
#print("Accuracy Score:",accuracy_score(y_test,pred))
#print("precision score::",precision_score(y_test,pred,average="macro"))

joblib.dump(model,"model_first.pkl")
joblib.dump(label , "coded_first.pkl")
print(frame)

file_sec  = pd.read_csv(r"C:\Users\sumit\OneDrive\Pictures\Documents\driving_exam_scores.csv")
frame_sec =  pd.DataFrame(file_sec)
label_sec = LabelEncoder()
frame_sec["gender"]=label_sec.fit_transform(frame_sec["gender"])
frame_sec["education_level"]=label_sec.fit_transform(frame_sec["education_level"])
frame_sec["success_status"]=label_sec.fit_transform(frame_sec["success_status"])


inputs_sec = frame_sec[["age","gender","education_level","total_study_hours","practice_exams_taken",
                        "average_practice_score","exam_attempt_number","final_exam_score"]]
output_sec = frame_sec["success_status"]
x_train , x_test , y_train , y_test = train_test_split(inputs_sec,output_sec,random_state=42,train_size=0.8)
model_sec = LGBMClassifier()
model_sec.fit(x_train,y_train)
pred_sec = model_sec.predict(x_test)
#print("Accuracy Score:",accuracy_score(y_test,pred_sec))
#print("precision score::",precision_score(y_test,pred_sec,average="macro"))
joblib.dump(label_sec,"coded_sec.pkl")
joblib.dump(model_sec,"model_sec.pkl")
print(frame_sec.tail(50))


file_third  = pd.read_csv(r"C:\Users\sumit\OneDrive\Pictures\Documents\college_student_placement_dataset.csv")
frame_third =  pd.DataFrame(file_third)
label_third = LabelEncoder()
frame_third["Internship_Experience"]=label_third.fit_transform(frame_third["Internship_Experience"])
frame_third["Placement"]=label_third.fit_transform(frame_third["Placement"])


inputs_third = frame_third[["IQ","Prev_Sem_Result","CGPA","Internship_Experience","Extra_Curricular_Score",
                           "Communication_Skills","Projects_Completed"]]
output_third = frame_third["Placement"]
x_train , x_test , y_train , y_test = train_test_split(inputs_third,output_third,random_state=42,train_size=0.8)
model_third = LGBMClassifier()
model_third.fit(x_train,y_train)
pred_third = model_third.predict(x_test)
#print("Accuracy Score:",accuracy_score(y_test,pred_third))
#print("precision score::",precision_score(y_test,pred_third,average="macro"))

joblib.dump(label_third,"coded_third.pkl")
joblib.dump(model_third,"model_third.pkl")
print(frame_third) 


