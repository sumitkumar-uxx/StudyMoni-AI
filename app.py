import joblib
import time
import streamlit as st



st.title("Welcome to EduMoni\AI , (know about studies resultes)")
st.title("This model will tell your Stress Leval --")
label = joblib.load("coded_first.pkl")
model = joblib.load("model_first.pkl")

Shpd = st.number_input("Enter your Study hours per day::", key="g1")
ehpd = st.number_input("Enter your Extracaricular Hr Per Day::", key="o1")
sleep = st.number_input("Enter your Sleep hr Per day::", key="w1")
social = st.number_input("Enter your Social hr per day::", key="r1")
phya = st.number_input("Enter your daily Physcial Activites Hr per day \::", key="s1")
cgpa = st.number_input("Enter your GPA::", key="e1")

click = st.button("Predict", key="b1")

if click:
    with st.spinner("wait..", show_time=False):
        time.sleep(2)
        pred = model.predict([[Shpd, ehpd,sleep,social,phya,cgpa]])[0]
        decoded_label = label.inverse_transform([pred])[0]
        st.success("Your Stress Level is:", decoded_label)
       

    
st.title("Model will tell your how Success rate hight / Low")
label_sec = joblib.load("coded_sec.pkl")
model_sec = joblib.load("model_sec.pkl")


Age_sec = st.number_input("Enter your Age::", key="a2")
gender_sec = st.number_input("Enter your gender::", key="g2")
edu = st.number_input("Enter your    Education Lavel::", key="w2")
totalshr = st.number_input("Enter your total study Hr daliy::", key="p2")
pracexam = st.number_input("Enter Your total Practice Exam  Taken Right Now::", key="we2")
avgpracscore = st.number_input("Enter your Avrage Practice Score::",key="w790")
exatemptnum = st.number_input("Enter your Total Number of Attempt you Have taken:: ")
finalexscore = st.number_input("Enter your final exam score::")


click_sec = st.button("Predict", key="b2")

if click_sec:
    with st.spinner("wait..", show_time=False):
        time.sleep(2)
        pred_sec = model_sec.predict([[Age_sec, gender_sec, edu,totalshr, pracexam , avgpracscore,exatemptnum,
                                       finalexscore]])[0]
        
        decoded_label_sec = label_sec.inverse_transform([pred_sec])[0]

        st.success("Your Success rate is:", decoded_label_sec)
        
st.title("Model that will tell your Placement chances high\Low")
label_third = joblib.load("coded_third.pkl")
model_third = joblib.load("model_third.pkl")


iq = st.number_input("Enter your iq Leval::", key="a3")
prevsemresult = st.number_input("Enter your Previous Semester Result::", key="g3")
cg = st.number_input("Enter your CGPA:", key="ac3")
internexp = st.number_input("Do You have Internship Experience Yes/NO::", key="u3")
extracurscore = st.number_input("Enter your Extracaricular Score out of 10::", key="m3")
comunication = st.number_input("Enter your Communication Skill Out of 10::", key="af3")
numofproject = st.number_input("How many Projects Have you Done?::", key="sl3")

click_third = st.button("Predict", key="b3")

if click_third:
    with st.spinner("wait..", show_time=False):
        time.sleep(2)
        pred_third = model_third.predict([[iq,prevsemresult,cg,internexp,extracurscore,comunication,numofproject]])[0]
        
        decoded_label_third = label_third.inverse_transform([pred_third])[0]

        st.success("Your Placement Chancess is :", decoded_label_third)
        


