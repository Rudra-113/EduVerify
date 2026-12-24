from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import os, json, base64, cv2
import numpy as np
from datetime import datetime

app = Flask(__name__)
STUDENTS_FILE = "data/students.csv"
ATTENDANCE_FILE = "data/attendance.csv"
FACE_DATA_FOLDER = "face_data"
FACE_THRESHOLD = 0.55
DETECTOR_MODEL = os.path.join("face_models", "face_detection_yunet_2023mar.onnx")
RECOGNIZER_MODEL = os.path.join("face_models", "face_recognition_sface_2021dec.onnx")

def load_students():
    if not os.path.exists(STUDENTS_FILE):
        return pd.DataFrame(columns=["reg_no","name","branch","barcode"])
    df = pd.read_csv(STUDENTS_FILE, dtype=str).fillna("")
    for c in ["reg_no","name","branch","barcode"]:
        if c not in df.columns: df[c] = ""
        df[c] = df[c].str.strip()
    return df

def ensure_attendance_file():
    if not os.path.exists(ATTENDANCE_FILE):
        pd.DataFrame(columns=["reg_no","name","branch","date","time"]).to_csv(ATTENDANCE_FILE,index=False)

def find_student(value):
    value = str(value).strip()
    s = load_students()
    x = s[s["barcode"] == value]
    if not x.empty: return x.iloc[0]
    x = s[s["reg_no"] == value]
    return x.iloc[0] if not x.empty else None

def mark_attendance(value):
    student = find_student(value)
    if student is None:
        return {"success":False,"message":f"Barcode/registration number not found: {value}"}
    ensure_attendance_file()
    a = pd.read_csv(ATTENDANCE_FILE,dtype=str).fillna("")
    today = datetime.now().strftime("%Y-%m-%d")
    existing = a[(a["reg_no"] == student["reg_no"]) & (a["date"] == today)]
    if not existing.empty:
        return {"success":False,"already":True,"message":f"Attendance already marked for {existing.iloc[0]['name']} today."}
    now = datetime.now()
    row = {"reg_no":student["reg_no"],"name":student["name"],"branch":student["branch"],
           "date":today,"time":now.strftime("%H:%M:%S")}
    pd.concat([a,pd.DataFrame([row])],ignore_index=True).to_csv(ATTENDANCE_FILE,index=False)
    return {"success":True,"message":f"Attendance marked for {student['name']}.","student":row}

face_detector = None
face_recognizer = None
registered_faces = []

def load_face_system():
    global face_detector, face_recognizer, registered_faces
    if not os.path.exists(DETECTOR_MODEL) or not os.path.exists(RECOGNIZER_MODEL):
        print("Face model missing."); return False
    face_detector = cv2.FaceDetectorYN.create(DETECTOR_MODEL,"",(320,320),0.6,0.3,5000)
    face_recognizer = cv2.FaceRecognizerSF.create(RECOGNIZER_MODEL,"")
    registered_faces = []
    if os.path.exists(FACE_DATA_FOLDER):
        for fn in os.listdir(FACE_DATA_FOLDER):
            if not fn.lower().endswith(".json"): continue
            try:
                with open(os.path.join(FACE_DATA_FOLDER,fn),encoding="utf-8") as f: d=json.load(f)
                reg = d.get("registration_number") or d.get("reg_no") or d.get("registration") or ""
                if not reg or not d.get("name") or "feature" not in d: continue
                registered_faces.append({"name":d["name"],"registration":reg,
                    "feature":np.array(d["feature"],dtype=np.float32).reshape(1,-1)})
            except Exception as e: print("Face file error:",fn,e)
    print("Face recognition ready. Registered faces:",len(registered_faces))
    return True

def recognize_frame(frame):
    if face_detector is None or face_recognizer is None:
        return {"success":False,"reason":"system","message":"Face recognition system is not loaded."}
    if not registered_faces:
        return {"success":False,"reason":"system","message":"No registered faces found."}
    h,w = frame.shape[:2]
    face_detector.setInputSize((w,h))
    _, faces = face_detector.detect(frame)
    if faces is None or len(faces)==0:
        return {"success":False,"reason":"no_face","message":"No face detected."}
    face = max(faces,key=lambda f:f[2]*f[3])
    aligned = face_recognizer.alignCrop(frame,face)
    feature = face_recognizer.feature(aligned)
    best, best_score = None, -1.0
    for s in registered_faces:
        score = float(face_recognizer.match(feature,s["feature"],cv2.FaceRecognizerSF_FR_COSINE))
        if score > best_score: best_score, best = score, s
    if best_score < FACE_THRESHOLD:
        return {"success":False,"reason":"unknown","score":round(best_score,3),"message":"Face not recognized."}
    result = mark_attendance(best["registration"])
    result.update({"matched_name":best["name"],"matched_registration":best["registration"],"score":round(best_score,3)})
    return result

@app.route("/")
def index(): return render_template("index.html")

@app.route("/api/scan",methods=["POST"])
def scan():
    d=request.get_json(silent=True) or {}
    value=d.get("value",d.get("reg_no",""))
    if not value: return jsonify({"success":False,"message":"No barcode or registration number received."}),400
    return jsonify(mark_attendance(value))

@app.route("/api/face-recognize",methods=["POST"])
def face_recognize():
    d=request.get_json(silent=True) or {}
    data=d.get("image","")
    if not data: return jsonify({"success":False,"reason":"input","message":"No camera image received."}),400
    try:
        if "," in data: data=data.split(",",1)[1]
        frame=cv2.imdecode(np.frombuffer(base64.b64decode(data),dtype=np.uint8),cv2.IMREAD_COLOR)
        if frame is None: return jsonify({"success":False,"reason":"input","message":"Invalid image."}),400
        return jsonify(recognize_frame(frame))
    except Exception as e:
        return jsonify({"success":False,"reason":"server","message":str(e)}),500

@app.route("/api/stats")
def stats():
    students = load_students()
    ensure_attendance_file()
    a = pd.read_csv(ATTENDANCE_FILE, dtype=str).fillna("")
    today_value = datetime.now().strftime("%Y-%m-%d")
    today_count = len(a[a["date"] == today_value]) if "date" in a.columns else 0
    return jsonify({"students": int(len(students)), "today": int(today_count), "face_profiles": int(len(registered_faces))})

@app.route("/api/today")
def today():
    ensure_attendance_file()
    df=pd.read_csv(ATTENDANCE_FILE,dtype=str).fillna("")
    return jsonify(df[df["date"]==datetime.now().strftime("%Y-%m-%d")].to_dict(orient="records"))

@app.route("/download")
def download():
    ensure_attendance_file()
    return send_file(ATTENDANCE_FILE,as_attachment=True,download_name="attendance.csv",mimetype="text/csv")

if __name__ == "__main__":
    ensure_attendance_file()
    load_face_system()
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )