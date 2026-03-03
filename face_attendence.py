import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime
import csv
import time

# ---------------- SAFE PYGAME IMPORT ----------------
try:
    import pygame
    pygame.mixer.init()
    sound_enabled = True
    print("Sound System Ready")
except Exception as e:
    print("Sound System Disabled:", e)
    sound_enabled = False

# ---------------- LOAD SOUNDS ----------------
if sound_enabled:
    try:
        success_sound = pygame.mixer.Sound("success.mp3")
        warning_sound = pygame.mixer.Sound("warning.mp3")
    except:
        print("Sound files not found. Make sure success.mp3 and warning.mp3 are in folder.")
        sound_enabled = False

# ---------------- LOAD KNOWN FACES ----------------
path = '/Users/mac/Desktop/images'
images = []
classNames = []

for file in os.listdir(path):
    if file.lower().endswith(('.png', '.jpg', '.jpeg')):
        img = cv2.imread(os.path.join(path, file))
        if img is not None:
            images.append(img)
            classNames.append(os.path.splitext(file)[0])

print("Loaded Faces:", classNames)

def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodes = face_recognition.face_encodings(img)
        if len(encodes) > 0:
            encodeList.append(encodes[0])
    return encodeList

encodeListKnown = findEncodings(images)
print("Encoding Complete")

# ---------------- ATTENDANCE ----------------
def markAttendance(name):
    now = datetime.now()
    dateString = now.strftime('%Y-%m-%d')
    timeString = now.strftime('%H:%M:%S')

    fileName = "Attendance.csv"

    if not os.path.exists(fileName):
        with open(fileName, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Name", "Date", "Time"])

    alreadyMarked = False

    with open(fileName, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if row[0] == name and row[1] == dateString:
                alreadyMarked = True

    if not alreadyMarked:
        with open(fileName, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([name, dateString, timeString])
        if sound_enabled:
            success_sound.play()
        return True

    return False

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)
last_unknown_time = 0

while True:
    success, img = cap.read()
    imgSmall = cv2.resize(img, (0,0), None, 0.25, 0.25)
    imgSmall = cv2.cvtColor(imgSmall, cv2.COLOR_BGR2RGB)

    facesCurFrame = face_recognition.face_locations(imgSmall)
    encodesCurFrame = face_recognition.face_encodings(imgSmall, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):

        if len(encodeListKnown) == 0:
            continue

        matches = face_recognition.compare_faces(
            encodeListKnown, encodeFace, tolerance=0.5
        )
        faceDis = face_recognition.face_distance(
            encodeListKnown, encodeFace
        )
        matchIndex = np.argmin(faceDis)

        y1, x2, y2, x1 = faceLoc
        y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4

        if matches[matchIndex]:
            name = classNames[matchIndex].upper()

            cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 3)
            cv2.putText(img, name, (x1,y2-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (255,255,255), 2)

            marked = markAttendance(name)

            if marked:
                cv2.putText(img, f"Welcome {name}!",
                            (50,80),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0,255,0),
                            3)

        else:
            cv2.rectangle(img, (x1,y1), (x2,y2), (0,0,255), 3)
            cv2.putText(img, "UNKNOWN",
                        (x1,y2-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (255,255,255), 2)

            if sound_enabled and (time.time() - last_unknown_time > 3):
                warning_sound.play()
                last_unknown_time = time.time()

    # -------- DATE & TIME OVERLAY --------
    now = datetime.now()
    currentTime = now.strftime('%d-%m-%Y  %H:%M:%S')

    cv2.putText(img, currentTime,
                (10,30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255,255,0),
                2)

    cv2.imshow('Professional Face Attendance System', img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
