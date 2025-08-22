import cv2
import face_recognition
import os

# Step 2: Load and preprocess known images
images_folder = r"C:\Users\smrod\Dropbox\family\python test\images"
known_names = []
known_encodings = []

for file in os.listdir(images_folder):
    if file.lower().endswith(('.jpg', '.png', '.jpeg', '.webp')):
        img_path = os.path.join(images_folder, file)
        image = face_recognition.load_image_file(img_path)
        encodings = face_recognition.face_encodings(image)

        if len(encodings) > 0:
            known_names.append(os.path.splitext(file)[0])
            known_encodings.append(encodings[0])
        else:
            print(f"⚠ didnt know any face. {file}")

# Step 3: Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Step 4: Detect faces in frame
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        
        matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.5)
        name = "Unknown"

        if True in matches:
            match_index = matches.index(True)
            name = known_names[match_index]

        
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top - 10),
                    cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()