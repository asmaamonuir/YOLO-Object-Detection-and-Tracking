import streamlit as st
import cv2
import tempfile
from ultralytics import YOLO

st.title("Object Tracking")

model = YOLO("yolo26n.pt")

video = st.file_uploader("Upload Video", type=["mp4", "avi", "mov"])

if video is not None:

    temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp.write(video.read())
    temp.close()

    if st.button("Start Tracking"):

        cap = cv2.VideoCapture(temp.name)
        output = st.empty()

        while cap.isOpened():
            ret, frame = cap.read()

            if not ret:
                break

            result = model.track(
                frame,
                persist=True,
                classes=[0],
                tracker="bytetrack.yaml",
                verbose=False
            )[0]

            frame = result.plot()
            output.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        cap.release()
        st.success("Tracking completed!")