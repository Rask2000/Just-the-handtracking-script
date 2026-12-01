"""Tracks one hand with MediaPipe and sends it to the synthesizer.

For every camera frame:
    1. Mirror it, so moving right moves right on screen.
    2. Media pipe expects RGB so converting BGR to RGB.
    3. Find the 21 hand landmarks, the hand points from mediapipe.
    4. Send the landmarks and the image over a local connection.
"""

import socket
import struct
import time

import cv2
import mediapipe as mp

PORT = 9107
PREVIEW_SIZE = (400, 300)
NO_HAND = [(0.0, 0.0, 0.0)] * 21


def wait_for_synthesizer():
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", PORT))
    server.listen(1)

    #waiting for the dsp to connect and give socket
    connection, _ = server.accept()
    server.close()

    #as its been connected stop searching for more
    return connection


def open_camera():
    # to my understanding giving it a few tries to open the camera can be important as it often fails the first tries as macos asks for permission.
    for _ in range(30):
        camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

        if camera.isOpened() and camera.read()[0]:
            print("Camera opened", flush=True)
            return camera

        camera.release()
        print("If macOS asks, allow Terminal", flush=True)
        time.sleep(2)

    raise SystemExit("Could not open the camera") #if after 30 tries it didnt work.


def process_frame(frame, hands):
    mirrored = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(mirrored, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        points = results.multi_hand_landmarks[0].landmark
        landmarks = [(p.x, p.y, p.z) for p in points]
    else:
        landmarks = NO_HAND

    preview = cv2.resize(mirrored, PREVIEW_SIZE)
    _, jpeg = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 70])

    return landmarks is not NO_HAND, landmarks, jpeg.tobytes()


#had to find somehow that it could be sne in a format that the header file in the dsp could read. We did something similar in our second semester project packaging it and sent it to read in c# to use in UNITY

def make_message(number, hand_found, landmarks, jpeg):
    """Packs a frame into the format HandLandmarks.h reads."""
    numbers = [value for point in landmarks for value in point]

    payload = struct.pack("<IB63fI", number, hand_found, *numbers, len(jpeg)) + jpeg

    return b"SYMO" + struct.pack("<I", len(payload)) + payload


def main():
    hands = mp.solutions.hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    connection = wait_for_synthesizer()
    camera = open_camera()
    number = 0

    while True:
        captured, frame = camera.read()

        if not captured:
            raise SystemExit("The camera stopped sending frames.")

        hand_found, landmarks, jpeg = process_frame(frame, hands)
        connection.sendall(make_message(number, hand_found, landmarks, jpeg))
        number += 1


if __name__ == "__main__":
    try:
        main()
    except (BrokenPipeError, ConnectionResetError):
        print("synthesizer closed")
    except KeyboardInterrupt:
        pass
