import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from tensorflow.keras.models import load_model
import time
import threading
import queue
import os
import joblib

from emg_processor import EMGProcessor

class GestureRecognizer:
    def __init__(self):
        # Initialize MediaPipe hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils

        # Load pre-trained gesture recognition model
        try:
            self.gesture_model = load_model('models/gesture_recognition_model.h5')
        except Exception as e:
            print(f"Could not load gesture recognition model: {e}")
            self.gesture_model = None

        # Load label encoder
        try:
            self.label_encoder = joblib.load('models/label_encoder.pkl')
        except Exception as e:
            print(f"Could not load label encoder: {e}")
            self.label_encoder = None

        # Initialize buffer for gesture sequences
        self.gesture_buffer = []
        self.buffer_size = 30  # Number of frames to keep in buffer

        # Calibration parameters
        self.calibrated = False
        self.calibration_data = {}

        # Threading for real-time processing
        self.frame_queue = queue.Queue(maxsize=10)
        self.result_queue = queue.Queue()
        self.running = False

        # EMG integration
        self.emg_processor = EMGProcessor()

    def calibrate(self, user_id):
        """Calibrate the system for a specific user"""
        print(f"Starting calibration for user {user_id}...")

        # Capture calibration data
        calibration_gestures = ['open_palm', 'fist', 'point', 'peace', 'ok']
        calibration_samples = {}

        for gesture in calibration_gestures:
            print(f"Please perform the '{gesture}' gesture. Press Enter when ready.")
            input()

            # Capture 100 samples of the gesture
            samples = []
            for _ in range(100):
                ret, frame = self.cap.read()
                if ret:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = self.hands.process(rgb_frame)

                    if results.multi_hand_landmarks:
                        for hand_landmarks in results.multi_hand_landmarks:
                            # Extract landmarks
                            landmarks = []
                            for lm in hand_landmarks.landmark:
                                landmarks.extend([lm.x, lm.y, lm.z])

                            samples.append(landmarks)

            calibration_samples[gesture] = samples
            print(f"Captured {len(samples)} samples for {gesture}")

        # Store calibration data
        self.calibration_data[user_id] = calibration_samples

        # Fine-tune the model with calibration data
        self._fine_tune_model(user_id, calibration_samples)

        self.calibrated = True
        print("Calibration complete!")

    def _fine_tune_model(self, user_id, calibration_samples):
        """Fine-tune the gesture model with user-specific data"""
        if not self.gesture_model or not self.label_encoder:
            print("Cannot fine-tune model without a base model and label encoder.")
            return

        # Prepare training data
        X = []
        y = []

        for gesture, samples in calibration_samples.items():
            for sample in samples:
                X.append(sample)
                y.append(gesture)

        X = np.array(X)
        y_encoded = self.label_encoder.transform(y)

        # Convert to categorical for training
        y_categorical = tf.keras.utils.to_categorical(y_encoded, num_classes=len(self.label_encoder.classes_))

        # Fine-tune the model
        self.gesture_model.fit(
            X, y_categorical,
            epochs=10,
            batch_size=32,
            validation_split=0.2,
            verbose=1
        )

        # Save the fine-tuned model
        self.gesture_model.save(f'models/gesture_model_user_{user_id}.h5')

    def start(self):
        """Start the gesture recognition system"""
        self.cap = cv2.VideoCapture(0)
        self.running = True

        # Start processing thread
        self.process_thread = threading.Thread(target=self._process_frames)
        self.process_thread.daemon = True
        self.process_thread.start()

        # Start EMG processor
        self.emg_processor.start()

    def stop(self):
        """Stop the gesture recognition system"""
        self.running = False
        if hasattr(self, 'cap'):
            self.cap.release()
        self.emg_processor.stop()

    def _process_frames(self):
        """Process frames in a separate thread"""
        while self.running:
            if not self.frame_queue.empty():
                frame = self.frame_queue.get()

                # Process the frame
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.hands.process(rgb_frame)

                # Initialize result dictionary
                result = {
                    'frame': frame,
                    'hands': [],
                    'gestures': [],
                    'emg_data': None
                }

                # Process hand landmarks
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        # Extract landmarks
                        landmarks = []
                        for lm in hand_landmarks.landmark:
                            landmarks.extend([lm.x, lm.y, lm.z])

                        # Predict gesture
                        if self.gesture_model and self.label_encoder:
                            landmarks_array = np.array([landmarks])
                            prediction = self.gesture_model.predict(landmarks_array)
                            predicted_class = np.argmax(prediction, axis=1)[0]
                            gesture = self.label_encoder.inverse_transform([predicted_class])[0]

                            # Add to result
                            result['hands'].append({
                                'landmarks': landmarks,
                                'gesture': gesture,
                                'confidence': float(prediction[0][predicted_class])
                            })

                            # Add to gesture buffer
                            self.gesture_buffer.append(gesture)
                            if len(self.gesture_buffer) > self.buffer_size:
                                self.gesture_buffer.pop(0)

                # Get EMG data
                emg_data = self.emg_processor.get_latest_data()
                if emg_data:
                    result['emg_data'] = emg_data

                # Put result in queue
                self.result_queue.put(result)

            time.sleep(0.01)  # Small delay to prevent excessive CPU usage

    def get_frame(self):
        """Get a frame from the camera"""
        ret, frame = self.cap.read()
        if ret:
            # Put frame in processing queue
            if not self.frame_queue.full():
                self.frame_queue.put(frame.copy())
            return frame
        return None

    def get_result(self):
        """Get the latest processing result"""
        if not self.result_queue.empty():
            return self.result_queue.get()
        return None

    def draw_landmarks(self, frame, hands):
        """Draw hand landmarks on the frame"""
        if hands:
            for hand_info in hands:
                # This is tricky because the original code was drawing from a different format.
                # Reconstructing HandLandmark objects to use with mp_drawing.
                hand_landmarks_proto = mp.framework.formats.landmark_pb2.NormalizedLandmarkList()

                # The landmarks are a flat list of x,y,z coordinates.
                landmarks = hand_info['landmarks']
                for i in range(0, len(landmarks), 3):
                    landmark = hand_landmarks_proto.landmark.add()
                    landmark.x = landmarks[i]
                    landmark.y = landmarks[i+1]
                    landmark.z = landmarks[i+2]

                # Draw landmarks
                self.mp_drawing.draw_landmarks(
                    frame, hand_landmarks_proto, self.mp_hands.HAND_CONNECTIONS
                )

                # Draw gesture text
                cv2.putText(
                    frame,
                    f"Gesture: {hand_info['gesture']} ({hand_info['confidence']:.2f})",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )
        return frame
