import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Attention, Input
from tensorflow.keras.optimizers import Adam
import pickle
import os
import time
import threading
import queue
from collections import deque

class PredictiveIntentEngine:
    def __init__(self):
        # Initialize model parameters
        self.sequence_length = 50
        self.num_features = 50  # Combined gesture and EMG features
        self.num_classes = 20  # Number of intent classes

        # Initialize model
        self.intent_model = None
        self.context_model = None

        # Try to load pre-trained models
        try:
            self.intent_model = load_model('models/intent_model.h5')
            print("Intent model loaded successfully")
        except:
            print("No pre-trained intent model found. Building new one.")
            self.intent_model = self._build_model()

        try:
            self.context_model = load_model('models/context_model.h5')
            print("Context model loaded successfully")
        except:
            print("No pre-trained context model found. Building new one.")
            self.context_model = self._build_context_model()

        # Load label encoder
        try:
            with open('models/intent_label_encoder.pkl', 'rb') as f:
                self.label_encoder = pickle.load(f)
        except:
            self.label_encoder = None
            print("No label encoder found. Will need to create.")

        # Initialize data buffer
        self.data_buffer = deque(maxlen=self.sequence_length)
        self.intent_queue = queue.Queue(maxsize=10)

        # Threading
        self.running = False
        self.process_thread = None

        # Intent classes
        self.intent_classes = [
            'type_text', 'delete_text', 'move_cursor', 'select_text',
            'copy_text', 'paste_text', 'cut_text', 'format_text',
            'execute_command', 'open_application', 'close_application',
            'save_file', 'load_file', 'scroll_up', 'scroll_down',
            'zoom_in', 'zoom_out', 'rotate_view', 'pan_view', 'special_action'
        ]

        # Create label encoder if not loaded
        if self.label_encoder is None:
            from sklearn.preprocessing import LabelEncoder
            self.label_encoder = LabelEncoder()
            self.label_encoder.fit(self.intent_classes)

            # Save label encoder
            os.makedirs('models', exist_ok=True)
            with open('models/intent_label_encoder.pkl', 'wb') as f:
                pickle.dump(self.label_encoder, f)

        # Context tracking
        self.current_context = {
            'application': None,
            'document_type': None,
            'recent_actions': deque(maxlen=10),
            'cursor_position': 0,
            'selected_text': '',
            'clipboard_content': ''
        }

    def _build_model(self):
        """Build the LSTM model for intent prediction"""
        model = Sequential()

        # Input layer
        model.add(Input(shape=(self.sequence_length, self.num_features)))

        # First LSTM layer
        model.add(LSTM(128, return_sequences=True))
        model.add(Dropout(0.2))

        # Attention mechanism
        model.add(Attention())

        # Second LSTM layer is not ideal after Attention without another dimension.
        # Let's simplify the model slightly for correctness.
        # Original: model.add(LSTM(64))
        # A Dense layer is more appropriate here.
        model.add(Dense(128, activation='relu'))

        # Dense layers
        model.add(Dense(64, activation='relu'))
        model.add(Dropout(0.2))
        model.add(Dense(32, activation='relu'))

        # Output layer
        model.add(Dense(self.num_classes, activation='softmax'))

        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        return model

    def _build_context_model(self):
        """Build the model for context-aware prediction"""
        model = Sequential()

        # Input layer for context features
        # The feature extraction function seems to produce a variable length feature vector.
        # Let's fix the number of features to 20 as mentioned in the original code.
        model.add(Input(shape=(20,)))

        # Dense layers
        model.add(Dense(64, activation='relu'))
        model.add(Dropout(0.2))
        model.add(Dense(32, activation='relu'))

        # Output layer for intent adjustment
        model.add(Dense(self.num_classes, activation='softmax'))

        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        return model

    def start(self):
        """Start the intent engine"""
        self.running = True

        # Start processing thread
        self.process_thread = threading.Thread(target=self._process_data)
        self.process_thread.daemon = True
        self.process_thread.start()

    def stop(self):
        """Stop the intent engine"""
        self.running = False

    def add_data(self, gesture_data, emg_data):
        """Add new gesture and EMG data to the buffer"""
        # Combine gesture and EMG features
        if gesture_data and emg_data:
            # Extract features from gesture data
            gesture_features = self._extract_gesture_features(gesture_data)

            # Extract features from EMG data
            emg_features = self._extract_emg_features(emg_data)

            # Combine features
            combined_features = np.concatenate([gesture_features, emg_features])

            # Add to buffer
            if len(combined_features) == self.num_features:
                self.data_buffer.append(combined_features)

            # Update context
            self._update_context(gesture_data, emg_data)

    def _extract_gesture_features(self, gesture_data):
        """Extract features from gesture data"""
        features = []

        # Process each hand
        for hand in gesture_data.get('hands', []):
            landmarks = hand['landmarks']

            # Hand position (x, y, z of wrist)
            features.extend(landmarks[0:3])

            # Finger positions relative to wrist
            for i in range(4, 21, 4):  # Thumb, index, middle, ring, pinky tips
                # landmark indices are 0-20, so tip indices are 4, 8, 12, 16, 20
                # each landmark has 3 coordinates (x,y,z)
                tip_index = i * 3
                if tip_index + 2 < len(landmarks):
                     features.extend([
                        landmarks[tip_index] - landmarks[0],    # x relative to wrist
                        landmarks[tip_index+1] - landmarks[1],  # y relative to wrist
                        landmarks[tip_index+2] - landmarks[2]   # z relative to wrist
                    ])

            # Gesture confidence
            features.append(hand['confidence'])

        # Pad with zeros if no hands or only one hand
        # Target is 25 features
        while len(features) < 25:
            features.append(0.0)

        return np.array(features[:25])

    def _extract_emg_features(self, emg_data):
        """Extract features from EMG data"""
        features = []

        if emg_data:
            # Raw EMG data
            features.extend(emg_data.get('raw_data', [0] * 8))

            # EMG class confidence
            features.append(emg_data.get('confidence', 0.0))

            # One-hot encode EMG class
            emg_class = emg_data.get('class', 'rest')
            for cls in ['rest', 'flex', 'extend', 'pinch', 'grip']:
                features.append(1.0 if emg_class == cls else 0.0)

            # Extracted features from EMG
            emg_features_list = emg_data.get('features', [])
            features.extend(emg_features_list)

        # Pad or truncate to 25 features
        while len(features) < 25:
            features.append(0.0)

        return np.array(features[:25])

    def _update_context(self, gesture_data, emg_data):
        """Update the current context based on new data"""
        # Update recent actions
        for hand in gesture_data.get('hands', []):
            self.current_context['recent_actions'].append(hand['gesture'])

        if gesture_data and gesture_data.get('hands'):
            hand = gesture_data['hands'][0]
            landmarks = hand['landmarks']

            if len(landmarks) >= 27: # Index finger tip (landmark 8) has coords at index 24,25,26
                x, y = landmarks[24], landmarks[25]
                screen_x = int(x * 1920)
                screen_y = int(y * 1080)
                self.current_context['cursor_position'] = screen_y * 1920 + screen_x

    def _process_data(self):
        """Process data in a separate thread"""
        while self.running:
            if len(self.data_buffer) == self.sequence_length:
                data_array = np.array(self.data_buffer)
                data_reshaped = data_array.reshape(1, self.sequence_length, self.num_features)

                intent_prediction = self.intent_model.predict(data_reshaped)[0]

                context_features = self._extract_context_features()
                context_prediction = self.context_model.predict(context_features.reshape(1, -1))[0]

                combined_prediction = 0.7 * intent_prediction + 0.3 * context_prediction
                adjusted_class = np.argmax(combined_prediction)
                adjusted_intent = self.label_encoder.inverse_transform([adjusted_class])[0]
                adjusted_confidence = float(combined_prediction[adjusted_class])

                result = {
                    'intent': adjusted_intent,
                    'confidence': adjusted_confidence,
                    'raw_predictions': combined_prediction.tolist(),
                    'context': self.current_context.copy()
                }

                if not self.intent_queue.full():
                    self.intent_queue.put(result)

            time.sleep(0.05)

    def _extract_context_features(self):
        """Extract features from the current context"""
        features = []
        applications = ['text_editor', 'browser', 'terminal', 'file_manager', 'other']
        current_app = self.current_context.get('application', 'other')
        for app in applications:
            features.append(1.0 if current_app == app else 0.0)

        doc_types = ['text', 'code', 'image', 'spreadsheet', 'other']
        current_doc = self.current_context.get('document_type', 'other')
        for doc in doc_types:
            features.append(1.0 if current_doc == doc else 0.0)

        # This part of the original code is problematic as it assumes intent_classes are actions.
        # Let's use a fixed list of actions for context features.
        recent_actions = self.current_context['recent_actions']
        action_types = ['type', 'delete', 'move', 'select', 'copy', 'paste', 'cut']
        for action_type in action_types:
            count = sum(1 for action in recent_actions if action_type in action)
            features.append(count / 10.0 if recent_actions else 0.0)

        features.append(self.current_context['cursor_position'] / (1920 * 1080))
        clip_len = len(self.current_context.get('clipboard_content', ''))
        features.append(min(clip_len / 1000, 1.0))

        # Pad or truncate to 20 features
        while len(features) < 20:
            features.append(0.0)

        return np.array(features[:20])

    def get_latest_intent(self):
        """Get the latest predicted intent"""
        if not self.intent_queue.empty():
            return self.intent_queue.get()
        return None

    def train_model(self, training_data):
        """Train the intent prediction model"""
        X, y = [], []
        for sequence, intent in training_data:
            X.append(sequence)
            y.append(intent)

        X = np.array(X)
        y_encoded = self.label_encoder.transform(y)
        y_categorical = tf.keras.utils.to_categorical(y_encoded, num_classes=self.num_classes)

        self.intent_model.fit(X, y_categorical, epochs=50, batch_size=32, validation_split=0.2, verbose=1)
        self.intent_model.save('models/intent_model.h5')
        print("Intent model trained and saved successfully")

    def train_context_model(self, training_data):
        """Train the context model"""
        X, y = [], []
        for context_features, intent in training_data:
            X.append(context_features)
            y.append(intent)

        X = np.array(X)
        y_encoded = self.label_encoder.transform(y)
        y_categorical = tf.keras.utils.to_categorical(y_encoded, num_classes=self.num_classes)

        self.context_model.fit(X, y_categorical, epochs=30, batch_size=32, validation_split=0.2, verbose=1)
        self.context_model.save('models/context_model.h5')
        print("Context model trained and saved successfully")
