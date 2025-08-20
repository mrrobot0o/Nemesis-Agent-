import numpy as np
import scipy.signal as signal
import pybci
from sklearn.decomposition import PCA
from sklearn.svm import SVC
import joblib
import threading
import time
import queue
import serial
import struct

class EMGProcessor:
    def __init__(self):
        # Initialize EMG parameters
        self.sampling_rate = 1000  # Hz
        self.channels = 8
        self.window_size = 250  # ms

        # Initialize EMG model
        self.emg_model = SVC(kernel='rbf', probability=True)
        self.model_loaded = False

        # Try to load pre-trained model
        try:
            self.emg_model = joblib.load('models/emg_model.pkl')
            self.model_loaded = True
            print("EMG model loaded successfully")
        except:
            print("No pre-trained EMG model found. Will need to train.")

        # Initialize PCA for dimensionality reduction
        self.pca = PCA(n_components=5)

        # Initialize data buffer
        self.emg_buffer = np.zeros((self.channels, self.window_size))
        self.emg_data_queue = queue.Queue(maxsize=100)

        # Threading
        self.running = False
        self.process_thread = None

        # EMG classes
        self.emg_classes = ['rest', 'flex', 'extend', 'pinch', 'grip']

        # Serial connection for EMG sensors
        self.serial_port = None
        self.serial_connected = False

        # Connect to EMG sensors
        self._connect_emg_sensors()

    def _connect_emg_sensors(self):
        """Connect to EMG sensors via serial port"""
        ports = ['/dev/ttyUSB0', '/dev/ttyACM0', 'COM3', 'COM4']

        for port in ports:
            try:
                self.serial_port = serial.Serial(port, 115200, timeout=1)
                self.serial_connected = True
                print(f"Connected to EMG sensors on {port}")
                break
            except:
                continue

        if not self.serial_connected:
            print("Could not connect to EMG sensors. Using simulated data.")

    def start(self):
        """Start the EMG processor"""
        self.running = True

        # Start processing thread
        self.process_thread = threading.Thread(target=self._process_emg_data)
        self.process_thread.daemon = True
        self.process_thread.start()

    def stop(self):
        """Stop the EMG processor"""
        self.running = False
        if self.serial_connected and self.serial_port:
            self.serial_port.close()

    def _read_emg_sensors(self):
        """Read data from EMG sensors"""
        if self.serial_connected:
            try:
                # Read data from serial port
                data = self.serial_port.read(self.channels * 2)  # 2 bytes per channel

                if len(data) == self.channels * 2:
                    # Unpack data
                    values = struct.unpack(f'<{self.channels}h', data)
                    return np.array(values, dtype=np.float32)
            except:
                pass

        # Return simulated data if no real sensors
        return np.random.normal(0, 0.1, self.channels)

    def _process_emg_data(self):
        """Process EMG data in a separate thread"""
        while self.running:
            # Read EMG data
            emg_data = self._read_emg_sensors()

            # Update buffer
            self.emg_buffer = np.roll(self.emg_buffer, -1, axis=1)
            self.emg_buffer[:, -1] = emg_data

            # Process every 100ms
            if int(time.time() * 10) % 1 == 0:
                # Extract features
                features = self._extract_features(self.emg_buffer)

                # Classify if model is loaded
                if self.model_loaded:
                    # Apply PCA
                    features_pca = self.pca.transform(features.reshape(1, -1))

                    # Predict
                    prediction = self.emg_model.predict_proba(features_pca)[0]
                    predicted_class = np.argmax(prediction)

                    # Create result
                    result = {
                        'class': self.emg_classes[predicted_class],
                        'confidence': float(prediction[predicted_class]),
                        'features': features.tolist(),
                        'raw_data': emg_data.tolist()
                    }
                else:
                    result = {
                        'class': 'unknown',
                        'confidence': 0.0,
                        'features': features.tolist(),
                        'raw_data': emg_data.tolist()
                    }

                # Put result in queue
                if not self.emg_data_queue.full():
                    self.emg_data_queue.put(result)

            time.sleep(0.01)  # Small delay to prevent excessive CPU usage

    def _extract_features(self, emg_window):
        """Extract features from EMG window"""
        features = []

        # For each channel
        for i in range(self.channels):
            channel_data = emg_window[i, :]

            # Time domain features
            features.append(np.mean(np.abs(channel_data)))  # Mean absolute value
            features.append(np.sqrt(np.mean(channel_data**2)))  # Root mean square
            features.append(np.var(channel_data))  # Variance

            # Frequency domain features
            fft = np.fft.rfft(channel_data)
            fft_mag = np.abs(fft)
            fft_freq = np.fft.rfftfreq(len(channel_data), 1.0/self.sampling_rate)

            # Mean frequency
            features.append(np.sum(fft_freq * fft_mag) / np.sum(fft_mag))

            # Median frequency
            cumsum = np.cumsum(fft_mag) / np.sum(fft_mag)
            features.append(fft_freq[np.where(cumsum >= 0.5)[0][0]])

            # Peak frequency
            features.append(fft_freq[np.argmax(fft_mag)])

            # Power in different frequency bands
            bands = [(5, 15), (15, 30), (30, 50), (50, 100), (100, 200)]
            for low, high in bands:
                idx = np.where((fft_freq >= low) & (fft_freq <= high))[0]
                if len(idx) > 0:
                    features.append(np.sum(fft_mag[idx]**2))
                else:
                    features.append(0)

        return np.array(features)

    def get_latest_data(self):
        """Get the latest processed EMG data"""
        if not self.emg_data_queue.empty():
            return self.emg_data_queue.get()
        return None

    def train_model(self, training_data):
        """Train the EMG classification model"""
        # Prepare training data
        X = []
        y = []

        for gesture, samples in training_data.items():
            for sample in samples:
                features = self._extract_features(sample)
                X.append(features)
                y.append(gesture)

        X = np.array(X)

        # Apply PCA
        self.pca.fit(X)
        X_pca = self.pca.transform(X)

        # Train SVM
        self.emg_model.fit(X_pca, y)

        # Save model
        joblib.dump(self.emg_model, 'models/emg_model.pkl')
        joblib.dump(self.pca, 'models/emg_pca.pkl')

        self.model_loaded = True
        print("EMG model trained and saved successfully")
