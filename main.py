import cv2
import numpy as np
import time
import threading
import json
import os
import sys
from gesture_recognizer import GestureRecognizer
from emg_processor import EMGProcessor
from predictive_intent_engine import PredictiveIntentEngine
from multi_modal_output_system import MultiModalOutputSystem
from security_layer import SecurityLayer

class NeuroScribeApp:
    def __init__(self):
        # Initialize components
        self.security_layer = SecurityLayer()
        self.gesture_recognizer = GestureRecognizer()
        self.emg_processor = self.gesture_recognizer.emg_processor # Use the one from gesture recognizer to avoid multiple instances
        self.intent_engine = PredictiveIntentEngine()
        self.output_system = MultiModalOutputSystem()

        # Application state
        self.running = False
        self.calibrated = False
        self.authenticated = False

        # Configuration
        self.config = self._load_config()

        # User interface
        self.show_ui = True
        self.ui_text = []

        # Performance metrics
        self.fps = 0
        self.frame_count = 0
        self.last_fps_update = time.time()

    def _load_config(self):
        """Load application configuration"""
        config_file = 'config.json'

        if os.path.exists(config_file):
            with open(config_file, 'r') as f:
                return json.load(f)
        else:
            default_config = {
                'camera': {'device_id': 0, 'resolution': [640, 480], 'fps': 30},
                'emg': {'enabled': True, 'sampling_rate': 1000, 'channels': 8},
                'output': {'keyboard': True, 'mouse': True, 'voice': False, 'command': True, 'api': False},
                'security': {'authentication_required': True, 'session_timeout': 3600, 'max_attempts': 5, 'lockout_time': 300},
                'ui': {'show_landmarks': True, 'show_predictions': True, 'show_emg': True, 'show_intent': True}
            }
            with open(config_file, 'w') as f:
                json.dump(default_config, f, indent=2)
            return default_config

    def start(self):
        """Start the NeuroScribe application"""
        print("Starting NeuroScribe...")
        self.security_layer.start()

        if self.config['security']['authentication_required']:
            if not self._authenticate():
                print("Authentication failed. Exiting.")
                self.stop()
                return
        else:
            self.authenticated = True

        self.gesture_recognizer.start()
        # self.emg_processor.start() # Already started by gesture_recognizer
        self.intent_engine.start()
        self.output_system.start()

        for mode, enabled in self.config['output'].items():
            self.output_system.set_output_mode(mode, enabled)

        # A real calibration would be needed, but for now we can skip it if models are missing
        # self._calibrate()

        self.running = True
        self._main_loop()

    def stop(self):
        """Stop the NeuroScribe application"""
        if not self.running: return
        print("Stopping NeuroScribe...")
        self.running = False

        self.gesture_recognizer.stop()
        self.intent_engine.stop()
        self.output_system.stop()
        self.security_layer.stop()

        with open('config.json', 'w') as f:
            json.dump(self.config, f, indent=2)

        print("NeuroScribe stopped.")

    def _authenticate(self):
        """Authenticate the user"""
        print("Authentication required.")
        try:
            password = input("Enter password: ")
        except EOFError:
            print("\nNo password provided.")
            return False

        response = self.security_layer.send_security_command({'type': 'authenticate', 'password': password})

        if response.get('status') == 'success':
            self.authenticated = True
            print("Authentication successful.")
            return True
        else:
            print(f"Authentication failed: {response.get('message', 'Unknown error')}")
            return False

    def _calibrate(self):
        """Calibrate the system for the user"""
        # This is a highly interactive process, we can't run it automatically.
        # We will assume the user runs this manually if needed.
        print("Calibration would be performed here.")
        pass

    def _main_loop(self):
        """Main application loop"""
        print("NeuroScribe started. Press 'q' in the OpenCV window to quit.")

        try:
            while self.running:
                self._update_fps()
                frame = self.gesture_recognizer.get_frame()

                if frame is not None:
                    gesture_result = self.gesture_recognizer.get_result()
                    emg_data = self.emg_processor.get_latest_data()

                    if gesture_result and emg_data:
                        self.intent_engine.add_data(gesture_result, emg_data)

                    intent_result = self.intent_engine.get_latest_intent()

                    if intent_result:
                        self._process_intent(intent_result)

                    if self.show_ui:
                        self._update_ui(frame, gesture_result, emg_data, intent_result)

                    cv2.imshow('NeuroScribe', frame)

                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        self.running = False
                else:
                    # No frame from camera, might be end of video or camera error
                    time.sleep(0.1)

        except KeyboardInterrupt:
            print("Keyboard interrupt received. Shutting down.")
            self.running = False
        finally:
            cv2.destroyAllWindows()
            self.stop()

    def _update_fps(self):
        """Update FPS counter"""
        self.frame_count += 1
        current_time = time.time()
        if current_time - self.last_fps_update >= 1.0:
            self.fps = self.frame_count / (current_time - self.last_fps_update)
            self.frame_count = 0
            self.last_fps_update = current_time

    def _process_intent(self, intent_result):
        """Process a predicted intent"""
        intent = intent_result.get('intent')
        confidence = intent_result.get('confidence')

        if confidence < 0.7: return

        # This is a simplified mapping. A real system would have more complex logic.
        if intent in self.output_system.output_modes:
             self.output_system.add_output(intent, intent_result.get('data'))

        self.ui_text.append(f"Intent: {intent} ({confidence:.2f})")
        if len(self.ui_text) > 10: self.ui_text.pop(0)

    def _update_ui(self, frame, gesture_result, emg_data, intent_result):
        """Update the UI overlay"""
        # FPS
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        # Auth status
        auth_text = "Authenticated" if self.authenticated else "Not Authenticated"
        auth_color = (0, 255, 0) if self.authenticated else (0, 0, 255)
        cv2.putText(frame, auth_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, auth_color, 2)
        # Calib status
        calib_text = "Calibrated" if self.calibrated else "Not Calibrated"
        calib_color = (0, 255, 0) if self.calibrated else (0, 0, 255)
        cv2.putText(frame, calib_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, calib_color, 2)

        if self.config['ui']['show_landmarks'] and gesture_result:
            self.gesture_recognizer.draw_landmarks(frame, gesture_result.get('hands', []))

        y_offset = 90
        if self.config['ui']['show_predictions'] and gesture_result:
            for hand in gesture_result.get('hands', []):
                text = f"Gesture: {hand.get('gesture', 'N/A')} ({hand.get('confidence', 0):.2f})"
                cv2.putText(frame, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                y_offset += 25

        if self.config['ui']['show_emg'] and emg_data:
            text = f"EMG: {emg_data.get('class', 'N/A')} ({emg_data.get('confidence', 0):.2f})"
            cv2.putText(frame, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            y_offset += 25

        if self.config['ui']['show_intent'] and intent_result:
            text = f"Intent: {intent_result.get('intent', 'N/A')} ({intent_result.get('confidence', 0):.2f})"
            cv2.putText(frame, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

if __name__ == "__main__":
    app = NeuroScribeApp()
    app.start()
