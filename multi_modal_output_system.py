import pyautogui
import keyboard
import mouse
import subprocess
import json
import os
import time
import threading
import queue
import pyttsx3
import numpy as np
from pynput import keyboard as pynput_keyboard
from pynput import mouse as pynput_mouse

# Platform-specific imports
try:
    import win32gui
    import win32con
    import win32api
    import win32process
    import psutil
    IS_WINDOWS = True
except ImportError:
    IS_WINDOWS = False
    print("Windows-specific libraries not found. Active window tracking will be disabled.")


class MultiModalOutputSystem:
    def __init__(self):
        # Initialize text-to-speech
        self.tts_engine = pyttsx3.init()
        self.tts_engine.setProperty('rate', 150)

        # Initialize output queue
        self.output_queue = queue.Queue(maxsize=100)

        # Threading
        self.running = False
        self.output_thread = None

        # Current application tracking
        self.current_app = None
        self.current_window = None

        # Output modes
        self.output_modes = {
            'keyboard': True,
            'mouse': True,
            'voice': False,
            'command': True,
            'api': False
        }

        # API endpoints
        self.api_endpoints = []

        # Keyboard and mouse listeners
        self.keyboard_listener = None
        self.mouse_listener = None

        # Start tracking active window if on Windows
        if IS_WINDOWS:
            self._start_window_tracking()

    def start(self):
        """Start the output system"""
        self.running = True

        # Start output thread
        self.output_thread = threading.Thread(target=self._process_output)
        self.output_thread.daemon = True
        self.output_thread.start()

        # Start keyboard and mouse listeners
        self._start_listeners()

    def stop(self):
        """Stop the output system"""
        self.running = False

        # Stop listeners
        if self.keyboard_listener:
            self.keyboard_listener.stop()
        if self.mouse_listener:
            self.mouse_listener.stop()

    def _start_window_tracking(self):
        """Start tracking the active window"""
        def track_window():
            while self.running:
                try:
                    # Get active window
                    hwnd = win32gui.GetForegroundWindow()

                    if hwnd != self.current_window:
                        self.current_window = hwnd

                        # Get window title
                        window_title = win32gui.GetWindowText(hwnd)

                        # Get process ID
                        _, pid = win32process.GetWindowThreadProcessId(hwnd)

                        # Get process name
                        process = psutil.Process(pid)
                        process_name = process.name()

                        # Determine application type
                        app_type = self._determine_app_type(process_name, window_title)

                        self.current_app = app_type
                        print(f"Active application changed: {app_type} ({process_name})")

                except Exception as e:
                    # This can happen if the window closes while we are querying it
                    # print(f"Error tracking window: {e}")
                    pass

                time.sleep(0.5)

        thread = threading.Thread(target=track_window)
        thread.daemon = True
        thread.start()

    def _determine_app_type(self, process_name, window_title):
        """Determine the type of application based on process name and window title"""
        process_name = process_name.lower()
        window_title = window_title.lower()

        # Text editors
        if any(name in process_name for name in ['notepad', 'notepad++', 'sublime', 'atom', 'vscode', 'vim']):
            return 'text_editor'

        # Browsers
        if any(name in process_name for name in ['chrome', 'firefox', 'edge', 'safari', 'opera']):
            return 'browser'

        # Terminals
        if any(name in process_name for name in ['cmd', 'powershell', 'terminal', 'bash', 'zsh']):
            return 'terminal'

        # File managers
        if any(name in process_name for name in ['explorer', 'finder', 'nautilus', 'dolphin']):
            return 'file_manager'

        # Office applications
        if any(name in process_name for name in ['winword', 'excel', 'powerpnt', 'word', 'excel', 'powerpoint']):
            return 'office'

        # Code editors
        if any(name in process_name for name in ['codeblocks', 'dev-cpp', 'eclipse', 'intellij', 'pycharm']):
            return 'code_editor'

        # Default
        return 'other'

    def _start_listeners(self):
        """Start keyboard and mouse listeners for monitoring"""
        def on_key_press(key):
            pass

        def on_key_release(key):
            pass

        def on_mouse_move(x, y):
            pass

        def on_mouse_click(x, y, button, pressed):
            pass

        def on_mouse_scroll(x, y, dx, dy):
            pass

        # Start listeners in a separate thread to avoid blocking
        def run_listeners():
            self.keyboard_listener = pynput_keyboard.Listener(on_press=on_key_press, on_release=on_key_release)
            self.mouse_listener = pynput_mouse.Listener(on_move=on_mouse_move, on_click=on_mouse_click, on_scroll=on_mouse_scroll)
            self.keyboard_listener.start()
            self.mouse_listener.start()
            self.keyboard_listener.join()
            self.mouse_listener.join()

        listener_thread = threading.Thread(target=run_listeners)
        listener_thread.daemon = True
        listener_thread.start()

    def add_output(self, intent, data=None):
        """Add an output command to the queue"""
        output = {
            'intent': intent,
            'data': data or {},
            'timestamp': time.time(),
            'app_context': self.current_app
        }

        if not self.output_queue.full():
            self.output_queue.put(output)

    def _process_output(self):
        """Process output commands in a separate thread"""
        while self.running:
            if not self.output_queue.empty():
                output = self.output_queue.get()
                intent = output['intent']
                data = output['data']
                app_context = output['app_context']

                handler = getattr(self, f"_handle_{intent}", self._handle_unknown)
                handler(data, app_context)

            time.sleep(0.01)

    def _handle_unknown(self, data, app_context):
        print(f"Unknown intent: {data.get('intent', 'N/A')}")

    def _handle_type_text(self, data, app_context):
        self._type_text(data.get('text', ''), app_context)

    def _handle_delete_text(self, data, app_context):
        self._delete_text(data.get('count', 1), app_context)

    # ... (map all other intents to handlers) ...
    def _type_text(self, text, app_context):
        """Type text using keyboard"""
        if not self.output_modes['keyboard']: return
        pyautogui.write(text)
        if self.output_modes['voice']: self._speak(f"Typed: {text}")

    def _delete_text(self, count, app_context):
        """Delete text using keyboard"""
        if not self.output_modes['keyboard']: return
        for _ in range(count):
            pyautogui.press('backspace')
        if self.output_modes['voice']: self._speak(f"Deleted {count} characters")

    def _move_cursor(self, direction, amount, app_context):
        """Move cursor using keyboard"""
        if not self.output_modes['keyboard']: return
        key_map = {'left': 'left', 'right': 'right', 'up': 'up', 'down': 'down', 'home': 'home', 'end': 'end', 'page_up': 'pageup', 'page_down': 'pagedown'}
        key = key_map.get(direction, 'right')
        for _ in range(amount):
            pyautogui.press(key)
        if self.output_modes['voice']: self._speak(f"Moved cursor {direction}")

    def _select_text(self, start, end, app_context):
        """Select text using keyboard"""
        if not self.output_modes['keyboard']: return
        pyautogui.press('home')
        for _ in range(start):
            pyautogui.press('right')
        pyautogui.keyDown('shift')
        for _ in range(end - start):
            pyautogui.press('right')
        pyautogui.keyUp('shift')
        if self.output_modes['voice']: self._speak(f"Selected text from position {start} to {end}")

    def _copy_text(self, app_context):
        """Copy text to clipboard"""
        if not self.output_modes['keyboard']: return
        pyautogui.hotkey('ctrl', 'c')
        if self.output_modes['voice']: self._speak("Copied text")

    def _paste_text(self, app_context):
        """Paste text from clipboard"""
        if not self.output_modes['keyboard']: return
        pyautogui.hotkey('ctrl', 'v')
        if self.output_modes['voice']: self._speak("Pasted text")

    def _cut_text(self, app_context):
        """Cut text to clipboard"""
        if not self.output_modes['keyboard']: return
        pyautogui.hotkey('ctrl', 'x')
        if self.output_modes['voice']: self._speak("Cut text")

    def _format_text(self, format_type, app_context):
        """Format text using keyboard shortcuts"""
        if not self.output_modes['keyboard']: return
        if format_type == 'bold': pyautogui.hotkey('ctrl', 'b')
        elif format_type == 'italic': pyautogui.hotkey('ctrl', 'i')
        elif format_type == 'underline': pyautogui.hotkey('ctrl', 'u')
        if self.output_modes['voice']: self._speak(f"Formatted text as {format_type}")

    def _execute_command(self, command, app_context):
        """Execute a command"""
        if not self.output_modes['command']: return
        if app_context == 'terminal':
            pyautogui.write(command)
            pyautogui.press('enter')
        else:
            if os.name == 'nt': subprocess.Popen(['cmd', '/k', command])
            else: subprocess.Popen(['x-terminal-emulator', '-e', command])
        if self.output_modes['voice']: self._speak(f"Executed command: {command}")

    def _open_application(self, app, app_context):
        """Open an application"""
        if not self.output_modes['command']: return
        try:
            if os.path.exists(app):
                if os.name == 'nt': os.startfile(app)
                else: subprocess.Popen(['xdg-open', app])
            else:
                if os.name == 'nt': subprocess.Popen([app])
                else: subprocess.Popen([app])
            if self.output_modes['voice']: self._speak(f"Opened application: {app}")
        except Exception as e:
            print(f"Failed to open application {app}: {e}")
            if self.output_modes['voice']: self._speak(f"Failed to open application {app}")

    def _close_application(self, app_context):
        """Close the current application"""
        if not self.output_modes['keyboard']: return
        pyautogui.hotkey('alt', 'f4')
        if self.output_modes['voice']: self._speak("Closed application")

    def _save_file(self, filename, app_context):
        """Save the current file"""
        if not self.output_modes['keyboard']: return
        pyautogui.hotkey('ctrl', 's')
        if filename:
            time.sleep(0.5)
            pyautogui.write(filename)
            pyautogui.press('enter')
        if self.output_modes['voice']: self._speak(f"Saved file: {filename}")

    def _load_file(self, filename, app_context):
        """Load a file"""
        if not self.output_modes['keyboard']: return
        pyautogui.hotkey('ctrl', 'o')
        if filename:
            time.sleep(0.5)
            pyautogui.write(filename)
            pyautogui.press('enter')
        if self.output_modes['voice']: self._speak(f"Loaded file: {filename}")

    def _scroll(self, direction, amount, app_context):
        """Scroll in the specified direction"""
        if not self.output_modes['mouse']: return
        if direction == 'up': pyautogui.scroll(amount)
        else: pyautogui.scroll(-amount)
        if self.output_modes['voice']: self._speak(f"Scrolled {direction}")

    def _zoom(self, direction, amount, app_context):
        """Zoom in or out"""
        if not self.output_modes['keyboard']: return
        if direction == 'in':
            for _ in range(amount): pyautogui.hotkey('ctrl', '+')
        else:
            for _ in range(amount): pyautogui.hotkey('ctrl', '-')
        if self.output_modes['voice']: self._speak(f"Zoomed {direction}")

    def _rotate_view(self, angle, app_context):
        """Rotate the view (for applications that support it)"""
        if not self.output_modes['keyboard']: return
        pyautogui.hotkey('ctrl', 'r')
        if self.output_modes['voice']: self._speak(f"Rotated view by {angle} degrees")

    def _pan_view(self, direction, amount, app_context):
        """Pan the view (for applications that support it)"""
        if not self.output_modes['mouse']: return
        pyautogui.keyDown('space')
        if direction == 'left': pyautogui.move(-amount * 10, 0, duration=0.2)
        elif direction == 'right': pyautogui.move(amount * 10, 0, duration=0.2)
        elif direction == 'up': pyautogui.move(0, -amount * 10, duration=0.2)
        elif direction == 'down': pyautogui.move(0, amount * 10, duration=0.2)
        pyautogui.keyUp('space')
        if self.output_modes['voice']: self._speak(f"Panned view {direction}")

    def _special_action(self, action, app_context):
        """Perform a special action"""
        if not self.output_modes['keyboard']: return
        if action == 'screenshot':
            screenshot = pyautogui.screenshot()
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            filename = f"screenshot_{timestamp}.png"
            screenshot.save(filename)
            if self.output_modes['voice']: self._speak(f"Took screenshot: {filename}")
        elif action == 'lock_screen':
            if os.name == 'nt': pyautogui.hotkey('win', 'l')
            else: pyautogui.hotkey('ctrl', 'alt', 'l')
            if self.output_modes['voice']: self._speak("Locked screen")
        elif action == 'mute':
            pyautogui.press('volumemute')
            if self.output_modes['voice']: self._speak("Muted audio")

    def _speak(self, text):
        """Speak text using text-to-speech"""
        def speak():
            try:
                self.tts_engine.say(text)
                self.tts_engine.runAndWait()
            except Exception as e:
                print(f"TTS Error: {e}")

        thread = threading.Thread(target=speak)
        thread.daemon = True
        thread.start()

    def set_output_mode(self, mode, enabled):
        """Enable or disable an output mode"""
        if mode in self.output_modes:
            self.output_modes[mode] = enabled
            print(f"Output mode '{mode}' {'enabled' if enabled else 'disabled'}")

    def add_api_endpoint(self, endpoint):
        """Add an API endpoint for output"""
        self.api_endpoints.append(endpoint)
        print(f"Added API endpoint: {endpoint}")
