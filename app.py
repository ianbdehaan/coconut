import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import numpy as np
import pyaudio
import librosa
import pretty_midi
from scipy.signal import medfilt
from gradio_client import Client, handle_file
import os
import tempfile
import sys
import warnings
import time


# Global PyAudio instance to avoid repeated init/terminate
_pyaudio_instance = None
_pyaudio_lock = threading.Lock()

def get_pyaudio():
    """Get or create the global PyAudio instance"""
    global _pyaudio_instance
    with _pyaudio_lock:
        if _pyaudio_instance is None:
            _pyaudio_instance = pyaudio.PyAudio()
        return _pyaudio_instance

class MelodyToMidiApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Melody to MIDI Harmony Generator")
        self.root.geometry("700x650")
        self.root.resizable(False, False)  # Fixed size to prevent weird spacing
        
        # Recording parameters
        self.sample_rate = None
        self.device_index = None
        self.available_devices = []
        self.is_recording = False
        self.audio_data = []
        self.melody_midi_path = None
        self.harmony_midi_path = None
        
        # Detect audio devices and sample rate
        self.detect_audio_devices()
        
        # Setup UI
        self.setup_ui()
        
    def detect_audio_devices(self):
        """Detect all available audio input devices"""
        try:
            p = get_pyaudio()
            
            self.available_devices = []
            
            # Get all input devices
            for i in range(p.get_device_count()):
                try:
                    dev_info = p.get_device_info_by_index(i)
                    if dev_info['maxInputChannels'] > 0:
                        self.available_devices.append({
                            'index': i,
                            'name': dev_info['name'],
                            'channels': dev_info['maxInputChannels'],
                            'default_rate': int(dev_info['defaultSampleRate'])
                        })
                except Exception as e:
                    continue
            
            if not self.available_devices:
                messagebox.showerror("Error", "No audio input devices found!")
                self.root.quit()
                return
            
            # Set default device - prefer pulse/pipewire over others
            self.device_index = self.available_devices[0]['index']
            try:
                default_device = p.get_default_input_device_info()
                self.device_index = default_device['index']
            except:
                # Look for pulse or pipewire as fallback
                for dev in self.available_devices:
                    if 'pulse' in dev['name'].lower() or 'pipewire' in dev['name'].lower():
                        self.device_index = dev['index']
                        break
            
            # Set sample rate from device info (don't test)
            for dev in self.available_devices:
                if dev['index'] == self.device_index:
                    self.sample_rate = dev['default_rate']
                    break
            
            print(f"Found {len(self.available_devices)} input device(s)")
            for dev in self.available_devices:
                print(f"  [{dev['index']}] {dev['name']} ({dev['channels']} channels, {dev['default_rate']} Hz)")
            print(f"Selected device: {self.device_index} at {self.sample_rate} Hz")
        
        except Exception as e:
            messagebox.showerror("Error", f"Failed to initialize audio:\n{str(e)}")
            self.root.quit()
    
    def detect_sample_rate(self, device_index):
        """Detect supported sample rate for a specific device"""
        # Get device info without initializing PyAudio
        for dev in self.available_devices:
            if dev['index'] == device_index:
                # Try common rates, prefer device default
                preferred_rates = [dev['default_rate'], 44100, 48000, 22050, 16000]
                
                # Remove duplicates while preserving order
                seen = set()
                preferred_rates = [x for x in preferred_rates if not (x in seen or seen.add(x))]
                
                for rate in preferred_rates:
                    if self._test_sample_rate(device_index, rate):
                        self.sample_rate = rate
                        print(f"Using sample rate: {rate} Hz for device {device_index}")
                        return
                
                # If all fail, use device default without testing
                self.sample_rate = dev['default_rate']
                print(f"Using device default (untested): {self.sample_rate} Hz")
                return
    
    def _test_sample_rate(self, device_index, rate):
        """Test if a sample rate works without crashing"""
        p = None
        stream = None
        try:
            p = pyaudio.PyAudio()
            stream = p.open(
                format=pyaudio.paFloat32,
                channels=1,
                rate=rate,
                input=True,
                input_device_index=device_index,
                frames_per_buffer=1024,
                start=False
            )
            stream.close()
            return True
        except:
            return False
        finally:
            if stream:
                try:
                    stream.close()
                except:
                    pass
            if p:
                try:
                    p.terminate()
                except:
                    pass
        
    def setup_ui(self):
        # Title
        title_label = tk.Label(self.root, text="Melody to MIDI Harmony Generator", 
                               font=("Arial", 16, "bold"))
        title_label.pack(pady=20)
        
        # Main content frame with two columns
        main_frame = tk.Frame(self.root)
        main_frame.pack(fill="both", padx=20, pady=10)
        
        # Left column - Record and Convert
        left_column = tk.Frame(main_frame)
        left_column.pack(side="left", fill="both", expand=True, padx=(0, 10))
        
        # Recording section
        record_frame = tk.LabelFrame(left_column, text="Option A: Record Melody", 
                                     font=("Arial", 12, "bold"), padx=15, pady=15)
        record_frame.pack(fill="x", pady=(0, 10))
        
        # Audio device selection inside Option A
        device_section = tk.Frame(record_frame)
        device_section.pack(fill="x", pady=(0, 10))
        
        tk.Label(device_section, text="Audio Input Device:", 
                font=("Arial", 9, "bold")).pack(anchor="w", pady=(0, 3))
        
        # Create dropdown with device names
        device_names = [f"{dev['name']}" for dev in self.available_devices]
        self.device_var = tk.StringVar()
        
        # Set default selection
        current_dev = next((d for d in self.available_devices if d['index'] == self.device_index), None)
        if current_dev:
            self.device_var.set(current_dev['name'])
        
        device_dropdown = ttk.Combobox(device_section, textvariable=self.device_var, 
                                       values=device_names, state="readonly", 
                                       width=35, font=("Arial", 9))
        device_dropdown.pack(fill="x", pady=(0, 3))
        device_dropdown.bind("<<ComboboxSelected>>", self.on_device_change)
        
        self.device_info_label = tk.Label(device_section, 
                                         text=f"Sample Rate: {self.sample_rate} Hz", 
                                         font=("Arial", 8), fg="gray")
        self.device_info_label.pack(anchor="w")
        
        # Separator line
        ttk.Separator(record_frame, orient='horizontal').pack(fill='x', pady=10)
        
        tk.Label(record_frame, text="Record Audio", 
                font=("Arial", 10, "bold")).pack(pady=(0, 5))
        
        self.record_btn = tk.Button(record_frame, text="Record Audio", 
                                    command=self.toggle_recording,
                                    bg="#4CAF50", fg="white", 
                                    font=("Arial", 11), padx=15, pady=10)
        self.record_btn.pack(pady=5)
        
        self.status_label = tk.Label(record_frame, text="Ready to record", 
                                     font=("Arial", 9), fg="gray", wraplength=250)
        self.status_label.pack(pady=5)
        
        # Separator line
        ttk.Separator(record_frame, orient='horizontal').pack(fill='x', pady=10)
        
        # Conversion section (inside Option A)
        tk.Label(record_frame, text="Convert to MIDI", 
                font=("Arial", 10, "bold")).pack(pady=(0, 5))
        
        self.convert_btn = tk.Button(record_frame, text="Convert to MIDI", 
                                     command=self.convert_to_midi,
                                     bg="#2196F3", fg="white", 
                                     font=("Arial", 11), padx=15, pady=10,
                                     state="disabled")
        self.convert_btn.pack(pady=5)
        
        self.midi_status_label = tk.Label(record_frame, text="", 
                                          font=("Arial", 9), fg="gray", wraplength=250)
        self.midi_status_label.pack(pady=5)
        
        # Right column - Load MIDI
        right_column = tk.Frame(main_frame)
        right_column.pack(side="right", fill="both", expand=True, padx=(10, 0))
        
        load_frame = tk.LabelFrame(right_column, text="Option B: Load MIDI File", 
                                   font=("Arial", 12, "bold"), padx=15, pady=15)
        load_frame.pack(fill="x")
        
        tk.Label(load_frame, text="Skip recording & conversion", 
                font=("Arial", 10, "italic"), fg="gray").pack(pady=(0, 10))
        
        self.load_btn = tk.Button(load_frame, text="Load MIDI File", 
                                 command=self.load_midi_file,
                                 bg="#9C27B0", fg="white", 
                                 font=("Arial", 11), padx=15, pady=10)
        self.load_btn.pack(pady=5)
        
        self.load_status_label = tk.Label(load_frame, text="", 
                                          font=("Arial", 9), fg="gray", wraplength=250)
        self.load_status_label.pack(pady=5)
        
        # Separator
        separator = ttk.Separator(self.root, orient='horizontal')
        separator.pack(fill='x', padx=20, pady=15)
        
        # Harmony section (centered)
        harmony_container = tk.Frame(self.root)
        harmony_container.pack(fill="x", padx=20, pady=(0, 20))
        
        harmony_frame = tk.Frame(harmony_container)
        harmony_frame.pack()
        
        tk.Label(harmony_frame, text="Generate Harmony", 
                font=("Arial", 11, "bold")).pack(pady=(0, 5))
        
        self.harmony_btn = tk.Button(harmony_frame, text="Create Harmony", 
                                     command=self.create_harmony,
                                     bg="#FF9800", fg="white", 
                                     font=("Arial", 12), padx=20, pady=12,
                                     state="disabled")
        self.harmony_btn.pack(pady=5)
        
        self.harmony_status_label = tk.Label(harmony_frame, text="", 
                                            font=("Arial", 9), fg="gray")
        self.harmony_status_label.pack(pady=5)
    
    def on_device_change(self, event=None):
        """Handle audio device selection change"""
        selected_name = self.device_var.get()
        
        # Find the device by name
        selected_dev = next((d for d in self.available_devices if d['name'] == selected_name), None)
        
        if selected_dev:
            self.device_index = selected_dev['index']
            self.sample_rate = selected_dev['default_rate']
            
            # Update display
            dev_info = f"Sample Rate: {self.sample_rate} Hz | Channels: {selected_dev['channels']}"
            self.device_info_label.config(text=dev_info)
            print(f"Switched to device: {selected_name} (index {self.device_index})")
    
    def toggle_recording(self):
        if not self.is_recording:
            self.start_recording()
        else:
            self.stop_recording()
    
    def load_midi_file(self):
        """Load a MIDI file from disk"""
        file_path = filedialog.askopenfilename(
            title="Select MIDI File",
            filetypes=[("MIDI files", "*.mid *.midi"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                # Validate MIDI file
                midi = pretty_midi.PrettyMIDI(file_path)
                
                # Copy to temp location for consistent handling
                temp_dir = tempfile.gettempdir()
                self.melody_midi_path = os.path.join(temp_dir, "loaded_melody.mid")
                import shutil
                shutil.copy(file_path, self.melody_midi_path)
                
                # Count total notes
                total_notes = sum(len(inst.notes) for inst in midi.instruments)
                
                self.load_status_label.config(
                    text=f"Loaded: {os.path.basename(file_path)}\n({total_notes} notes)", 
                    fg="green"
                )
                
                # Skip conversion step, go straight to harmony
                self.convert_btn.config(state="disabled")
                self.midi_status_label.config(text="")
                self.harmony_btn.config(state="normal")
                
                # Disable recording while MIDI is loaded
                self.record_btn.config(state="disabled")
                self.status_label.config(text="MIDI file loaded - recording disabled", fg="gray")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load MIDI file:\n{str(e)}")
                self.load_status_label.config(text="Failed to load MIDI", fg="red")
    
    def start_recording(self):
        # Reset MIDI path and re-enable conversion
        self.melody_midi_path = None
        self.convert_btn.config(state="disabled")
        self.harmony_btn.config(state="disabled")
        self.midi_status_label.config(text="")
        self.load_btn.config(state="disabled")
        
        self.is_recording = True
        self.audio_data = []
        self.record_btn.config(text="Stop Recording", bg="#f44336")
        self.status_label.config(text="Recording... Sing or play your melody!", fg="red")
        
        # Start recording in a separate thread
        threading.Thread(target=self.record_audio, daemon=True).start()
    
    def record_audio(self):
        p = pyaudio.PyAudio()
        try:
            stream = p.open(format=pyaudio.paFloat32,
                           channels=1,
                           rate=self.sample_rate,
                           input=True,
                           input_device_index=self.device_index,
                           frames_per_buffer=1024)
            
            while self.is_recording:
                try:
                    data = stream.read(1024, exception_on_overflow=False)
                    audio_array = np.frombuffer(data, dtype=np.float32)
                    self.audio_data.append(audio_array)
                except Exception as e:
                    print(f"Recording error: {e}")
                    break
            
            stream.stop_stream()
            stream.close()
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Recording Error", 
                                                             f"Failed to start recording:\n{str(e)}"))
            self.root.after(0, lambda: self.record_btn.config(text="🎤 Start Recording", bg="#4CAF50"))
            self.root.after(0, lambda: self.status_label.config(text="Recording failed", fg="red"))
        finally:
            p.terminate()
    
    def stop_recording(self):
        self.is_recording = False
        self.record_btn.config(text="Record Audio", bg="#4CAF50")
        self.load_btn.config(state="normal")
        
        if len(self.audio_data) > 0:
            self.status_label.config(text=f"Recording complete! Duration: {len(self.audio_data) * 1024 / self.sample_rate:.1f}s", fg="green")
            self.convert_btn.config(state="normal")
        else:
            self.status_label.config(text="No audio recorded", fg="red")
    
    def convert_to_midi(self):
        if len(self.audio_data) == 0:
            messagebox.showerror("Error", "No audio data to convert!")
            return
        
        self.midi_status_label.config(text="Converting to MIDI...", fg="blue")
        threading.Thread(target=self._convert_to_midi_thread, daemon=True).start()
    
    def _convert_to_midi_thread(self):
        try:
            # Combine audio data
            audio = np.concatenate(self.audio_data)
            
            # Extract pitch using librosa
            f0, voiced_flag, voiced_probs = librosa.pyin(audio, 
                                                         fmin=librosa.note_to_hz('C2'),
                                                         fmax=librosa.note_to_hz('C7'),
                                                         sr=self.sample_rate)
            
            # Clean up pitch track
            f0_clean = f0.copy()
            f0_clean[~voiced_flag] = np.nan
            
            # Convert to MIDI
            midi = pretty_midi.PrettyMIDI()
            instrument = pretty_midi.Instrument(program=0)  # Acoustic Grand Piano
            
            # Parameters for note detection
            hop_length = 512
            time_per_frame = hop_length / self.sample_rate
            
            current_note = None
            note_start = None
            
            for i, (freq, voiced) in enumerate(zip(f0_clean, voiced_flag)):
                if voiced and not np.isnan(freq):
                    midi_note = int(librosa.hz_to_midi(freq))
                    
                    if current_note is None:
                        current_note = midi_note
                        note_start = i * time_per_frame
                    elif abs(midi_note - current_note) > 0.5:
                        # Note changed, save previous note
                        note_end = i * time_per_frame
                        if note_end - note_start > 0.1:  # Minimum note duration
                            note = pretty_midi.Note(
                                velocity=100,
                                pitch=int(current_note),
                                start=note_start,
                                end=note_end
                            )
                            instrument.notes.append(note)
                        current_note = midi_note
                        note_start = i * time_per_frame
                else:
                    if current_note is not None:
                        note_end = i * time_per_frame
                        if note_end - note_start > 0.1:
                            note = pretty_midi.Note(
                                velocity=100,
                                pitch=int(current_note),
                                start=note_start,
                                end=note_end
                            )
                            instrument.notes.append(note)
                        current_note = None
                        note_start = None
            
            # Add last note if exists
            if current_note is not None and note_start is not None:
                note_end = len(f0_clean) * time_per_frame
                if note_end - note_start > 0.1:
                    note = pretty_midi.Note(
                        velocity=100,
                        pitch=int(current_note),
                        start=note_start,
                        end=note_end
                    )
                    instrument.notes.append(note)
            
            midi.instruments.append(instrument)
            
            # Save MIDI file
            temp_dir = tempfile.gettempdir()
            self.melody_midi_path = os.path.join(temp_dir, "melody.mid")
            midi.write(self.melody_midi_path)
            
            self.root.after(0, self._conversion_complete)
            
        except Exception as e:
            self.root.after(0, lambda: self._conversion_error(str(e)))
    
    def _conversion_complete(self):
        try:
            midi = pretty_midi.PrettyMIDI(self.melody_midi_path)
            total_notes = sum(len(inst.notes) for inst in midi.instruments)
            status_text = f"MIDI created! ({total_notes} notes)"
        except Exception as e:
            status_text = "MIDI created!"
        
        self.midi_status_label.config(text=status_text, fg="green")
        self.harmony_btn.config(state="normal")
        self.load_btn.config(state="normal")
        
        # Ask user where to save the melody MIDI
        save_path = filedialog.asksaveasfilename(
            title="Save Melody MIDI File",
            defaultextension=".mid",
            filetypes=[("MIDI files", "*.mid"), ("All files", "*.*")],
            initialfile="melody.mid"
        )
        
        if save_path:
            import shutil
            shutil.copy(self.melody_midi_path, save_path)
            messagebox.showinfo("Success", f"Melody MIDI saved to:\n{save_path}")
            # Keep temp file for harmony generation
        else:
            messagebox.showinfo("Info", "MIDI file created but not saved.\nYou can still generate harmony from it.")
    
    def _conversion_error(self, error_msg):
        self.midi_status_label.config(text="Conversion failed", fg="red")
        messagebox.showerror("Error", f"Failed to convert to MIDI:\n{error_msg}")
    
    def create_harmony(self):
        if not self.melody_midi_path or not os.path.exists(self.melody_midi_path):
            messagebox.showerror("Error", "No MIDI file available!")
            return
        
        self.harmony_status_label.config(text="Generating harmony via API...", fg="blue")
        threading.Thread(target=self._create_harmony_thread, daemon=True).start()
    
    def _create_harmony_thread(self):
        try:
            client = Client("asigalov61/Harmonic-Melody-MIDI-Mixer")
            result = client.predict(
                input_midi=handle_file(self.melody_midi_path),
                input_find_best_match=False,
                input_adjust_melody_notes_durations=False,
                input_adjust_accompaniment_notes_durations=False,
                input_output_as_solo_piano=False,
                input_remove_drums=False,
                input_output_tempo="Mix Melody",
                input_transform="As-is",
                input_transpose_to_C4=False,
                input_transpose_value=0,
                api_name="/Mix_Melody"
            )
            
            # API returns tuple: (title, info_text, midi_path, audio_path, plot_dict)
            # We need the MIDI file path which is at index 2
            if isinstance(result, tuple) and len(result) >= 3:
                self.harmony_midi_path = result[2]  # MIDI file path
                self.harmony_info = result[1] if len(result) > 1 else ""  # Info text
            elif isinstance(result, dict) and 'path' in result:
                self.harmony_midi_path = result['path']
                self.harmony_info = ""
            else:
                self.harmony_midi_path = result
                self.harmony_info = ""
            
            if not self.harmony_midi_path:
                raise Exception("API returned empty result")
            
            self.root.after(0, self._harmony_complete)
            
        except Exception as e:
            self.root.after(0, lambda: self._harmony_error(str(e)))
    
    def _harmony_complete(self):
        # Display info if available
        info_text = "Harmony created!"
        if hasattr(self, 'harmony_info') and self.harmony_info:
            # Extract key info from the result
            info_lines = self.harmony_info.split('\n')
            if info_lines:
                info_text += f"\n{info_lines[0]}"  # First line typically has useful info
        
        self.harmony_status_label.config(text=info_text, fg="green")
        
        # Ask user where to save
        save_path = filedialog.asksaveasfilename(
            defaultextension=".mid",
            filetypes=[("MIDI files", "*.mid"), ("All files", "*.*")],
            initialfile="harmony.mid"
        )
        
        if save_path:
            import shutil
            shutil.copy(self.harmony_midi_path, save_path)
            messagebox.showinfo("Success", f"Harmony MIDI saved to:\n{save_path}")
        else:
            messagebox.showinfo("Info", f"Harmony file is ready at:\n{self.harmony_midi_path}")
    
    def _harmony_error(self, error_msg):
        self.harmony_status_label.config(text="Harmony generation failed", fg="red")
        messagebox.showerror("Error", f"Failed to generate harmony:\n{error_msg}")

if __name__ == "__main__":
    root = tk.Tk()
    app = MelodyToMidiApp(root)
    root.mainloop()
