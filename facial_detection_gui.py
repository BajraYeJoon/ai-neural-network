import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
from PIL import Image, ImageTk
import numpy as np
import threading

class FacialDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Facial Structure Detection")
        self.root.geometry("900x700")
        
        self.cap = None
        self.running = False
        
        # Load OpenCV face detection models
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        self.mouth_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')
        
        self.setup_gui()
    
    def setup_gui(self):
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Control buttons
        control_frame = ttk.Frame(main_frame)
        control_frame.grid(row=0, column=0, columnspan=2, pady=(0, 10))
        
        self.start_btn = ttk.Button(control_frame, text="Start Camera", command=self.start_camera)
        self.start_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        self.stop_btn = ttk.Button(control_frame, text="Stop Camera", command=self.stop_camera, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        self.load_btn = ttk.Button(control_frame, text="Load Image", command=self.load_image)
        self.load_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        # Detection options
        options_frame = ttk.LabelFrame(main_frame, text="Detection Options", padding="5")
        options_frame.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N), padx=(10, 0))
        
        self.detect_face = tk.BooleanVar(value=True)
        self.detect_eyes = tk.BooleanVar(value=True)
        self.detect_mouth = tk.BooleanVar(value=True)
        self.detect_nose = tk.BooleanVar(value=True)
        
        ttk.Checkbutton(options_frame, text="Face", variable=self.detect_face).pack(anchor=tk.W)
        ttk.Checkbutton(options_frame, text="Eyes", variable=self.detect_eyes).pack(anchor=tk.W)
        ttk.Checkbutton(options_frame, text="Mouth", variable=self.detect_mouth).pack(anchor=tk.W)
        ttk.Checkbutton(options_frame, text="Nose", variable=self.detect_nose).pack(anchor=tk.W)
        
        # Video display
        self.video_label = ttk.Label(main_frame, text="Camera feed will appear here")
        self.video_label.grid(row=2, column=0, padx=(0, 10))
        
        # Detection results
        results_frame = ttk.LabelFrame(main_frame, text="Detection Results", padding="5")
        results_frame.grid(row=2, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(10, 0))
        
        self.results_text = tk.Text(results_frame, width=35, height=25)
        scrollbar = ttk.Scrollbar(results_frame, orient=tk.VERTICAL, command=self.results_text.yview)
        self.results_text.configure(yscrollcommand=scrollbar.set)
        
        self.results_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, relief=tk.SUNKEN)
        status_bar.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(10, 0))
    
    def detect_facial_features(self, frame):
        """Detect facial features in the frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detections = {
            'faces': [],
            'eyes': [],
            'mouths': [],
            'noses': []
        }
        
        # Detect faces
        if self.detect_face.get():
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            detections['faces'] = faces
            
            # For each face, detect features within the face region
            for (x, y, w, h) in faces:
                roi_gray = gray[y:y+h, x:x+w]
                roi_color = frame[y:y+h, x:x+w]
                
                # Detect eyes within face
                if self.detect_eyes.get():
                    eyes = self.eye_cascade.detectMultiScale(roi_gray)
                    for (ex, ey, ew, eh) in eyes:
                        detections['eyes'].append((x+ex, y+ey, ew, eh))
                
                # Detect mouth within face
                if self.detect_mouth.get():
                    mouths = self.mouth_cascade.detectMultiScale(roi_gray, 1.7, 11)
                    for (mx, my, mw, mh) in mouths:
                        detections['mouths'].append((x+mx, y+my, mw, mh))
                
                # Estimate nose position (center-top area of face)
                if self.detect_nose.get():
                    nose_x = x + w//2 - 20
                    nose_y = y + h//3
                    nose_w = 40
                    nose_h = h//3
                    detections['noses'].append((nose_x, nose_y, nose_w, nose_h))
        
        return detections
    
    def draw_facial_features(self, frame, detections):
        """Draw detected facial features on frame"""
        # Draw faces (blue rectangles)
        for (x, y, w, h) in detections['faces']:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(frame, 'Face', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        # Draw eyes (green rectangles)
        for (x, y, w, h) in detections['eyes']:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, 'Eye', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Draw mouths (red rectangles)
        for (x, y, w, h) in detections['mouths']:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
            cv2.putText(frame, 'Mouth', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        # Draw noses (yellow rectangles)
        for (x, y, w, h) in detections['noses']:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 255), 2)
            cv2.putText(frame, 'Nose', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        return frame
    
    def update_results(self, detections):
        """Update detection results in GUI"""
        self.results_text.delete(1.0, tk.END)
        
        total_features = sum(len(features) for features in detections.values())
        
        if total_features > 0:
            self.results_text.insert(tk.END, "Detected Facial Features:\n\n")
            
            # Faces
            if detections['faces']:
                self.results_text.insert(tk.END, f"👤 Faces: {len(detections['faces'])}\n")
                for i, (x, y, w, h) in enumerate(detections['faces'], 1):
                    self.results_text.insert(tk.END, f"   Face {i}: ({x}, {y}) {w}x{h}\n")
                self.results_text.insert(tk.END, "\n")
            
            # Eyes
            if detections['eyes']:
                self.results_text.insert(tk.END, f"👁️ Eyes: {len(detections['eyes'])}\n")
                for i, (x, y, w, h) in enumerate(detections['eyes'], 1):
                    self.results_text.insert(tk.END, f"   Eye {i}: ({x}, {y}) {w}x{h}\n")
                self.results_text.insert(tk.END, "\n")
            
            # Mouths
            if detections['mouths']:
                self.results_text.insert(tk.END, f"👄 Mouths: {len(detections['mouths'])}\n")
                for i, (x, y, w, h) in enumerate(detections['mouths'], 1):
                    self.results_text.insert(tk.END, f"   Mouth {i}: ({x}, {y}) {w}x{h}\n")
                self.results_text.insert(tk.END, "\n")
            
            # Noses
            if detections['noses']:
                self.results_text.insert(tk.END, f"👃 Noses: {len(detections['noses'])}\n")
                for i, (x, y, w, h) in enumerate(detections['noses'], 1):
                    self.results_text.insert(tk.END, f"   Nose {i}: ({x}, {y}) {w}x{h}\n")
                self.results_text.insert(tk.END, "\n")
            
            # Analysis
            self.results_text.insert(tk.END, "Analysis:\n")
            face_count = len(detections['faces'])
            eye_count = len(detections['eyes'])
            
            if face_count > 0:
                self.results_text.insert(tk.END, f"• {face_count} person(s) detected\n")
                if eye_count >= 2:
                    self.results_text.insert(tk.END, "• Both eyes likely visible\n")
                elif eye_count == 1:
                    self.results_text.insert(tk.END, "• Profile view or one eye hidden\n")
                
                if detections['mouths']:
                    self.results_text.insert(tk.END, "• Mouth detected\n")
                if detections['noses']:
                    self.results_text.insert(tk.END, "• Nose region identified\n")
        else:
            self.results_text.insert(tk.END, "No facial features detected\n\nTips:\n")
            self.results_text.insert(tk.END, "• Ensure good lighting\n")
            self.results_text.insert(tk.END, "• Face the camera directly\n")
            self.results_text.insert(tk.END, "• Move closer to camera\n")
            self.results_text.insert(tk.END, "• Remove obstructions")
    
    def camera_loop(self):
        """Main camera processing loop"""
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                # Resize frame for better performance
                frame = cv2.resize(frame, (640, 480))
                
                # Detect facial features
                detections = self.detect_facial_features(frame)
                
                # Draw detections
                frame_with_detections = self.draw_facial_features(frame.copy(), detections)
                
                # Convert to PIL Image for tkinter
                frame_rgb = cv2.cvtColor(frame_with_detections, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(frame_rgb)
                photo = ImageTk.PhotoImage(pil_image)
                
                # Update GUI
                self.video_label.configure(image=photo)
                self.video_label.image = photo
                
                # Update results
                self.update_results(detections)
                
                # Update status
                total_features = sum(len(features) for features in detections.values())
                self.status_var.set(f"Processing... Found {total_features} facial features")
            
            # Small delay
            self.root.after(30)
    
    def start_camera(self):
        """Start camera capture"""
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Could not open camera")
                return
            
            self.running = True
            self.start_btn.configure(state=tk.DISABLED)
            self.stop_btn.configure(state=tk.NORMAL)
            
            # Start camera loop in separate thread
            self.camera_thread = threading.Thread(target=self.camera_loop)
            self.camera_thread.daemon = True
            self.camera_thread.start()
            
            self.status_var.set("Camera started - detecting facial features")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start camera: {e}")
    
    def stop_camera(self):
        """Stop camera capture"""
        self.running = False
        if self.cap:
            self.cap.release()
        
        self.start_btn.configure(state=tk.NORMAL)
        self.stop_btn.configure(state=tk.DISABLED)
        self.status_var.set("Camera stopped")
    
    def load_image(self):
        """Load and process a single image"""
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff")]
        )
        
        if file_path:
            try:
                # Load image
                frame = cv2.imread(file_path)
                frame = cv2.resize(frame, (640, 480))
                
                # Detect facial features
                detections = self.detect_facial_features(frame)
                
                # Draw detections
                frame_with_detections = self.draw_facial_features(frame.copy(), detections)
                
                # Display image
                frame_rgb = cv2.cvtColor(frame_with_detections, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(frame_rgb)
                photo = ImageTk.PhotoImage(pil_image)
                
                self.video_label.configure(image=photo)
                self.video_label.image = photo
                
                # Update results
                self.update_results(detections)
                total_features = sum(len(features) for features in detections.values())
                self.status_var.set(f"Image loaded. Found {total_features} facial features")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image: {e}")
    
    def on_closing(self):
        """Handle window closing"""
        self.stop_camera()
        self.root.destroy()

def main():
    root = tk.Tk()
    app = FacialDetectionApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()