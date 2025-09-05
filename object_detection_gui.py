import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
from PIL import Image, ImageTk
import numpy as np
import threading

class ObjectDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Object Detection App")
        self.root.geometry("800x600")
        
        self.cap = None
        self.running = False
        
        # Load pre-trained model
        self.net = None
        self.classes = []
        self.load_model()
        
        self.setup_gui()
    
    def load_model(self):
        try:
            # Using OpenCV's DNN module with pre-trained COCO model
            # You'll need to download these files (we'll create a simple version first)
            self.classes = [
                "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
                "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
                "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
                "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
                "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
                "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
                "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
                "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
                "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
                "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
                "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
                "toothbrush"
            ]
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {e}")
    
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
        
        # Video display
        self.video_label = ttk.Label(main_frame, text="Camera feed will appear here")
        self.video_label.grid(row=1, column=0, padx=(0, 10))
        
        # Detection results
        results_frame = ttk.LabelFrame(main_frame, text="Detection Results", padding="5")
        results_frame.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.results_text = tk.Text(results_frame, width=30, height=20)
        scrollbar = ttk.Scrollbar(results_frame, orient=tk.VERTICAL, command=self.results_text.yview)
        self.results_text.configure(yscrollcommand=scrollbar.set)
        
        self.results_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, relief=tk.SUNKEN)
        status_bar.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(10, 0))
    
    def detect_objects_simple(self, frame):
        """Simple object detection using color-based detection for demo"""
        detections = []
        
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Define color ranges for simple detection
        color_ranges = {
            "red_object": ([0, 50, 50], [10, 255, 255]),
            "blue_object": ([100, 50, 50], [130, 255, 255]),
            "green_object": ([40, 50, 50], [80, 255, 255])
        }
        
        for color_name, (lower, upper) in color_ranges.items():
            lower = np.array(lower)
            upper = np.array(upper)
            
            # Create mask
            mask = cv2.inRange(hsv, lower, upper)
            
            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 1000:  # Filter small objects
                    x, y, w, h = cv2.boundingRect(contour)
                    confidence = min(area / 10000, 1.0)  # Simple confidence calculation
                    detections.append((color_name, confidence, (x, y, w, h)))
        
        return detections
    
    def draw_detections(self, frame, detections):
        """Draw bounding boxes and labels on frame"""
        for class_name, confidence, (x, y, w, h) in detections:
            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return frame
    
    def update_results(self, detections):
        """Update detection results in GUI"""
        self.results_text.delete(1.0, tk.END)
        
        if detections:
            self.results_text.insert(tk.END, "Detected Objects:\n\n")
            for i, (class_name, confidence, bbox) in enumerate(detections, 1):
                result = f"{i}. {class_name}\n   Confidence: {confidence:.2f}\n   Location: {bbox}\n\n"
                self.results_text.insert(tk.END, result)
        else:
            self.results_text.insert(tk.END, "No objects detected")
    
    def camera_loop(self):
        """Main camera processing loop"""
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                # Resize frame for better performance
                frame = cv2.resize(frame, (640, 480))
                
                # Detect objects
                detections = self.detect_objects_simple(frame)
                
                # Draw detections
                frame_with_detections = self.draw_detections(frame.copy(), detections)
                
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
                self.status_var.set(f"Processing... Found {len(detections)} objects")
            
            # Small delay to prevent overwhelming the GUI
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
            
            self.status_var.set("Camera started")
            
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
                
                # Detect objects
                detections = self.detect_objects_simple(frame)
                
                # Draw detections
                frame_with_detections = self.draw_detections(frame.copy(), detections)
                
                # Display image
                frame_rgb = cv2.cvtColor(frame_with_detections, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(frame_rgb)
                photo = ImageTk.PhotoImage(pil_image)
                
                self.video_label.configure(image=photo)
                self.video_label.image = photo
                
                # Update results
                self.update_results(detections)
                self.status_var.set(f"Image loaded. Found {len(detections)} objects")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image: {e}")
    
    def on_closing(self):
        """Handle window closing"""
        self.stop_camera()
        self.root.destroy()

def main():
    root = tk.Tk()
    app = ObjectDetectionApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()