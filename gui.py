#!/usr/bin/env python3
"""
Simple GUI for Veo 2 Dynamic Inpainting
Allows loading a video, drawing a mask, and processing through Veo 2 API
"""

import json
import os
import time
import tempfile
from pathlib import Path
import threading
from datetime import datetime

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
from PIL import Image, ImageTk, ImageDraw
import numpy as np
import google.auth
import google.auth.transport.requests
import requests
from google.cloud import storage


class VeoDynamicInpaintingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Veo 2 Inpainting Tool")
        self.root.geometry("900x800")

        # Load configuration
        self.load_config()

        # Initialize variables
        self.video_path = None
        self.first_frame = None
        self.mask_image = None
        self.drawing = False
        self.mask_points = []
        self.canvas_image = None
        self.photo_image = None
        self.invert_mask = tk.BooleanVar(value=False)
        self.inpainting_mode = tk.StringVar(value="dynamic")  # "dynamic" or "static"

        # Config variables
        self.project_id_var = tk.StringVar()
        self.gcs_bucket_var = tk.StringVar()
        self.region_var = tk.StringVar(value="us-central1")

        # Setup GUI
        self.setup_gui()

        # Initialize GCS client if config is valid
        self.storage_client = None
        self.bucket = None
        self.init_gcs_client()

    def log_debug(self, message):
        """Add debug message to the debug output area"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.debug_text.insert(tk.END, f"[{timestamp}] {message}\n")
        self.debug_text.see(tk.END)  # Auto-scroll to bottom

    def update_mask_preview(self):
        """Update the mask preview canvas"""
        if self.mask_image is None:
            return

        # Get mask dimensions
        mask_w, mask_h = self.mask_image.size

        # Calculate scale for preview
        preview_max_w, preview_max_h = 300, 170
        preview_scale = min(preview_max_w/mask_w, preview_max_h/mask_h)
        preview_w = int(mask_w * preview_scale)
        preview_h = int(mask_h * preview_scale)

        # Resize mask for preview
        mask_preview = self.mask_image.resize((preview_w, preview_h), Image.Resampling.NEAREST)

        # Convert to PhotoImage and display
        self.mask_photo = ImageTk.PhotoImage(mask_preview)
        self.mask_canvas.delete("all")
        self.mask_canvas.config(width=preview_w, height=preview_h)
        self.mask_canvas.create_image(0, 0, anchor=tk.NW, image=self.mask_photo)

        # Count pixels for debugging
        mask_array = np.array(self.mask_image)
        black_pixels = np.sum(mask_array == 0)
        white_pixels = np.sum(mask_array == 255)
        total_pixels = mask_array.size

        self.log_debug(f"Mask stats: {white_pixels:,} white (active/process), {black_pixels:,} black (keep), total {total_pixels:,}")

    def load_config(self):
        """Load configuration from config.json if it exists"""
        self.config = {}
        config_path = Path(__file__).parent / 'config.json'

        if config_path.exists():
            try:
                with open(config_path, 'r') as f:
                    self.config = json.load(f)
                    # Configuration loaded successfully - will log after GUI is set up
            except json.JSONDecodeError:
                # Error reading config - will log after GUI is set up
                pass

    def init_gcs_client(self):
        """Initialize GCS client if config is valid"""
        try:
            if self.project_id_var.get() and self.gcs_bucket_var.get():
                self.storage_client = storage.Client(project=self.project_id_var.get())
                self.bucket = self.storage_client.bucket(self.gcs_bucket_var.get())
                self.log_debug(f"GCS client initialized for project: {self.project_id_var.get()}")
                return True
        except Exception as e:
            self.log_debug(f"Failed to initialize GCS client: {e}")
            self.storage_client = None
            self.bucket = None
        return False

    def save_config(self):
        """Save current configuration to config.json"""
        config = {
            "project_id": self.project_id_var.get(),
            "gcs_bucket": self.gcs_bucket_var.get(),
            "region": self.region_var.get()
        }

        if not config["project_id"] or not config["gcs_bucket"]:
            messagebox.showwarning("Warning", "Please fill in Project ID and GCS Bucket")
            return

        config_path = Path(__file__).parent / 'config.json'
        try:
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2)
            self.log_debug(f"Configuration saved to config.json")

            # Reinitialize GCS client with new config
            if self.init_gcs_client():
                messagebox.showinfo("Success", "Configuration saved and GCS client initialized")
            else:
                messagebox.showwarning("Warning", "Configuration saved but GCS client initialization failed")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save configuration: {e}")

    def setup_gui(self):
        """Setup the GUI layout"""
        # Configuration frame at the very top
        config_frame = ttk.LabelFrame(self.root, text="Configuration", padding="10")
        config_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), padx=10, pady=5)

        # Config fields - stacked vertically
        # Project ID row
        ttk.Label(config_frame, text="Project ID:").grid(row=0, column=0, padx=5, pady=2, sticky=tk.W)
        self.project_entry = ttk.Entry(config_frame, textvariable=self.project_id_var, width=40)
        self.project_entry.grid(row=0, column=1, padx=5, pady=2, sticky=tk.W)

        # GCS Bucket row
        ttk.Label(config_frame, text="GCS Bucket:").grid(row=1, column=0, padx=5, pady=2, sticky=tk.W)
        self.bucket_entry = ttk.Entry(config_frame, textvariable=self.gcs_bucket_var, width=40)
        self.bucket_entry.grid(row=1, column=1, padx=5, pady=2, sticky=tk.W)

        # Region row
        ttk.Label(config_frame, text="Region:").grid(row=2, column=0, padx=5, pady=2, sticky=tk.W)
        self.region_entry = ttk.Entry(config_frame, textvariable=self.region_var, width=40)
        self.region_entry.grid(row=2, column=1, padx=5, pady=2, sticky=tk.W)

        # Save button on its own row
        self.save_config_btn = ttk.Button(config_frame, text="Save Configuration", command=self.save_config)
        self.save_config_btn.grid(row=0, column=2, rowspan=3, padx=20, pady=5, sticky=tk.N)

        # Top frame for controls
        control_frame = ttk.Frame(self.root, padding="10")
        control_frame.grid(row=1, column=0, sticky=(tk.W, tk.E))

        # First row - basic controls
        # Load video button
        self.load_btn = ttk.Button(control_frame, text="Load Video", command=self.load_video)
        self.load_btn.grid(row=0, column=0, padx=5)

        # Clear mask button
        self.clear_btn = ttk.Button(control_frame, text="Clear Mask", command=self.clear_mask, state=tk.DISABLED)
        self.clear_btn.grid(row=0, column=1, padx=5)

        # Process button
        self.process_btn = ttk.Button(control_frame, text="Run Inpainting", command=self.process_video, state=tk.DISABLED)
        self.process_btn.grid(row=0, column=2, padx=5)

        # Invert mask checkbox
        self.invert_checkbox = ttk.Checkbutton(
            control_frame,
            text="Invert Mask",
            variable=self.invert_mask,
            command=self.update_mask_display
        )
        self.invert_checkbox.grid(row=0, column=3, padx=5)

        # Status label
        self.status_label = ttk.Label(control_frame, text="Load a video to begin")
        self.status_label.grid(row=0, column=4, padx=20)

        # Second row - mode selection and prompt
        mode_frame = ttk.Frame(control_frame)
        mode_frame.grid(row=1, column=0, columnspan=5, pady=10, sticky=(tk.W, tk.E))

        # Mode selection
        ttk.Label(mode_frame, text="Mode:").grid(row=0, column=0, padx=5)

        self.dynamic_radio = ttk.Radiobutton(
            mode_frame,
            text="Dynamic (Remove Object)",
            variable=self.inpainting_mode,
            value="dynamic",
            command=self.on_mode_change
        )
        self.dynamic_radio.grid(row=0, column=1, padx=5)

        self.static_radio = ttk.Radiobutton(
            mode_frame,
            text="Static (Replace with Prompt)",
            variable=self.inpainting_mode,
            value="static",
            command=self.on_mode_change
        )
        self.static_radio.grid(row=0, column=2, padx=5)

        # Prompt input (for static mode)
        ttk.Label(mode_frame, text="Prompt:").grid(row=0, column=3, padx=5)
        self.prompt_entry = ttk.Entry(mode_frame, width=40, state=tk.DISABLED)
        self.prompt_entry.grid(row=0, column=4, padx=5)

        # Third row - additional parameters
        params_frame = ttk.Frame(control_frame)
        params_frame.grid(row=2, column=0, columnspan=5, pady=5, sticky=(tk.W, tk.E))

        # Sample count selector
        ttk.Label(params_frame, text="Samples:").grid(row=0, column=0, padx=5)
        self.sample_count = tk.IntVar(value=1)
        self.sample_spinner = ttk.Spinbox(
            params_frame,
            from_=1,
            to=4,
            textvariable=self.sample_count,
            width=5
        )
        self.sample_spinner.grid(row=0, column=1, padx=5)
        ttk.Label(params_frame, text="(1-4 video variations)").grid(row=0, column=2, padx=5)

        # Main display frame with video and mask preview
        display_frame = ttk.Frame(self.root, padding="10")
        display_frame.grid(row=2, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Left side - video canvas
        video_frame = ttk.LabelFrame(display_frame, text="Video Frame", padding="5")
        video_frame.grid(row=0, column=0, padx=5, sticky=(tk.N, tk.S))

        self.canvas = tk.Canvas(video_frame, width=600, height=340, bg='gray')
        self.canvas.pack()

        # Right side - mask preview
        mask_frame = ttk.LabelFrame(display_frame, text="Mask Preview", padding="5")
        mask_frame.grid(row=0, column=1, padx=5, sticky=(tk.N, tk.S))

        self.mask_canvas = tk.Canvas(mask_frame, width=300, height=170, bg='gray')
        self.mask_canvas.pack()

        mask_info = ttk.Label(mask_frame, text="White = Active (Process)\nBlack = Keep", font=('Courier', 10))
        mask_info.pack(pady=5)

        # Debug output text area
        debug_frame = ttk.LabelFrame(display_frame, text="Debug Output", padding="5")
        debug_frame.grid(row=1, column=0, columnspan=2, pady=10, sticky=(tk.W, tk.E))

        self.debug_text = tk.Text(debug_frame, height=5, width=80, font=('Courier', 9))
        self.debug_text.pack()

        # Instructions
        self.instructions = ttk.Label(display_frame, text="Click and drag to draw mask. Red = remove inside, Blue = keep inside only")
        self.instructions.grid(row=2, column=0, columnspan=2, pady=5)

        # Progress bar
        self.progress = ttk.Progressbar(self.root, mode='indeterminate')
        self.progress.grid(row=3, column=0, sticky=(tk.W, tk.E), padx=10, pady=5)

        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(2, weight=1)  # Main display is now row 2

        # Bind canvas events
        self.canvas.bind("<Button-1>", self.start_drawing)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", self.stop_drawing)

        # Load config values into fields if they exist
        if self.config:
            self.project_id_var.set(self.config.get('project_id', ''))
            self.gcs_bucket_var.set(self.config.get('gcs_bucket', ''))
            self.region_var.set(self.config.get('region', 'us-central1'))
            self.log_debug("Loaded configuration from config.json")
        else:
            self.log_debug("No config.json found, please configure settings")

    def load_video(self):
        """Load a video file and display first frame"""
        file_path = filedialog.askopenfilename(
            title="Select Video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")]
        )

        if not file_path:
            return

        self.video_path = file_path

        # Load first frame
        cap = cv2.VideoCapture(file_path)
        ret, frame = cap.read()
        cap.release()

        if not ret:
            messagebox.showerror("Error", "Could not read video file")
            return

        # Convert and resize frame for display
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame_rgb.shape[:2]

        # Calculate scaling to fit in canvas
        max_width, max_height = 600, 340
        scale = min(max_width/w, max_height/h)
        new_width = int(w * scale)
        new_height = int(h * scale)

        # Store original frame and display size
        self.first_frame = frame_rgb
        self.display_width = new_width
        self.display_height = new_height
        self.scale_factor = scale

        # Resize for display
        frame_resized = cv2.resize(frame_rgb, (new_width, new_height))

        # Convert to PIL Image and display
        pil_image = Image.fromarray(frame_resized)
        self.photo_image = ImageTk.PhotoImage(pil_image)

        # Clear canvas and display image
        self.canvas.delete("all")
        self.canvas.config(width=new_width, height=new_height)
        self.canvas_image = self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo_image)

        # Create mask image - black background (0) means keep everything by default
        self.mask_image = Image.new('L', (w, h), 0)  # Black = keep, White = active
        self.mask_draw = ImageDraw.Draw(self.mask_image)

        # Update UI
        self.clear_btn.config(state=tk.NORMAL)
        self.process_btn.config(state=tk.NORMAL)
        self.status_label.config(text=f"Loaded: {os.path.basename(file_path)}")

        self.log_debug(f"Video loaded: {file_path}")
        self.log_debug(f"Frame size: {w}x{h}, Display size: {new_width}x{new_height}")

    def start_drawing(self, event):
        """Start drawing mask"""
        if self.first_frame is None:
            return
        self.drawing = True
        self.mask_points = [(event.x, event.y)]

    def draw(self, event):
        """Draw mask on canvas"""
        if not self.drawing or self.first_frame is None:
            return

        # Add point
        self.mask_points.append((event.x, event.y))

        # Draw on canvas
        if len(self.mask_points) > 1:
            color = 'blue' if self.invert_mask.get() else 'red'
            self.canvas.create_line(
                self.mask_points[-2][0], self.mask_points[-2][1],
                self.mask_points[-1][0], self.mask_points[-1][1],
                fill=color, width=3, tags="mask"
            )

    def stop_drawing(self, event):
        """Stop drawing and finalize mask region"""
        if not self.drawing or self.first_frame is None:
            return

        self.drawing = False

        if len(self.mask_points) > 2:
            # Close the polygon
            color = 'blue' if self.invert_mask.get() else 'red'
            self.canvas.create_line(
                self.mask_points[-1][0], self.mask_points[-1][1],
                self.mask_points[0][0], self.mask_points[0][1],
                fill=color, width=3, tags="mask"
            )

            self.update_mask()

            # Update status based on mode and invert setting
            mode = self.inpainting_mode.get()
            if mode == "static":
                if self.invert_mask.get():
                    status_text = "Inverted mask: Will replace everything EXCEPT drawn area"
                else:
                    status_text = "Normal mask: Will replace drawn area with prompt"
            else:  # dynamic
                if self.invert_mask.get():
                    status_text = "Inverted mask: Will remove everything EXCEPT drawn object"
                else:
                    status_text = "Normal mask: Will remove drawn object"

            self.status_label.config(text=status_text)

    def update_mask(self):
        """Update the mask based on current points and invert setting

        For Veo 2 Inpainting masks:
        - White (255) pixels = active area (to remove/replace)
        - Black (0) pixels = inactive area (to keep)
        """
        if self.first_frame is None or len(self.mask_points) < 3:
            return

        h, w = self.first_frame.shape[:2]

        # Scale points back to original size
        original_points = [(int(x/self.scale_factor), int(y/self.scale_factor))
                          for x, y in self.mask_points]

        if self.invert_mask.get():
            # Inverted mode: Process everything EXCEPT what's drawn
            # White everywhere except the drawn area (which is black)
            self.mask_image = Image.new('L', (w, h), 255)  # Start with all white (active)
            self.mask_draw = ImageDraw.Draw(self.mask_image)
            self.mask_draw.polygon(original_points, fill=0)  # Draw black inside (inactive)
            self.log_debug(f"Inverted mask: White background (active), black polygon (inactive) at {original_points[:3]}...")
        else:
            # Normal mode: Process what's inside the drawn area
            # Black everywhere except the drawn area (which is white)
            self.mask_image = Image.new('L', (w, h), 0)  # Start with all black (inactive)
            self.mask_draw = ImageDraw.Draw(self.mask_image)
            self.mask_draw.polygon(original_points, fill=255)  # Draw white inside (active)
            self.log_debug(f"Normal mask: Black background (inactive), white polygon (active) at {original_points[:3]}...")

        # Note: Professional masks often have anti-aliased edges (gray values between 0-255)
        # Our implementation uses hard edges for simplicity, but this works fine for the API

        # Update mask preview
        self.update_mask_preview()

    def update_mask_display(self):
        """Update mask display when invert checkbox is toggled"""
        if len(self.mask_points) > 2:
            self.update_mask()

            # Update visual feedback
            color = 'blue' if self.invert_mask.get() else 'red'

            # Redraw mask with new color
            self.canvas.delete("mask")

            # Redraw all lines
            for i in range(1, len(self.mask_points)):
                self.canvas.create_line(
                    self.mask_points[i-1][0], self.mask_points[i-1][1],
                    self.mask_points[i][0], self.mask_points[i][1],
                    fill=color, width=3, tags="mask"
                )

            # Close the polygon
            if len(self.mask_points) > 2:
                self.canvas.create_line(
                    self.mask_points[-1][0], self.mask_points[-1][1],
                    self.mask_points[0][0], self.mask_points[0][1],
                    fill=color, width=3, tags="mask"
                )

            # Update status based on mode and invert setting
            mode = self.inpainting_mode.get()
            if mode == "static":
                if self.invert_mask.get():
                    status_text = "Inverted: Will replace everything EXCEPT drawn area"
                else:
                    status_text = "Will replace drawn area with prompt"
            else:  # dynamic
                if self.invert_mask.get():
                    status_text = "Inverted: Will remove everything EXCEPT drawn object"
                else:
                    status_text = "Will remove drawn object"

            self.status_label.config(text=status_text)

    def on_mode_change(self):
        """Handle mode change between dynamic and static inpainting"""
        mode = self.inpainting_mode.get()

        if mode == "static":
            # Enable prompt entry for static mode
            self.prompt_entry.config(state=tk.NORMAL)
            self.instructions.config(text="Static mode: Draw mask on area to replace. Enter prompt for new content.")
            self.log_debug("Switched to Static Inpainting mode - mask will be replaced with prompted content")
        else:
            # Disable prompt entry for dynamic mode
            self.prompt_entry.config(state=tk.DISABLED)
            self.instructions.config(text="Dynamic mode: Draw mask on object to remove. Red = remove inside, Blue = keep inside only")
            self.log_debug("Switched to Dynamic Inpainting mode - masked object will be tracked and removed")

    def clear_mask(self):
        """Clear the drawn mask"""
        self.canvas.delete("mask")
        self.mask_points = []

        if self.first_frame is not None:
            h, w = self.first_frame.shape[:2]
            self.mask_image = Image.new('L', (w, h), 0)  # Black = inactive/keep
            self.mask_draw = ImageDraw.Draw(self.mask_image)

        self.status_label.config(text="Mask cleared")

    def upload_to_gcs(self, local_path, gcs_filename):
        """Upload file to GCS"""
        if not self.bucket:
            raise Exception("GCS client not initialized. Please save configuration first.")
        blob = self.bucket.blob(gcs_filename)
        blob.upload_from_filename(local_path)
        return f"gs://{self.gcs_bucket_var.get()}/{gcs_filename}"

    def download_from_gcs(self, gcs_uri, local_path):
        """Download file from GCS"""
        if not self.bucket:
            raise Exception("GCS client not initialized. Please save configuration first.")
        # Extract blob name from gs:// URI
        blob_name = gcs_uri.replace(f"gs://{self.gcs_bucket_var.get()}/", "")
        blob = self.bucket.blob(blob_name)
        blob.download_to_filename(local_path)

    def send_request_to_google_api(self, api_endpoint, data=None):
        """Send request to Google API with authentication"""
        creds, project = google.auth.default()
        auth_req = google.auth.transport.requests.Request()
        creds.refresh(auth_req)
        access_token = creds.token

        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
        }

        response = requests.post(api_endpoint, headers=headers, json=data)
        response.raise_for_status()
        return response.json()

    def process_video_thread(self):
        """Process video in a separate thread"""
        try:
            # Get current mode
            mode = self.inpainting_mode.get()

            # Generate unique filenames
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            video_gcs_name = f"{mode}_inpainting/input_{timestamp}.mp4"
            mask_gcs_name = f"{mode}_inpainting/mask_{timestamp}.png"

            self.status_label.config(text="Uploading video...")
            self.log_debug(f"Starting upload process...")
            self.log_debug(f"Inpainting mode: {mode.upper()}")

            # Upload video to GCS
            video_gcs_uri = self.upload_to_gcs(self.video_path, video_gcs_name)
            self.log_debug(f"Video uploaded to: {video_gcs_uri}")

            # Save and upload mask
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_mask:
                # Ensure mask is saved as grayscale PNG (mode 'L') without alpha
                if self.mask_image.mode != 'L':
                    self.mask_image = self.mask_image.convert('L')
                    self.log_debug(f"Converted mask to grayscale mode 'L'")

                self.mask_image.save(tmp_mask.name, 'PNG')

                # Debug: Save mask locally for verification
                debug_mask_path = os.path.join(os.path.dirname(self.video_path), f"debug_mask_{timestamp}.png")
                self.mask_image.save(debug_mask_path)
                self.log_debug(f"Debug mask saved to: {debug_mask_path}")

                # Check mask values before upload
                mask_array = np.array(self.mask_image)
                unique_values = np.unique(mask_array)
                white_count = np.sum(mask_array == 255)
                black_count = np.sum(mask_array == 0)
                total = mask_array.size

                # Extra validation
                if len(unique_values) > 2:
                    self.log_debug(f"WARNING: Mask has gray values: {unique_values}")

                # Sample some pixels for debugging
                h, w = mask_array.shape
                center_val = mask_array[h//2, w//2]
                corner_val = mask_array[0, 0]

                self.log_debug(f"Mask pixel values: {unique_values}")
                self.log_debug(f"Mask composition: {white_count:,} white/active ({white_count/total*100:.1f}%), {black_count:,} black/keep ({black_count/total*100:.1f}%)")
                self.log_debug(f"Sample pixels - Corner [0,0]: {corner_val}, Center [{h//2},{w//2}]: {center_val}")

                # For dynamic inpainting specifically
                if mode == "dynamic":
                    self.log_debug(f"Dynamic mode: White pixels ({white_count}) indicate object to remove")

                    # Check if mask needs binarization
                    if len(unique_values) > 2:
                        self.log_debug("WARNING: Dynamic mode works best with binary masks (only 0 and 255)")
                        # Consider binarizing: arr = np.where(arr > 127, 255, 0)

                mask_gcs_uri = self.upload_to_gcs(tmp_mask.name, mask_gcs_name)
                self.log_debug(f"Mask uploaded to: {mask_gcs_uri}")
                os.unlink(tmp_mask.name)

            self.status_label.config(text="Processing with Veo 2...")

            # Check config is valid
            if not self.project_id_var.get():
                raise Exception("Project ID not configured. Please save configuration first.")

            # Prepare API request
            video_model = f"https://{self.region_var.get()}-aiplatform.googleapis.com/v1beta1/projects/{self.project_id_var.get()}/locations/{self.region_var.get()}/publishers/google/models/veo-2.0-generate-exp"
            prediction_endpoint = f"{video_model}:predictLongRunning"
            fetch_endpoint = f"{video_model}:fetchPredictOperation"

            # Build request based on mode
            if mode == "static":
                # Static inpainting with prompt
                prompt_text = self.prompt_entry.get().strip()
                if not prompt_text:
                    raise Exception("Prompt is required for static inpainting")

                instance = {
                    "prompt": prompt_text,
                    "mask": {
                        "gcsUri": mask_gcs_uri,
                        "mimeType": "image/png",
                        "maskMode": "INPAINT"  # Static mode
                    },
                    "video": {
                        "gcsUri": video_gcs_uri,
                        "mimeType": "video/mp4"
                    }
                }
                self.log_debug(f"Static mode prompt: {prompt_text}")
            else:
                # Dynamic inpainting (remove object)
                instance = {
                    "prompt": "",  # Empty prompt for dynamic inpainting
                    "mask": {
                        "gcsUri": mask_gcs_uri,
                        "mimeType": "image/png",
                        "maskMode": "INPAINT_DYNAMIC"
                    },
                    "video": {
                        "gcsUri": video_gcs_uri,
                        "mimeType": "video/mp4"
                    }
                }

            # Get sample count from UI
            samples = self.sample_count.get()
            self.log_debug(f"Sample count: {samples}")

            parameters = {
                "storageUri": f"gs://{self.gcs_bucket_var.get()}",
                "aspectRatio": "16:9",
                "sampleCount": samples,
                "durationSeconds": 8
            }

            request = {
                "instances": [instance],
                "parameters": parameters
            }

            # Send request
            self.log_debug(f"Sending request to Veo 2 API...")
            mask_mode = "INPAINT" if mode == "static" else "INPAINT_DYNAMIC"
            self.log_debug(f"Mask mode: {mask_mode}")
            resp = self.send_request_to_google_api(prediction_endpoint, request)
            operation_name = resp.get("name")

            if not operation_name:
                raise Exception("No operation name returned")

            self.log_debug(f"Operation started: {operation_name}")

            # Poll for completion
            self.status_label.config(text="Waiting for processing to complete...")

            for i in range(60):  # Wait up to 10 minutes
                fetch_request = {"operationName": operation_name}
                fetch_resp = self.send_request_to_google_api(fetch_endpoint, fetch_request)

                if "done" in fetch_resp and fetch_resp["done"]:
                    if "error" in fetch_resp:
                        raise Exception(fetch_resp["error"].get("message", "Unknown error"))

                    if "response" in fetch_resp and "videos" in fetch_resp["response"]:
                        videos = fetch_resp["response"]["videos"]
                        num_videos = len(videos)
                        self.log_debug(f"Received {num_videos} video(s)")

                        self.status_label.config(text=f"Downloading {num_videos} result(s)...")

                        # Download all videos
                        for i, video in enumerate(videos):
                            output_gcs_uri = video["gcsUri"]

                            # Create unique filename for each sample
                            if num_videos > 1:
                                output_path = os.path.join(tempfile.gettempdir(), f"output_{timestamp}_sample{i+1}.mp4")
                                self.log_debug(f"Downloading sample {i+1}/{num_videos}: {output_gcs_uri}")
                            else:
                                output_path = os.path.join(tempfile.gettempdir(), f"output_{timestamp}.mp4")

                            self.download_from_gcs(output_gcs_uri, output_path)

                            # Open video with default player
                            if os.path.exists(output_path):
                                os.system(f"open '{output_path}'")  # macOS
                                # For Windows: os.system(f'start "" "{output_path}"')
                                # For Linux: os.system(f'xdg-open "{output_path}"')

                        if num_videos > 1:
                            self.status_label.config(text=f"Processing complete! Generated {num_videos} variations")
                        else:
                            self.status_label.config(text="Processing complete!")
                        break

                time.sleep(10)
            else:
                raise Exception("Processing timeout")

        except Exception as e:
            messagebox.showerror("Error", f"Processing failed: {str(e)}")
            self.status_label.config(text="Processing failed")
        finally:
            self.progress.stop()
            self.process_btn.config(state=tk.NORMAL)

    def process_video(self):
        """Start video processing"""
        if self.video_path is None:
            messagebox.showwarning("Warning", "Please load a video first")
            return

        if len(self.mask_points) < 3:
            messagebox.showwarning("Warning", "Please draw a mask on the area to process")
            return

        # Check if prompt is needed for static mode
        mode = self.inpainting_mode.get()
        if mode == "static" and not self.prompt_entry.get().strip():
            messagebox.showwarning("Warning", "Please enter a prompt for static inpainting")
            return

        # Disable button and start progress
        self.process_btn.config(state=tk.DISABLED)
        self.progress.start()

        # Start processing in separate thread
        thread = threading.Thread(target=self.process_video_thread)
        thread.daemon = True
        thread.start()


def main():
    root = tk.Tk()
    app = VeoDynamicInpaintingApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()