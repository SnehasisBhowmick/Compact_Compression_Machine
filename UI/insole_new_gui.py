import asyncio
import threading
import customtkinter as ctk
import tkinter as tk
from tkinter import messagebox, ttk
from PIL import Image, ImageTk
from bleak import BleakClient
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, binary_fill_holes
import matplotlib.cm as cm
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
import os
import traceback
import matplotlib.gridspec as gridspec
from datetime import datetime
import queue

# Configure appearance
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# Device configurations
BLE_DEVICES = {
    "Left": {"address": "26:45:CE:6C:52:97", "uuid": "19b20001-e8f2-537e-4f6c-d104768a1214"},
    "Right": {"address": "53:CD:C2:56:EF:76", "uuid": "f716a8e8-fa94-4c6a-9f8f-66f536a546f4"}
}

# Sensor coordinates
FSR_COORDINATES = {
    "Left": [
        (163,170), (105,150), (175,280), (150,340),
        (110,350), (135,255), (100,284), (70,313),
        (55,355), (60,480), (125,480), (85,540),
        (125,617), (165,619), (125,658), (165,660)
    ],
    "Right": [
        (333,130), (390,110), (322,260), (365,245),
        (400,264), (430,293), (390,330), (455,335),
        (348,320), (435,460), (375,460), (413,540),
        (305,597), (345,599), (305,638), (345,640)
    ]
}

def load_insole_mask(filename, width, height):
    """Load and process insole mask image"""
    img = Image.open(filename).convert('RGB').resize((width, height), Image.LANCZOS)
    arr = np.array(img)
    outline_mask = (
        (arr[..., 0] > 190) &
        (arr[..., 1] > 190) &
        (arr[..., 2] < 170)
    )
    return binary_fill_holes(outline_mask).astype(np.uint8)

class ProfessionalInsoleGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Insole Pressure Analysis System - Professional Edition")
        self.root.configure(bg="#1a1a1a")
        
        # Center window and set size
        window_width = 1400
        window_height = 900
        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()
        center_x = int(screen_width/2 - window_width/2)
        center_y = int(screen_height/2 - window_height/2)
        self.root.geometry(f'{window_width}x{window_height}+{center_x}+{center_y}')
        
        # Canvas dimensions
        self.canvas_width = 500
        self.canvas_height = 750
        
        # Load mask
        try:
            self.mask = load_insole_mask("insole_pic_gui.png", self.canvas_width, self.canvas_height)
        except:
            messagebox.showerror("Error", "insole_pic_gui.png not found!")
            self.root.destroy()
            return
        
        # User anthropometric data
        self.user_height = 170  # cm (default)
        self.user_weight = 70   # kg (default)
        self.expected_vgrf = None  # Will be calculated
        self.scaling_factor = {"Left": 1.0, "Right": 1.0}
        
        # Data structures
        self.latest_fsr_values = {"Left": [0]*16, "Right": [0]*16}
        self.raw_fsr_values = {"Left": [0]*16, "Right": [0]*16}
        self.fsr_data_records = {"Left": [], "Right": []}
        self.raw_data_records = {"Left": [], "Right": []}
        self.sample_times = {"Left": [], "Right": []}
        self.heatmap_img_id = None
        self.tk_heatmap_img = None
        self.cop_point = {"Left": None, "Right": None}
        
        # BLE thread management
        self.ble_thread = {"Left": None, "Right": None}
        self.stop_event = {"Left": threading.Event(), "Right": threading.Event()}
        self.ble_address = {"Left": None, "Right": None}
        self.characteristic_uuid = {"Left": None, "Right": None}
        self.data_queue = {"Left": queue.Queue(), "Right": queue.Queue()}
        
        # GRF data
        self.grf_y = {"Left": np.zeros(100), "Right": np.zeros(100)}
        self.scaled_grf_y = {"Left": np.zeros(100), "Right": np.zeros(100)}
        
        # Calibration attributes
        self.baseline_max = {"Left": [0]*16, "Right": [0]*16}
        self.is_calibrating = {"Left": False, "Right": False}
        self.calibration_samples = {"Left": [], "Right": []}
        self.calibration_remaining = {"Left": 0, "Right": 0}
        self.calibration_timer_id = {"Left": None, "Right": None}
        self.calibrated = {"Left": False, "Right": False}
        
        # Peak force tracking for auto-calibration
        self.peak_forces = {"Left": [], "Right": []}
        self.peak_force_window = 50
        
        # Status variables
        self.status_var = {"Left": ctk.StringVar(value="⚪ Left - Disconnected"), 
                          "Right": ctk.StringVar(value="⚪ Right - Disconnected")}
        self.connection_status = {"Left": False, "Right": False}
        
        # Build UI
        self._build_ui()
        
        # Calculate expected VGRF based on initial values
        self._calculate_expected_vgrf()
        
        # Set close handler
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        
        # Start GUI update loop
        self.root.after(50, self._update_gui)
        self.root.after(100, self._process_data_queues)

    def _build_ui(self):
        """Build the professional UI"""
        # Main container
        main_container = ctk.CTkFrame(self.root, fg_color="#1a1a1a")
        main_container.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Title bar
        title_frame = ctk.CTkFrame(main_container, height=60, fg_color="#2d2d2d", corner_radius=10)
        title_frame.pack(fill="x", pady=(0, 20))
        
        title_label = ctk.CTkLabel(
            title_frame, 
            text="INSOLE PRESSURE ANALYSIS SYSTEM", 
            font=ctk.CTkFont(family="Helvetica", size=24, weight="bold"),
            text_color="#ffffff"
        )
        title_label.pack(side="left", padx=30, pady=15)
        
        # Status indicator
        self.system_status = ctk.CTkLabel(
            title_frame,
            text="● SYSTEM READY",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#4ade80"
        )
        self.system_status.pack(side="right", padx=30, pady=15)
        
        # Content area with two panels
        content_frame = ctk.CTkFrame(main_container, fg_color="transparent")
        content_frame.pack(fill="both", expand=True)
        
        # Left panel - Visualization (fixed, no scroll needed)
        left_panel = ctk.CTkFrame(content_frame, fg_color="#2d2d2d", corner_radius=15)
        left_panel.pack(side="left", fill="both", expand=True, padx=(0, 10))
        
        # Visualization header
        viz_header = ctk.CTkFrame(left_panel, fg_color="transparent", height=40)
        viz_header.pack(fill="x", padx=20, pady=(15, 10))
        
        ctk.CTkLabel(
            viz_header,
            text="PRESSURE MAP VISUALIZATION",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color="#ffffff"
        ).pack(side="left")
        
        # Canvas frame
        canvas_frame = ctk.CTkFrame(left_panel, fg_color="#1a1a1a", corner_radius=10)
        canvas_frame.pack(fill="both", expand=True, padx=20, pady=(0, 20))
        
        self.tk_canvas = tk.Canvas(
            canvas_frame,
            width=self.canvas_width + 200,
            height=self.canvas_height,
            bg="#0a0a0a",
            highlightthickness=0
        )
        self.tk_canvas.pack(pady=20)
        
        # Load background image
        try:
            img = Image.open("insole_pic_gui.png").resize(
                (self.canvas_width, self.canvas_height), Image.LANCZOS
            )
            self.tk_photo = ImageTk.PhotoImage(img)
            self.bg_img_id = self.tk_canvas.create_image(100, 0, anchor=tk.NW, image=self.tk_photo)
        except Exception as e:
            print(f"Error loading image: {e}")
        
        # Create COP points
        self.cop_point["Left"] = self.tk_canvas.create_oval(
            0, 0, 0, 0, fill="#3b82f6", outline="#ffffff", width=3, tags="cop_left"
        )
        self.cop_point["Right"] = self.tk_canvas.create_oval(
            0, 0, 0, 0, fill="#f97316", outline="#ffffff", width=3, tags="cop_right"
        )
        
        # Right panel - Controls and Data (SCROLLABLE)
        self._create_scrollable_right_panel(content_frame)

    def _create_scrollable_right_panel(self, parent):
        """Create a scrollable right panel"""
        # Create a canvas for scrolling
        self.right_canvas = tk.Canvas(
            parent,
            bg="#2d2d2d",
            highlightthickness=0,
            width=500
        )
        self.right_canvas.pack(side="right", fill="y", padx=(10, 0))
        
        # Add scrollbar
        scrollbar = ttk.Scrollbar(
            parent,
            orient="vertical",
            command=self.right_canvas.yview
        )
        scrollbar.pack(side="right", fill="y")
        
        # Configure canvas
        self.right_canvas.configure(yscrollcommand=scrollbar.set)
        
        # Create frame inside canvas
        self.scrollable_frame = ctk.CTkFrame(
            self.right_canvas,
            fg_color="#2d2d2d",
            corner_radius=15,
            width=480
        )
        
        # Add frame to canvas
        self.canvas_window = self.right_canvas.create_window(
            (0, 0),
            window=self.scrollable_frame,
            anchor="nw",
            width=480
        )
        
        # Configure scrolling
        self.scrollable_frame.bind("<Configure>", self._on_frame_configure)
        self.right_canvas.bind("<Configure>", self._on_canvas_configure)
        
        # Mouse wheel scrolling
        self.bind_mousewheel()
        
        # Add all sections to scrollable frame
        self._add_sections_to_scrollable_frame()

    def _on_frame_configure(self, event):
        """Reset the scroll region to encompass the inner frame"""
        self.right_canvas.configure(scrollregion=self.right_canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        """Adjust the width of the frame when canvas is resized"""
        canvas_width = event.width
        self.right_canvas.itemconfig(self.canvas_window, width=canvas_width)

    def bind_mousewheel(self):
        """Bind mouse wheel for scrolling"""
        def _on_mousewheel(event):
            if event.delta > 0:
                self.right_canvas.yview_scroll(-1, "units")
            else:
                self.right_canvas.yview_scroll(1, "units")
        
        def _bound_to_mousewheel(event):
            self.right_canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        def _unbound_from_mousewheel(event):
            self.right_canvas.unbind_all("<MouseWheel>")
        
        self.right_canvas.bind("<Enter>", _bound_to_mousewheel)
        self.right_canvas.bind("<Leave>", _unbound_from_mousewheel)

    def _add_sections_to_scrollable_frame(self):
        """Add all sections to the scrollable frame"""
        # User Information Section
        self._create_user_info_section(self.scrollable_frame)
        
        # Connection Control Section
        self._create_connection_section(self.scrollable_frame)
        
        # Calibration Section
        self._create_calibration_section(self.scrollable_frame)
        
        # Data Control Section
        self._create_data_control_section(self.scrollable_frame)
        
        # GRF Visualization Section
        self._create_grf_section(self.scrollable_frame)
        
        # Add some bottom padding
        ctk.CTkLabel(
            self.scrollable_frame,
            text="",
            height=20
        ).pack()

    def _create_user_info_section(self, parent):
        """Create user information input section"""
        user_frame = ctk.CTkFrame(parent, fg_color="#404040", corner_radius=12)
        user_frame.pack(fill="x", padx=20, pady=(20, 10))
        
        # Header
        header = ctk.CTkFrame(user_frame, fg_color="transparent")
        header.pack(fill="x", padx=15, pady=(15, 10))
        
        ctk.CTkLabel(
            header,
            text="👤 PATIENT INFORMATION",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#ffffff"
        ).pack(side="left")
        
        # Input fields
        input_frame = ctk.CTkFrame(user_frame, fg_color="transparent")
        input_frame.pack(fill="x", padx=15, pady=5)
        
        # Height input
        height_frame = ctk.CTkFrame(input_frame, fg_color="#333333", corner_radius=8)
        height_frame.pack(fill="x", pady=5)
        
        ctk.CTkLabel(
            height_frame,
            text="Height (cm):",
            font=ctk.CTkFont(size=12),
            text_color="#cccccc"
        ).pack(side="left", padx=10, pady=8)
        
        self.height_var = tk.StringVar(value="170")
        height_entry = ctk.CTkEntry(
            height_frame,
            textvariable=self.height_var,
            width=80,
            placeholder_text="cm"
        )
        height_entry.pack(side="right", padx=10, pady=5)
        
        # Weight input
        weight_frame = ctk.CTkFrame(input_frame, fg_color="#333333", corner_radius=8)
        weight_frame.pack(fill="x", pady=5)
        
        ctk.CTkLabel(
            weight_frame,
            text="Weight (kg):",
            font=ctk.CTkFont(size=12),
            text_color="#cccccc"
        ).pack(side="left", padx=10, pady=8)
        
        self.weight_var = tk.StringVar(value="70")
        weight_entry = ctk.CTkEntry(
            weight_frame,
            textvariable=self.weight_var,
            width=80,
            placeholder_text="kg"
        )
        weight_entry.pack(side="right", padx=10, pady=5)
        
        # Update button
        update_btn = ctk.CTkButton(
            user_frame,
            text="Update & Calculate VGRF",
            height=35,
            fg_color="#8b5cf6",
            hover_color="#7c3aed",
            command=self._update_user_info
        )
        update_btn.pack(pady=(5, 15), padx=15)
        
        # Expected VGRF display
        self.vgrf_display = ctk.CTkLabel(
            user_frame,
            text="Expected VGRF: -- N",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#fbbf24"
        )
        self.vgrf_display.pack(pady=(0, 15))

    def _create_connection_section(self, parent):
        """Create connection control section"""
        conn_frame = ctk.CTkFrame(parent, fg_color="#404040", corner_radius=12)
        conn_frame.pack(fill="x", padx=20, pady=10)
        
        # Header
        header = ctk.CTkFrame(conn_frame, fg_color="transparent")
        header.pack(fill="x", padx=15, pady=(15, 10))
        
        ctk.CTkLabel(
            header,
            text="🔌 CONNECTION CONTROL",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#ffffff"
        ).pack(side="left")
        
        # Device selection
        devices_frame = ctk.CTkFrame(conn_frame, fg_color="transparent")
        devices_frame.pack(fill="x", padx=15, pady=5)
        
        # Left foot controls
        left_frame = ctk.CTkFrame(devices_frame, fg_color="#333333", corner_radius=8)
        left_frame.pack(side="left", fill="x", expand=True, padx=(0, 5))
        
        ctk.CTkLabel(
            left_frame,
            text="LEFT FOOT",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#3b82f6"
        ).pack(pady=(8, 2))
        
        btn_frame1 = ctk.CTkFrame(left_frame, fg_color="transparent")
        btn_frame1.pack(pady=(0, 8))
        
        ctk.CTkButton(
            btn_frame1,
            text="Connect",
            width=80,
            height=32,
            fg_color="#3b82f6",
            hover_color="#2563eb",
            command=lambda: self._start_ble("Left")
        ).pack(side="left", padx=2)
        
        ctk.CTkButton(
            btn_frame1,
            text="Disconnect",
            width=80,
            height=32,
            fg_color="#ef4444",
            hover_color="#dc2626",
            command=lambda: self._stop_ble("Left")
        ).pack(side="left", padx=2)
        
        # Right foot controls
        right_frame = ctk.CTkFrame(devices_frame, fg_color="#333333", corner_radius=8)
        right_frame.pack(side="right", fill="x", expand=True, padx=(5, 0))
        
        ctk.CTkLabel(
            right_frame,
            text="RIGHT FOOT",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#f97316"
        ).pack(pady=(8, 2))
        
        btn_frame2 = ctk.CTkFrame(right_frame, fg_color="transparent")
        btn_frame2.pack(pady=(0, 8))
        
        ctk.CTkButton(
            btn_frame2,
            text="Connect",
            width=80,
            height=32,
            fg_color="#f97316",
            hover_color="#ea580c",
            command=lambda: self._start_ble("Right")
        ).pack(side="left", padx=2)
        
        ctk.CTkButton(
            btn_frame2,
            text="Disconnect",
            width=80,
            height=32,
            fg_color="#ef4444",
            hover_color="#dc2626",
            command=lambda: self._stop_ble("Right")
        ).pack(side="left", padx=2)
        
        # Status displays
        status_frame = ctk.CTkFrame(conn_frame, fg_color="transparent")
        status_frame.pack(fill="x", padx=15, pady=(10, 15))
        
        left_status = ctk.CTkLabel(
            status_frame,
            textvariable=self.status_var["Left"],
            font=ctk.CTkFont(size=11),
            text_color="#cccccc"
        )
        left_status.pack(side="left", padx=5)
        
        right_status = ctk.CTkLabel(
            status_frame,
            textvariable=self.status_var["Right"],
            font=ctk.CTkFont(size=11),
            text_color="#cccccc"
        )
        right_status.pack(side="right", padx=5)

    def _create_calibration_section(self, parent):
        """Create calibration control section"""
        cal_frame = ctk.CTkFrame(parent, fg_color="#404040", corner_radius=12)
        cal_frame.pack(fill="x", padx=20, pady=10)
        
        # Header
        header = ctk.CTkFrame(cal_frame, fg_color="transparent")
        header.pack(fill="x", padx=15, pady=(15, 10))
        
        ctk.CTkLabel(
            header,
            text="⚖️ THRESHOLD CALIBRATION",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#ffffff"
        ).pack(side="left")
        
        # Info label
        info_label = ctk.CTkLabel(
            header,
            text="(Uses max value as threshold)",
            font=ctk.CTkFont(size=10),
            text_color="#888888"
        )
        info_label.pack(side="right")
        
        # Calibration controls
        cal_controls = ctk.CTkFrame(cal_frame, fg_color="transparent")
        cal_controls.pack(fill="x", padx=15, pady=5)
        
        # Left calibration
        left_cal = ctk.CTkFrame(cal_controls, fg_color="#333333", corner_radius=8)
        left_cal.pack(side="left", fill="x", expand=True, padx=(0, 5))
        
        ctk.CTkButton(
            left_cal,
            text="Start 20s Calibration",
            height=35,
            fg_color="#10b981",
            hover_color="#059669",
            command=lambda: self._start_threshold_calibration("Left")
        ).pack(pady=(8, 2), padx=8)
        
        ctk.CTkButton(
            left_cal,
            text="Reset",
            height=30,
            fg_color="#6b7280",
            hover_color="#4b5563",
            command=lambda: self._reset_calibration("Left")
        ).pack(pady=(2, 8), padx=8)
        
        # Right calibration
        right_cal = ctk.CTkFrame(cal_controls, fg_color="#333333", corner_radius=8)
        right_cal.pack(side="right", fill="x", expand=True, padx=(5, 0))
        
        ctk.CTkButton(
            right_cal,
            text="Start 20s Calibration",
            height=35,
            fg_color="#10b981",
            hover_color="#059669",
            command=lambda: self._start_threshold_calibration("Right")
        ).pack(pady=(8, 2), padx=8)
        
        ctk.CTkButton(
            right_cal,
            text="Reset",
            height=30,
            fg_color="#6b7280",
            hover_color="#4b5563",
            command=lambda: self._reset_calibration("Right")
        ).pack(pady=(2, 8), padx=8)
        
        # Auto-scale button
        auto_scale_btn = ctk.CTkButton(
            cal_frame,
            text="Auto-Scale to VGRF",
            height=35,
            fg_color="#f97316",
            hover_color="#ea580c",
            command=self._auto_scale_to_vgrf
        )
        auto_scale_btn.pack(pady=(5, 10), padx=15)
        
        # Calibration progress bars
        progress_frame = ctk.CTkFrame(cal_frame, fg_color="transparent")
        progress_frame.pack(fill="x", padx=15, pady=(10, 15))
        
        self.cal_progress_left = ctk.CTkProgressBar(progress_frame, width=150, height=8)
        self.cal_progress_left.pack(side="left", padx=5)
        self.cal_progress_left.set(0)
        
        self.cal_progress_right = ctk.CTkProgressBar(progress_frame, width=150, height=8)
        self.cal_progress_right.pack(side="right", padx=5)
        self.cal_progress_right.set(0)

    def _create_data_control_section(self, parent):
        """Create data control section"""
        data_frame = ctk.CTkFrame(parent, fg_color="#404040", corner_radius=12)
        data_frame.pack(fill="x", padx=20, pady=10)
        
        # Header
        header = ctk.CTkFrame(data_frame, fg_color="transparent")
        header.pack(fill="x", padx=15, pady=(15, 10))
        
        ctk.CTkLabel(
            header,
            text="📊 DATA MANAGEMENT",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#ffffff"
        ).pack(side="left")
        
        # Action buttons
        btn_grid = ctk.CTkFrame(data_frame, fg_color="transparent")
        btn_grid.pack(fill="x", padx=15, pady=(0, 15))
        
        ctk.CTkButton(
            btn_grid,
            text="Save to CSV",
            height=40,
            fg_color="#8b5cf6",
            hover_color="#7c3aed",
            command=self._save_data
        ).pack(side="left", fill="x", expand=True, padx=2)
        
        ctk.CTkButton(
            btn_grid,
            text="Live Graph",
            height=40,
            fg_color="#8b5cf6",
            hover_color="#7c3aed",
            command=self._open_graph
        ).pack(side="left", fill="x", expand=True, padx=2)
        
        ctk.CTkButton(
            btn_grid,
            text="Sensor Values",
            height=40,
            fg_color="#8b5cf6",
            hover_color="#7c3aed",
            command=self._open_readings_window
        ).pack(side="left", fill="x", expand=True, padx=2)

    def _create_grf_section(self, parent):
        """Create GRF visualization section"""
        grf_frame = ctk.CTkFrame(parent, fg_color="#404040", corner_radius=12)
        grf_frame.pack(fill="x", padx=20, pady=10)
        
        # Header
        header = ctk.CTkFrame(grf_frame, fg_color="transparent")
        header.pack(fill="x", padx=15, pady=(15, 10))
        
        ctk.CTkLabel(
            header,
            text="📈 GROUND REACTION FORCE",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#ffffff"
        ).pack(side="left")
        
        # Scaling factor display
        self.scaling_display = ctk.CTkLabel(
            header,
            text="Scale: 1.00x",
            font=ctk.CTkFont(size=11),
            text_color="#fbbf24"
        )
        self.scaling_display.pack(side="right", padx=10)
        
        # Create matplotlib figure with dark theme
        plt.style.use('dark_background')
        self.grf_fig = plt.Figure(figsize=(5, 5), dpi=100, facecolor='#404040')
        self.grf_fig.subplots_adjust(hspace=0.3)
        
        gs = gridspec.GridSpec(nrows=2, ncols=1, height_ratios=[3, 1], figure=self.grf_fig)
        
        # GRF plot
        self.grf_ax = self.grf_fig.add_subplot(gs[0])
        self.grf_ax.set_title("Total Force (N)", color='white', fontsize=12, pad=10)
        self.grf_ax.set_ylim(0, 2000)
        self.grf_ax.set_xlim(0, 100)
        self.grf_ax.set_facecolor("#333333")
        self.grf_ax.tick_params(colors='white')
        self.grf_ax.spines['bottom'].set_color('white')
        self.grf_ax.spines['top'].set_color('white')
        self.grf_ax.spines['left'].set_color('white')
        self.grf_ax.spines['right'].set_color('white')
        self.grf_ax.grid(True, alpha=0.3)
        
        # Expected VGRF line
        self.expected_vgrf_line = self.grf_ax.axhline(
            y=self.expected_vgrf if self.expected_vgrf else 0,
            color='#fbbf24',
            linestyle='--',
            linewidth=2,
            alpha=0.7,
            label='Expected Peak'
        )
        
        self.grf_x = np.arange(100)
        self.grf_line_left, = self.grf_ax.plot(
            self.grf_x, self.grf_y["Left"], 
            label="Left", color='#3b82f6', linewidth=2
        )
        self.grf_line_right, = self.grf_ax.plot(
            self.grf_x, self.grf_y["Right"], 
            label="Right", color='#f97316', linewidth=2
        )
        self.grf_ax.legend(loc="upper right", fontsize=9, frameon=False)
        
        # Bar plot for current force
        self.bar_ax = self.grf_fig.add_subplot(gs[1])
        self.bar_ax.set_xlim(-0.5, 1.5)
        self.bar_ax.set_ylim(0, 2000)
        self.bar_ax.set_xticks([0, 1])
        self.bar_ax.set_xticklabels(["Left", "Right"], color='white')
        self.bar_ax.set_facecolor("#333333")
        self.bar_ax.tick_params(colors='white')
        self.bar_ax.spines['bottom'].set_color('white')
        self.bar_ax.spines['top'].set_color('white')
        self.bar_ax.spines['left'].set_color('white')
        self.bar_ax.spines['right'].set_color('white')
        self.bar_ax.grid(True, axis='y', alpha=0.3)
        
        self.bar_left = self.bar_ax.bar(0, 0, color='#3b82f6', width=0.6, alpha=0.8)
        self.bar_right = self.bar_ax.bar(1, 0, color='#f97316', width=0.6, alpha=0.8)
        
        # Add value labels
        self.left_value_label = self.bar_ax.text(0, 0, "", ha='center', va='bottom', color='white')
        self.right_value_label = self.bar_ax.text(1, 0, "", ha='center', va='bottom', color='white')
        
        # Embed in tkinter
        self.grf_canvas = FigureCanvasTkAgg(self.grf_fig, master=grf_frame)
        self.grf_canvas.get_tk_widget().pack(fill="both", expand=True, padx=15, pady=(0, 15))

    def _calculate_expected_vgrf(self):
        """Calculate expected Vertical Ground Reaction Force based on anthropometrics"""
        try:
            height = float(self.height_var.get())
            weight = float(self.weight_var.get())
            
            # Store values
            self.user_height = height
            self.user_weight = weight
            
            # Convert weight to Newtons
            weight_force = weight * 9.81
            
            # Walking factor (1.3x body weight for normal walking)
            walking_factor = 1.3
            
            # Height adjustment
            height_factor = 1.0 + (height - 170) / 1000
            
            self.expected_vgrf = (weight_force * walking_factor * height_factor)-250
            
            # Update display
            self.vgrf_display.configure(
                text=f"Expected VGRF: {self.expected_vgrf:.1f} N ({weight_force:.1f} N body weight)"
            )
            
            # Update the expected line in the graph
            if hasattr(self, 'expected_vgrf_line'):
                self.expected_vgrf_line.set_ydata([self.expected_vgrf, self.expected_vgrf])
                self.grf_canvas.draw()
            
            return self.expected_vgrf
            
        except ValueError:
            messagebox.showerror("Error", "Please enter valid height and weight values")
            return None

    def _update_user_info(self):
        """Update user information and recalculate VGRF"""
        self._calculate_expected_vgrf()
        self.status_var["Left"].set(f"🟢 Left: User data updated")
        self.status_var["Right"].set(f"🟢 Right: User data updated")

    def _auto_scale_to_vgrf(self):
        """Automatically scale sensor readings to match expected VGRF"""
        if not self.calibrated["Left"] and not self.calibrated["Right"]:
            messagebox.showwarning("Not Calibrated", "Please calibrate both feet first!")
            return
        
        if self.expected_vgrf is None:
            self._calculate_expected_vgrf()
            if self.expected_vgrf is None:
                return
        
        # Ask user to perform a few steps
        msg = "Please walk naturally for 10 seconds to capture peak forces.\nClick OK when ready."
        messagebox.showinfo("Auto-Scale", msg)
        
        # Reset peak tracking
        self.peak_forces = {"Left": [], "Right": []}
        
        # Schedule peak collection
        self.root.after(10000, self._calculate_scaling_factors)

    def _calculate_scaling_factors(self):
        """Calculate scaling factors from collected peaks"""
        for foot in ["Left", "Right"]:
            if self.peak_forces[foot]:
                # Get the maximum peak force observed
                max_peak = max(self.peak_forces[foot])
                
                if max_peak > 0 and self.expected_vgrf:
                    # Calculate scaling factor to match expected VGRF
                    self.scaling_factor[foot] = self.expected_vgrf / max_peak
                    
                    self.status_var[foot].set(
                        f"🟢 {foot}: Scaled {self.scaling_factor[foot]:.2f}x"
                    )
        
        # Update scaling display
        avg_scale = (self.scaling_factor["Left"] + self.scaling_factor["Right"]) / 2
        self.scaling_display.configure(text=f"Scale: {avg_scale:.2f}x")
        
        messagebox.showinfo("Auto-Scale Complete", 
                          f"Scaling factors calculated:\n"
                          f"Left: {self.scaling_factor['Left']:.2f}x\n"
                          f"Right: {self.scaling_factor['Right']:.2f}x")

    def _start_threshold_calibration(self, foot):
        """Start 20-second threshold calibration"""
        if not self.connection_status[foot]:
            messagebox.showwarning("Not Connected", f"{foot} foot is not connected!")
            return
        
        if self.is_calibrating[foot]:
            return
        
        self.calibration_samples[foot] = []
        self.is_calibrating[foot] = True
        self.calibrated[foot] = False
        self.calibration_remaining[foot] = 20
        
        # Update progress bar
        if foot == "Left":
            self.cal_progress_left.set(0)
        else:
            self.cal_progress_right.set(0)
        
        self.status_var[foot].set(f"🟡 {foot}: Calibrating threshold... 20s")
        
        # Start countdown
        self._update_calibration_countdown(foot)
        
        # Schedule completion
        self.calibration_timer_id[foot] = self.root.after(
            20000, lambda: self._finish_threshold_calibration(foot)
        )

    def _update_calibration_countdown(self, foot):
        """Update calibration countdown"""
        if not self.is_calibrating[foot]:
            return
        
        if self.calibration_remaining[foot] > 0:
            # Update progress bar
            progress = (20 - self.calibration_remaining[foot]) / 20
            if foot == "Left":
                self.cal_progress_left.set(progress)
            else:
                self.cal_progress_right.set(progress)
            
            self.status_var[foot].set(
                f"🟡 {foot}: Calibrating threshold... {self.calibration_remaining[foot]}s"
            )
            self.calibration_remaining[foot] -= 1
            
            # Schedule next update
            self.root.after(1000, lambda: self._update_calibration_countdown(foot))

    def _finish_threshold_calibration(self, foot):
        """Complete threshold calibration using max values"""
        if not self.is_calibrating[foot] or len(self.calibration_samples[foot]) == 0:
            self.is_calibrating[foot] = False
            self.status_var[foot].set(f"🔴 {foot}: Calibration failed")
            return
        
        # Calculate MAX for each sensor
        samples_array = np.array(self.calibration_samples[foot])
        self.baseline_max[foot] = np.max(samples_array, axis=0).tolist()
        
        # Calculate statistics
        mean_baseline = np.mean(samples_array, axis=0)
        
        self.is_calibrating[foot] = False
        self.calibrated[foot] = True
        
        # Update progress bar
        if foot == "Left":
            self.cal_progress_left.set(1)
        else:
            self.cal_progress_right.set(1)
        
        total_max = sum(self.baseline_max[foot])
        
        self.status_var[foot].set(
            f"🟢 {foot}: Threshold set (max: {total_max:.1f})"
        )
        
        # Print detailed calibration info
        print(f"\n{foot} Foot Calibration Complete:")
        print(f"  Sensor | Max Threshold | Mean Value")
        print(f"  -------|---------------|------------")
        for i in range(16):
            print(f"  FSR{i+1:02d}  | {self.baseline_max[foot][i]:11.1f} | {mean_baseline[i]:10.1f}")

    def _reset_calibration(self, foot):
        """Reset calibration for a foot"""
        if self.calibration_timer_id[foot]:
            self.root.after_cancel(self.calibration_timer_id[foot])
            self.calibration_timer_id[foot] = None
        
        self.is_calibrating[foot] = False
        self.calibrated[foot] = False
        self.calibration_samples[foot] = []
        self.baseline_max[foot] = [0]*16
        self.scaling_factor[foot] = 1.0
        
        # Reset progress bar
        if foot == "Left":
            self.cal_progress_left.set(0)
        else:
            self.cal_progress_right.set(0)
        
        if self.connection_status[foot]:
            self.status_var[foot].set(f"🟢 {foot}: Connected")
        else:
            self.status_var[foot].set(f"⚪ {foot}: Disconnected")

    def _apply_threshold_and_scaling(self, values, foot):
        """Apply threshold correction and scaling"""
        if self.is_calibrating[foot]:
            # During calibration, collect samples
            self.calibration_samples[foot].append(values.copy())
            return values
        elif self.calibrated[foot]:
            # Apply threshold
            corrected = []
            for v, threshold in zip(values, self.baseline_max[foot]):
                if v > threshold:
                    # Subtract threshold and apply scaling
                    corrected_val = (v - threshold) * self.scaling_factor[foot]
                else:
                    corrected_val = 0
                corrected.append(corrected_val)
            
            # Track peaks for auto-scaling
            total = sum(corrected)
            self.peak_forces[foot].append(total)
            if len(self.peak_forces[foot]) > self.peak_force_window:
                self.peak_forces[foot].pop(0)
            
            return corrected
        else:
            # No calibration, just scale raw values
            return [v * self.scaling_factor[foot] for v in values]

    def _start_ble(self, foot):
        """Start BLE connection"""
        self.ble_address[foot] = BLE_DEVICES[foot]["address"]
        self.characteristic_uuid[foot] = BLE_DEVICES[foot]["uuid"]
        self.stop_event[foot].clear()
        
        if not self.ble_thread[foot] or not self.ble_thread[foot].is_alive():
            self.ble_thread[foot] = threading.Thread(
                target=self._ble_thread_func, 
                args=(foot,), 
                daemon=True
            )
            self.ble_thread[foot].start()
        
        self.connection_status[foot] = True
        self.status_var[foot].set(f"🟡 {foot}: Connecting...")

    def _stop_ble(self, foot):
        """Stop BLE connection"""
        self.stop_event[foot].set()
        self.connection_status[foot] = False
        self.calibrated[foot] = False
        self._reset_calibration(foot)
        self.status_var[foot].set(f"⚪ {foot}: Disconnected")

    def _ble_thread_func(self, foot):
        """BLE thread function"""
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(self._connect_ble(foot))
        except Exception:
            print(traceback.format_exc())
            self.root.after(0, lambda: self.status_var[foot].set(
                f"🔴 {foot}: Connection error"
            ))

    async def _connect_ble(self, foot):
        """Connect to BLE device"""
        if self.ble_address[foot] and self.characteristic_uuid[foot]:
            try:
                async with BleakClient(self.ble_address[foot]) as client:
                    self.root.after(0, lambda: self.status_var[foot].set(
                        f"🟢 {foot}: Connected"
                    ))
                    
                    await client.start_notify(
                        self.characteristic_uuid[foot], 
                        lambda sender, data: self._notification_handler(foot, data)
                    )
                    
                    while not self.stop_event[foot].is_set():
                        await asyncio.sleep(0.01)
                    
                    await client.stop_notify(self.characteristic_uuid[foot])
                    
            except Exception as e:
                self.root.after(0, lambda: self.status_var[foot].set(
                    f"🔴 {foot}: BLE error"
                ))
                self.connection_status[foot] = False

    def _notification_handler(self, foot, data):
        """Handle BLE notifications"""
        try:
            # Parse data
            raw_split = data.decode("utf-8").strip().split("_")
            values = []
            for v in raw_split:
                try:
                    values.append(float(v))
                except ValueError:
                    return
            
            # Store raw values
            self.raw_fsr_values[foot] = values.copy()
            self.raw_data_records[foot].append(values.copy())
            
            # Apply threshold and scaling
            processed_values = self._apply_threshold_and_scaling(values, foot)
            
            # Queue for main thread
            self.data_queue[foot].put(processed_values)
            
            # Record sample time for rate calculation
            self.sample_times[foot].append(datetime.now().timestamp())
            if len(self.sample_times[foot]) > 100:
                self.sample_times[foot].pop(0)
            
        except Exception as e:
            print(f"Data parse error: {e}")

    def _process_data_queues(self):
        """Process data queues in main thread"""
        for foot in ["Left", "Right"]:
            try:
                while True:
                    values = self.data_queue[foot].get_nowait()
                    self._update_fsr_values(foot, values)
            except queue.Empty:
                pass
        
        self.root.after(100, self._process_data_queues)

    def _update_fsr_values(self, foot, values):
        """Update FSR values"""
        if len(values) == len(FSR_COORDINATES[foot]):
            self.latest_fsr_values[foot] = values
            self.fsr_data_records[foot].append(values)

    def _draw_heatmap(self):
        """Draw pressure heatmap"""
        try:
            heatmap = np.zeros((self.canvas_height, self.canvas_width), dtype=np.float32)
            
            for foot in ["Left", "Right"]:
                for (x, y), val in zip(FSR_COORDINATES[foot], self.latest_fsr_values[foot]):
                    if 0 <= x < self.canvas_width and 0 <= y < self.canvas_height:
                        # Ensure we don't go out of bounds
                        adjusted_x = x + (100 if foot == "Right" else 0)
                        if adjusted_x < self.canvas_width:
                            heatmap[int(y), int(adjusted_x)] = val
            
            # Apply Gaussian blur
            blurred = gaussian_filter(heatmap, sigma=40)
            
            # Normalize
            max_val = blurred.max() if blurred.max() > 0 else 1
            norm = (blurred / max_val) * 255
            norm = norm.astype(np.uint8)
            
            # Apply colormap
            rgba = plt.cm.jet(norm)
            rgb = (rgba[..., :3] * 255).astype(np.uint8)
            
            # Load background
            background = np.array(
                Image.open("insole_pic_gui.png").resize(
                    (self.canvas_width, self.canvas_height), Image.LANCZOS
                )
            )[:, :, :3]
            
            # Apply mask
            mask_expanded = np.repeat(self.mask[..., None], 3, axis=2)
            
            # Create combined image
            combined = np.where(mask_expanded, rgb, background)
            
            # Convert to PhotoImage
            img_out = Image.fromarray(combined.astype(np.uint8))
            comb = ImageTk.PhotoImage(img_out)
            
            # Update canvas
            if self.heatmap_img_id is None:
                self.heatmap_img_id = self.tk_canvas.create_image(
                    100, 0, anchor=tk.NW, image=comb
                )
                self.tk_canvas.tag_lower(self.heatmap_img_id)
            else:
                self.tk_canvas.itemconfig(self.heatmap_img_id, image=comb)
            
            self.tk_heatmap_img = comb
            
        except Exception as e:
            print(f"Heatmap error: {e}")

    def _update_cop_points(self):
        """Update Center of Pressure points"""
        for foot in ["Left", "Right"]:
            vals = self.latest_fsr_values[foot]
            total = sum(vals)
            
            if total > 0 and self.cop_point[foot] is not None:
                # Calculate COP
                x_cop = sum(x * p for (x, y), p in zip(FSR_COORDINATES[foot], vals)) / total
                y_cop = sum(y * p for (x, y), p in zip(FSR_COORDINATES[foot], vals)) / total
                
                # Adjust x for right foot
                if foot == "Right":
                    x_cop = min(x_cop + 100, self.canvas_width - 10)
                
                # Ensure within bounds
                x_cop = max(10, min(x_cop, self.canvas_width - 10))
                y_cop = max(10, min(y_cop, self.canvas_height - 10))
                
                # Update position
                self.tk_canvas.coords(
                    self.cop_point[foot],
                    x_cop - 8, y_cop - 8,
                    x_cop + 8, y_cop + 8
                )
            else:
                self.tk_canvas.coords(self.cop_point[foot], 0, 0, 0, 0)

    def _update_grf_data(self):
        """Update GRF data"""
        for foot in ["Left", "Right"]:
            total = sum(self.latest_fsr_values[foot])
            self.grf_y[foot] = np.roll(self.grf_y[foot], -1)
            self.grf_y[foot][-1] = total
        
        # Update plots
        self.grf_line_left.set_ydata(self.grf_y["Left"])
        self.grf_line_right.set_ydata(self.grf_y["Right"])
        
        # Update bar chart
        left_total = sum(self.latest_fsr_values["Left"])
        right_total = sum(self.latest_fsr_values["Right"])
        
        self.bar_left[0].set_height(left_total)
        self.bar_right[0].set_height(right_total)
        
        # Update value labels
        self.left_value_label.set_position((0, left_total + 20))
        self.left_value_label.set_text(f"{left_total:.0f}")
        self.right_value_label.set_position((1, right_total + 20))
        self.right_value_label.set_text(f"{right_total:.0f}")
        
        self.grf_canvas.draw()

    def _update_sampling_rate(self):
        """Update sampling rate display"""
        rates = []
        for foot in ["Left", "Right"]:
            if len(self.sample_times[foot]) > 1:
                if len(self.sample_times[foot]) >= 10:
                    time_diff = self.sample_times[foot][-1] - self.sample_times[foot][-10]
                    if time_diff > 0:
                        rate = 9 / time_diff
                        rates.append(rate)
        
        if rates:
            avg_rate = np.mean(rates)
            self.sampling_rate_label.configure(text=f"Sampling: {avg_rate:.1f} Hz")

    def _update_gui(self):
        """Main GUI update loop"""
        if not self.root.winfo_exists():
            return
        
        try:
            self._draw_heatmap()
            self._update_cop_points()
            self._update_grf_data()
            self._update_sampling_rate()
            
        except Exception as e:
            print(f"GUI update error: {e}")
        
        self.root.after(50, self._update_gui)

    def _save_data(self):
        """Save data to CSV"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_count = 0
        
        for foot in ["Left", "Right"]:
            if self.fsr_data_records[foot]:
                # Create DataFrame for processed data
                df = pd.DataFrame(
                    self.fsr_data_records[foot],
                    columns=[f"{foot}_FSR{i+1:02d}_scaled" for i in range(16)]
                )
                
                # Add raw data if available
                if len(self.raw_data_records[foot]) == len(self.fsr_data_records[foot]):
                    raw_df = pd.DataFrame(
                        self.raw_data_records[foot],
                        columns=[f"{foot}_FSR{i+1:02d}_raw" for i in range(16)]
                    )
                    df = pd.concat([df, raw_df], axis=1)
                
                # Add user metadata
                df.attrs['height_cm'] = self.user_height
                df.attrs['weight_kg'] = self.user_weight
                df.attrs['expected_vgrf'] = self.expected_vgrf
                df.attrs['scaling_factor'] = self.scaling_factor[foot]
                
                if self.calibrated[foot]:
                    df.attrs['calibrated'] = True
                    df.attrs['baseline_max'] = self.baseline_max[foot]
                
                # Save to file
                filename = f"pressure_data_{foot}_{timestamp}.csv"
                df.to_csv(filename, index=False)
                
                self.status_var[foot].set(f"✅ {foot}: Saved {filename}")
                saved_count += 1
        
        if saved_count == 0:
            messagebox.showinfo("No Data", "No data available to save")
        else:
            messagebox.showinfo("Success", f"Data saved for {saved_count} feet")

    def _open_graph(self):
        """Open live graph window"""
        win = ctk.CTkToplevel(self.root)
        win.title("Live Sensor Data - Multi-channel View")
        win.geometry("1000x600")
        win.configure(fg_color="#1a1a1a")
        
        # Create figure with dark theme
        plt.style.use('dark_background')
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), facecolor='#1a1a1a')
        fig.subplots_adjust(hspace=0.4)
        
        colors = plt.cm.tab20(np.linspace(0, 1, 32))
        lines = []
        
        for idx, (ax, foot) in enumerate(zip(axes, ["Left", "Right"])):
            ax.set_title(f"{foot} Foot - All Sensors (Scaled)", color='white', fontsize=14)
            ax.set_xlim(0, 100)
            ax.set_ylim(0, 500)
            ax.set_facecolor('#333333')
            ax.tick_params(colors='white')
            ax.grid(True, alpha=0.3)
            
            for i in range(16):
                line, = ax.plot([], [], color=colors[idx*16 + i], 
                              label=f"FSR{i+1}", alpha=0.7, linewidth=1.5)
                lines.append(line)
            
            ax.legend(ncol=4, fontsize=8, framealpha=0.3)
        
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=20, pady=20)
        
        def update_plot():
            if not win.winfo_exists():
                return
            
            x_data = np.arange(100)
            
            for i, foot in enumerate(["Left", "Right"]):
                records = self.fsr_data_records[foot][-100:]
                for s in range(16):
                    ys = [row[s] for row in records] if records else [0] * 100
                    ys_padded = np.pad(ys, (100 - len(ys), 0), 'constant')
                    lines[s + 16*i].set_data(x_data, ys_padded)
            
            for ax in axes:
                ax.relim()
                ax.autoscale_view()
            
            canvas.draw()
            win.after(100, update_plot)
        
        update_plot()

    def _open_readings_window(self):
        """Open live sensor readings window"""
        win = ctk.CTkToplevel(self.root)
        win.title("Live Sensor Readings")
        win.geometry("700x500")
        win.configure(fg_color="#1a1a1a")
        
        # Create notebook for tabs
        notebook = ttk.Notebook(win)
        notebook.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Style the notebook
        style = ttk.Style()
        style.theme_use('default')
        style.configure('TNotebook', background='#1a1a1a')
        style.configure('TNotebook.Tab', background='#333333', foreground='white')
        
        label_sets = {"Left": [], "Right": []}
        
        for foot in ["Left", "Right"]:
            # Create tab
            tab = ttk.Frame(notebook)
            notebook.add(tab, text=f"  {foot} Foot  ")
            
            # Create grid for sensors
            main_frame = ctk.CTkFrame(tab, fg_color="#2d2d2d")
            main_frame.pack(fill="both", expand=True, padx=10, pady=10)
            
            # Header
            header = ctk.CTkFrame(main_frame, fg_color="#404040", height=40)
            header.pack(fill="x")
            
            ctk.CTkLabel(
                header,
                text=f"{foot.upper()} FOOT - REAL-TIME SENSOR VALUES",
                font=ctk.CTkFont(size=14, weight="bold")
            ).pack(pady=10)
            
            # Calibration and scaling info
            info_frame = ctk.CTkFrame(header, fg_color="transparent")
            info_frame.pack(side="right", padx=10)
            
            if self.calibrated[foot]:
                cal_info = ctk.CTkLabel(
                    info_frame,
                    text="✓ Calibrated",
                    font=ctk.CTkFont(size=10),
                    text_color="#10b981"
                )
                cal_info.pack(side="left", padx=5)
            
            scale_info = ctk.CTkLabel(
                info_frame,
                text=f"Scale: {self.scaling_factor[foot]:.2f}x",
                font=ctk.CTkFont(size=10),
                text_color="#fbbf24"
            )
            scale_info.pack(side="left", padx=5)
            
            # Sensor grid
            grid_frame = ctk.CTkFrame(main_frame, fg_color="transparent")
            grid_frame.pack(expand=True, fill="both", padx=20, pady=20)
            
            # Create 4x4 grid
            for row in range(4):
                grid_frame.rowconfigure(row, weight=1)
                for col in range(4):
                    grid_frame.columnconfigure(col, weight=1)
                    
                    sensor_num = row * 4 + col
                    
                    # Sensor card
                    card = ctk.CTkFrame(
                        grid_frame,
                        fg_color="#333333",
                        corner_radius=10,
                        border_width=1,
                        border_color="#404040"
                    )
                    card.grid(row=row, column=col, padx=5, pady=5, sticky="nsew")
                    
                    # Sensor label
                    ctk.CTkLabel(
                        card,
                        text=f"FSR {sensor_num + 1:02d}",
                        font=ctk.CTkFont(size=11, weight="bold"),
                        text_color="#888888"
                    ).pack(pady=(10, 0))
                    
                    # Value display
                    value_label = ctk.CTkLabel(
                        card,
                        text="0",
                        font=ctk.CTkFont(size=20, weight="bold"),
                        text_color="#3b82f6" if foot == "Left" else "#f97316"
                    )
                    value_label.pack(expand=True, pady=5)
                    
                    # Unit
                    ctk.CTkLabel(
                        card,
                        text="N",
                        font=ctk.CTkFont(size=9),
                        text_color="#666666"
                    ).pack(pady=(0, 10))
                    
                    label_sets[foot].append(value_label)
        
        # Stats bar
        stats_frame = ctk.CTkFrame(win, fg_color="#2d2d2d", height=40)
        stats_frame.pack(fill="x", padx=20, pady=(0, 20))
        
        self.left_total_label = ctk.CTkLabel(
            stats_frame,
            text="Left Total: 0 N",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#3b82f6"
        )
        self.left_total_label.pack(side="left", padx=20, pady=10)
        
        self.right_total_label = ctk.CTkLabel(
            stats_frame,
            text="Right Total: 0 N",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#f97316"
        )
        self.right_total_label.pack(side="right", padx=20, pady=10)
        
        def update_labels():
            if not win.winfo_exists():
                return
            
            # Update sensor values
            for foot in ["Left", "Right"]:
                for i, label in enumerate(label_sets[foot]):
                    value = self.latest_fsr_values[foot][i]
                    label.configure(text=f"{value:.1f}")
            
            # Update totals
            left_total = sum(self.latest_fsr_values["Left"])
            right_total = sum(self.latest_fsr_values["Right"])
            self.left_total_label.configure(text=f"Left Total: {left_total:.1f} N")
            self.right_total_label.configure(text=f"Right Total: {right_total:.1f} N")
            
            win.after(100, update_labels)
        
        update_labels()

    def on_close(self):
        """Handle window close"""
        for foot in ["Left", "Right"]:
            self.stop_event[foot].set()
            if self.ble_thread[foot] and self.ble_thread[foot].is_alive():
                self.ble_thread[foot].join(timeout=1.0)
        self.root.destroy()

def main():
    root = ctk.CTk()
    app = ProfessionalInsoleGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()