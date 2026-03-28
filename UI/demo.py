import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import serial
import serial.tools.list_ports
import threading
from collections import deque
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from PIL import Image, ImageTk
import random
import time
import matplotlib.pyplot as plt
from scipy import stats

lc_serial = None
ble_serial = None
lc_running = False
ble_running = False
lc_buffer = deque(maxlen=500)
ble_buffer = deque(maxlen=500)

adaptation_enabled = False
adaptation_window = 50
adaptation_rate = 0.05
Q = 1.0
R = 0.001
current_kp = 0.4
current_ki = 0.0
current_kd = 0.0
setpoint_value = 4000.0

calibration_data = []  # Stores raw calibration points (setpoint, fsr, lc)
calibration_setpoints = []
calibration_running = False
calibration_idx = 0
calibration_after_id = None

system_locked = False
test_calibration_snapshot = None

# Test mode variables
test_mode_running = False
test_results = []
test_after_id = None
test_rmse_fig = None
test_rmse_canvas = None
test_current_index = 0
test_total_tests = 0
calibration_coeffs = None

# Safe GUI update helper
def safe_text_insert(text_widget, text):
    """Safely insert text into a widget with existence check"""
    try:
        if text_widget.winfo_exists():
            text_widget.insert(tk.END, text + '\n')
            text_widget.see(tk.END)
    except:
        pass

def list_serial_ports():
    return [port.device for port in serial.tools.list_ports.comports()]

def open_lc_serial(port, baud=9600):
    global lc_serial, lc_running
    try:
        lc_serial = serial.Serial(port, baud, timeout=1)
        lc_running = True
        threading.Thread(target=read_lc_serial, daemon=True).start()
        return True
    except Exception as e:
        messagebox.showerror("Serial Error (LC)", str(e))
        return False

def open_ble_serial(port, baud=115200):
    global ble_serial, ble_running
    try:
        ble_serial = serial.Serial(port, baud, timeout=1)
        ble_running = True
        threading.Thread(target=read_ble_serial, daemon=True).start()
        return True
    except Exception as e:
        messagebox.showerror("Serial Error (BLE)", str(e))
        return False

def close_lc_serial():
    global lc_serial, lc_running
    lc_running = False
    if lc_serial and lc_serial.is_open:
        lc_serial.close()

def close_ble_serial():
    global ble_serial, ble_running
    ble_running = False
    if ble_serial and ble_serial.is_open:
        ble_serial.close()

def read_lc_serial():
    while lc_running and lc_serial and lc_serial.is_open:
        try:
            line = lc_serial.readline().decode(errors='ignore').strip()
            if line:
                root.after(0, lambda l=line: safe_text_insert(output_text1, l))
                
                try:
                    parts = line.split(",")
                    if len(parts) == 2:
                        input_val = float(parts[0])
                        output_val = float(parts[1])
                        lc_buffer.append((input_val, output_val))
                    else:
                        value = float(line)
                        lc_buffer.append((value, 0))
                except ValueError:
                    pass
        except Exception:
            break

def read_ble_serial():
    while ble_running and ble_serial and ble_serial.is_open:
        try:
            line = ble_serial.readline().decode(errors='ignore').strip()
            if line:
                root.after(0, lambda l=line: safe_text_insert(output_text2, l))
                
                try:
                    mode = mode_var.get()
                    if mode == "multi":
                        cleaned_line = line.strip().rstrip('_')
                        values = [float(x) for x in cleaned_line.split("_") if x]
                        
                        # Get sensor number from "S1", "S2", etc.
                        sensor_text = sensor_var.get()
                        if sensor_text.startswith('S') and sensor_text[1:].isdigit():
                            sensor_num = int(sensor_text[1:])
                            selected_idx = sensor_num - 1
                            
                            if 0 <= selected_idx < len(values):
                                sensor_value = values[selected_idx]
                                # Store ALL values, filtering happens later
                                ble_buffer.append(sensor_value)
                            else:
                                print(f"Debug: Index {selected_idx} out of range")
                        else:
                            print(f"Debug: Invalid sensor format: {sensor_text}")
                    else:
                        value = float(line)
                        ble_buffer.append(value)
                except ValueError:
                    pass
                except Exception as e:
                    print(f"Debug error: {e}")
        except Exception:
            break

def send_pid_to_arduino(kp, ki, kd):
    if lc_serial and lc_serial.is_open:
        cmd = f"PID,{kp},{ki},{kd}\n"
        lc_serial.write(cmd.encode())
        root.after(0, lambda: safe_text_insert(output_text1, f"Sent: {cmd}"))

def send_setpoint_to_arduino(sp):
    if lc_serial and lc_serial.is_open:
        cmd = f"SET,{sp}\n"
        lc_serial.write(cmd.encode())
        root.after(0, lambda: safe_text_insert(output_text1, f"Sent: {cmd}"))
        print(f"🔍 Sent setpoint: {sp}")
    else:
        print("DEBUG: Cannot send setpoint - LC not connected")

def send_pid():
    global current_kp, current_ki, current_kd
    if lc_serial and lc_serial.is_open:
        try:
            kp = float(kp_entry.get())
            ki = float(ki_entry.get())
            kd = float(kd_entry.get())
            current_kp, current_ki, current_kd = kp, ki, kd
            send_pid_to_arduino(kp, ki, kd)
        except Exception as e:
            messagebox.showerror("Error", str(e))

def send_setpoint():
    global setpoint_value
    if lc_serial and lc_serial.is_open:
        try:
            setpoint = float(setpoint_entry.get())
            setpoint_value = setpoint
            send_setpoint_to_arduino(setpoint)
        except Exception as e:
            messagebox.showerror("Error", str(e))

def cost_function(errors, controls, Q, R):
    errors = np.array(errors)
    controls = np.array(controls)
    return np.sum(Q * errors**2 + R * controls**2)

def adaptation_loop():
    global current_kp, current_ki, current_kd
    if not adaptation_enabled:
        return
    if len(lc_buffer) >= adaptation_window:
        recent = list(lc_buffer)[-adaptation_window:]
        inputs = [x[0] for x in recent]
        outputs = [x[1] for x in recent]
        errors = [setpoint_value - i for i in inputs]
        cost_now = cost_function(errors, outputs, Q, R)
        test_kp = current_kp + adaptation_rate
        send_pid_to_arduino(test_kp, current_ki, current_kd)
        root.after(adaptation_window * 20, lambda: evaluate_kp(test_kp, cost_now, direction="up"))
    else:
        root.after(1000, adaptation_loop)

def evaluate_kp(test_kp, cost_prev, direction):
    global current_kp, current_ki, current_kd
    if len(lc_buffer) >= adaptation_window:
        recent = list(lc_buffer)[-adaptation_window:]
        inputs = [x[0] for x in recent]
        outputs = [x[1] for x in recent]
        errors = [setpoint_value - i for i in inputs]
        cost_test = cost_function(errors, outputs, Q, R)
        if cost_test < cost_prev:
            current_kp = test_kp
            send_pid_to_arduino(current_kp, current_ki, current_kd)
            root.after(0, lambda: safe_text_insert(output_text1, f"Adapted Kp to {current_kp:.3f}"))
            root.after(1000, adaptation_loop)
        else:
            if direction == "up":
                test_kp = current_kp - adaptation_rate
                send_pid_to_arduino(test_kp, current_ki, current_kd)
                root.after(adaptation_window * 20, lambda: evaluate_kp(test_kp, cost_prev, direction="down"))
            else:
                send_pid_to_arduino(current_kp, current_ki, current_kd)
                root.after(1000, adaptation_loop)
    else:
        root.after(1000, adaptation_loop)

def toggle_adaptation():
    global adaptation_enabled
    adaptation_enabled = not adaptation_enabled

    if adaptation_enabled:
        ki_entry.config(state="disabled")
        adaptation_button.config(text="Stop Adaptation")
        root.after(1000, adaptation_loop)
    else:
        ki_entry.config(state="normal")
        adaptation_button.config(text="Start Adaptation")

def find_active_sensor():
    """Scan all sensors to find which one is giving non-zero readings"""
    root.after(0, lambda: safe_text_insert(output_text2, f"\n{'='*50}"))
    root.after(0, lambda: safe_text_insert(output_text2, f"SCANNING FOR ACTIVE SENSOR"))
    root.after(0, lambda: safe_text_insert(output_text2, f"{'='*50}"))
    
    if len(ble_buffer) < 5:
        root.after(0, lambda: safe_text_insert(output_text2, f"Not enough data in buffer. Please wait..."))
        return
    
    try:
        last_lines = output_text2.get("1.0", tk.END).strip().split('\n')
        sensor_readings = []
        
        for line in reversed(last_lines[-30:]):
            if '_' in line and any(c.isdigit() for c in line):
                cleaned = line.strip().rstrip('_')
                try:
                    values = [float(x) for x in cleaned.split('_') if x]
                    if values:
                        sensor_readings.append(values)
                except:
                    pass
        
        if not sensor_readings:
            root.after(0, lambda: safe_text_insert(output_text2, f"No BLE data found with sensors"))
            return
        
        min_len = min(len(r) for r in sensor_readings)
        avg_readings = np.mean([r[:min_len] for r in sensor_readings], axis=0)
        
        root.after(0, lambda: safe_text_insert(output_text2, f"\nAverage readings for each channel:"))
        active_channels = []
        for i, val in enumerate(avg_readings):
            if i < 16:
                status = "🔴 DEAD" if val < 10 else "🟢 ACTIVE"
                root.after(0, lambda i=i, val=val, status=status: 
                          safe_text_insert(output_text2, f"  Sensor {i+1}: {val:.2f} {status}"))
                if val > 10:
                    active_channels.append((i+1, val))
        
        if active_channels:
            best = max(active_channels, key=lambda x: x[1])
            root.after(0, lambda: safe_text_insert(output_text2, 
                      f"\n✅ MOST ACTIVE: Sensor {best[0]} (value: {best[1]:.2f})"))
            root.after(0, lambda: safe_text_insert(output_text2, 
                      f"   Set your sensor to S{best[0]}"))
        else:
            root.after(0, lambda: safe_text_insert(output_text2, 
                      f"\n⚠ No active sensors found! All values near zero."))
        
        root.after(0, lambda: safe_text_insert(output_text2, f"{'='*50}"))
    except Exception as e:
        root.after(0, lambda: safe_text_insert(output_text2, f"Error scanning: {e}"))

def check_sensor_data():
    """Diagnostic function to check what sensor data is being received"""
    root.after(0, lambda: safe_text_insert(output_text2, f"\n{'='*50}"))
    root.after(0, lambda: safe_text_insert(output_text2, f"SENSOR DIAGNOSTIC"))
    root.after(0, lambda: safe_text_insert(output_text2, f"{'='*50}"))
    
    selected = sensor_var.get()
    sensor_num = int(selected[1:])
    root.after(0, lambda: safe_text_insert(output_text2, f"Selected: {selected} (index {sensor_num-1})"))
    
    root.after(0, lambda: safe_text_insert(output_text2, f"BLE buffer size: {len(ble_buffer)}"))
    if len(ble_buffer) > 0:
        root.after(0, lambda: safe_text_insert(output_text2, f"Last 5 values: {list(ble_buffer)[-5:]}"))
    
    root.after(0, lambda: safe_text_insert(output_text2, f"LC buffer size: {len(lc_buffer)}"))
    if len(lc_buffer) > 0:
        lc_vals = [x[0] for x in list(lc_buffer)[-5:]]
        root.after(0, lambda: safe_text_insert(output_text2, f"Last 5 LC values: {lc_vals}"))
    
    root.after(0, lambda: safe_text_insert(output_text2, f"Calibration Data: {len(calibration_data)} points"))
    root.after(0, lambda: safe_text_insert(output_text2, f"Calibration Curve: {'Yes' if calibration_coeffs else 'No'}"))
    if calibration_coeffs:
        A, B, C = calibration_coeffs
        root.after(0, lambda: safe_text_insert(output_text2, f"  A={A:.2f}, B={B:.2f}, C={C:.2f}"))
    
    root.after(0, lambda: safe_text_insert(output_text2, f"{'='*50}"))

# ==================== CALIBRATION DATA COLLECTION ====================

def collect_data_for_setpoint(hold_time, sp, temp_fsr, temp_lc, elapsed=0):
    global calibration_idx, calibration_running, calibration_after_id

    if not calibration_running:
        return

    if elapsed % 2 == 0:
        print(f"Calibration: Setpoint {sp} - Elapsed {elapsed}/{hold_time}s")
        print(f"  FSR samples: {len(temp_fsr)}, LC samples: {len(temp_lc)}")

    if ble_buffer:
        temp_fsr.append(ble_buffer[-1])

    if lc_buffer:
        temp_lc.append(lc_buffer[-1][0])

    if elapsed < hold_time:
        calibration_after_id = root.after(
            1000,
            lambda: collect_data_for_setpoint(
                hold_time, sp, temp_fsr, temp_lc, elapsed + 1
            )
        )
    else:
        if len(temp_fsr) > 0 and len(temp_lc) > 0:
            median_fsr = np.median(temp_fsr)
            median_lc = np.median(temp_lc)
            
            calibration_data.append((sp, median_fsr, median_lc))
            root.after(0, lambda: safe_text_insert(output_text1,
                f"✓ Setpoint {sp}: FSR={median_fsr:.2f}, LC={median_lc:.2f}"))
            print(f"✓ Setpoint {sp} complete: FSR={median_fsr:.2f}, LC={median_lc:.2f}")
        else:
            root.after(0, lambda: safe_text_insert(output_text1,
                f" Setpoint {sp} skipped: No data collected"))
            print(f" Setpoint {sp} skipped - no data")

        calibration_idx += 1
        run_setpoint_sequence(hold_time)

def start_auto_calibration():
    global calibration_data, calibration_setpoints
    global calibration_running, calibration_idx

    try:
        min_sp = int(min_setpoint_entry.get())
        max_sp = int(max_setpoint_entry.get())
        step = int(step_entry.get())
        hold_time = int(hold_time_entry.get())
    except Exception as e:
        messagebox.showerror("Input Error", f"Invalid calibration input: {e}")
        return

    if min_sp > max_sp or step <= 0 or hold_time <= 0:
        messagebox.showerror("Input Error", "Please enter valid calibration parameters.")
        return

    send_setpoint_to_arduino(0)
    root.after(1000)

    calibration_data.clear()
    calibration_setpoints = list(range(min_sp, max_sp + 1, step))
    calibration_running = True
    calibration_idx = 0

    start_calib_button.config(state=tk.DISABLED)
    stop_calib_button.config(state=tk.NORMAL)

    root.after(0, lambda: safe_text_insert(output_text1, f"\n{'='*50}"))
    root.after(0, lambda: safe_text_insert(output_text1, f"Starting calibration: {len(calibration_setpoints)} points"))
    root.after(0, lambda: safe_text_insert(output_text1, f"Setpoints: {calibration_setpoints}"))
    root.after(0, lambda: safe_text_insert(output_text1, f"Hold time: {hold_time}s per point"))
    root.after(0, lambda: safe_text_insert(output_text1, f"{'='*50}"))

    run_setpoint_sequence(hold_time)

def stop_auto_calibration():
    global calibration_running, calibration_after_id
    
    calibration_running = False
    
    if calibration_after_id is not None:
        root.after_cancel(calibration_after_id)
        calibration_after_id = None
    
    send_setpoint_to_arduino(0)
    
    root.after(0, lambda: safe_text_insert(output_text1, "Auto calibration stopped by user."))
    
    start_calib_button.config(state=tk.NORMAL)
    stop_calib_button.config(state=tk.DISABLED)

def run_setpoint_sequence(hold_time):
    global calibration_idx, calibration_running

    if not calibration_running:
        return

    if calibration_idx >= len(calibration_setpoints):
        calibration_running = False
        root.after(0, lambda: safe_text_insert(output_text1, "\n" + "="*50))
        root.after(0, lambda: safe_text_insert(output_text1, f"Calibration complete! Collected {len(calibration_data)} points"))
        root.after(0, lambda: safe_text_insert(output_text1, "Click 'Plot Calibration' to generate curve"))

        start_calib_button.config(state=tk.NORMAL)
        stop_calib_button.config(state=tk.DISABLED)
        return

    sp = calibration_setpoints[calibration_idx]
    send_setpoint_to_arduino(sp)

    root.after(0, lambda: safe_text_insert(output_text1, f"\n--- Setpoint {calibration_idx+1}/{len(calibration_setpoints)}: {sp} ---"))
    root.after(0, lambda: safe_text_insert(output_text1, f"Collecting data for {hold_time}s..."))

    temp_fsr = []
    temp_lc = []

    collect_data_for_setpoint(hold_time, sp, temp_fsr, temp_lc)


def fit_calibration_curve_from_data():
    """Fit a calibration curve from collected data and update status"""
    global calibration_coeffs
    
    print("\n" + "="*50)
    print("FITTING CALIBRATION CURVE FROM DATA")
    print("="*50)
    
    if len(calibration_data) < 3:
        print(f"Not enough data points! Have {len(calibration_data)}, need at least 3")
        messagebox.showwarning("Insufficient Data", 
                               f"Only {len(calibration_data)} points collected. Need at least 3.")
        return False
    
    print(f"Calibration data points: {len(calibration_data)}")
    for i, (sp, fsr, lc) in enumerate(calibration_data):
        print(f"  {i+1}: Setpoint={sp}, FSR={fsr:.2f}, LC={lc:.2f}")
    
    from scipy.optimize import curve_fit
    
    try:
        setpoints, fsr_vals, lc_vals = zip(*calibration_data)
        
        voltage = np.array(fsr_vals, dtype=float)
        force = np.array(lc_vals, dtype=float)
        
        mask = np.isfinite(voltage) & np.isfinite(force)
        voltage = voltage[mask]
        force = force[mask]
        
        if len(voltage) < 3:
            print("Not enough valid points after filtering!")
            messagebox.showwarning("Invalid Data", "Not enough valid data points after filtering.")
            return False
        
        print(f"After filtering: {len(voltage)} points")
        print(f"Voltage range: {np.min(voltage):.2f} - {np.max(voltage):.2f}")
        print(f"Force range: {np.min(force):.2f} - {np.max(force):.2f}")
        
        def saturation_model(F, A, B, C):
            return (A * F) / (B + F) + C
        
        initial_guess = [np.max(voltage), np.median(force), np.min(voltage) * 0.1]
        bounds = ([0, 0, -2000], [20000, 100000, 2000])
        
        print(f"Initial guess: A={initial_guess[0]:.2f}, B={initial_guess[1]:.2f}, C={initial_guess[2]:.2f}")
        
        params, pcov = curve_fit(saturation_model, force, voltage, 
                                 p0=initial_guess, bounds=bounds, maxfev=5000)
        
        A, B, C = params
        calibration_coeffs = params
        
        voltage_pred = saturation_model(force, A, B, C)
        ss_res = np.sum((voltage - voltage_pred) ** 2)
        ss_tot = np.sum((voltage - np.mean(voltage)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        rmse = np.sqrt(np.mean((voltage - voltage_pred) ** 2))
        
        print(f"\n✅ Calibration successful!")
        print(f"  A = {A:.4f}")
        print(f"  B = {B:.4f}")
        print(f"  C = {C:.4f}")
        print(f"  R² = {r2:.6f}")
        print(f"  RMSE = {rmse:.4f}")
        print("="*50)
        
        update_cal_status()
        
        root.after(0, lambda: safe_text_insert(output_text1, f"\n{'='*50}"))
        root.after(0, lambda: safe_text_insert(output_text1, f"CALIBRATION CURVE GENERATED"))
        root.after(0, lambda: safe_text_insert(output_text1, f"Model: V = ({A:.2f}*F)/({B:.2f}+F) + {C:.2f}"))
        root.after(0, lambda: safe_text_insert(output_text1, f"R² = {r2:.4f}, RMSE = {rmse:.4f}"))
        root.after(0, lambda: safe_text_insert(output_text1, f"{'='*50}"))
        
        return True
        
    except Exception as e:
        print(f"\n❌ Calibration failed: {e}")
        import traceback
        traceback.print_exc()
        root.after(0, lambda: safe_text_insert(output_text1, f"Calibration failed: {e}"))
        messagebox.showerror("Calibration Failed", str(e))
        return False

def plot_calibration_curve():
    """Plot the calibration curve from collected data"""
    if len(calibration_data) < 3:
        messagebox.showwarning("Insufficient Data", 
                               f"Only {len(calibration_data)} points collected. Need at least 3.")
        return

    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.optimize import curve_fit

    if not fit_calibration_curve_from_data():
        return

    setpoints, fsr_vals, lc_vals = zip(*calibration_data)
    
    voltage = np.array(fsr_vals, dtype=float)
    force = np.array(lc_vals, dtype=float)
    
    A, B, C = calibration_coeffs
    
    def saturation_model(F, A, B, C):
        return (A * F) / (B + F) + C
    
    voltage_pred = saturation_model(force, A, B, C)
    ss_res = np.sum((voltage - voltage_pred) ** 2)
    ss_tot = np.sum((voltage - np.mean(voltage)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    rmse = np.sqrt(np.mean((voltage - voltage_pred) ** 2))

    f_range = np.linspace(force.min(), force.max(), 600)
    v_fit = saturation_model(f_range, A, B, C)

    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.scatter(force, voltage, s=80, c='blue', alpha=0.7, edgecolor='black', label='Calibration Points')
    plt.plot(f_range, v_fit, 'r-', linewidth=2.5, label='Fitted Curve')
    plt.xlabel("Force (Load Cell Units)", fontsize=12)
    plt.ylabel("FSR Voltage", fontsize=12)
    plt.title(f"Calibration Curve", fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    
    textstr = f'V = ({A:.2f}·F)/({B:.2f}+F) + {C:.2f}\nR² = {r2:.4f}\nRMSE = {rmse:.3f}'
    plt.text(0.05, 0.95, textstr, transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.subplot(1, 2, 2)
    residuals = voltage - voltage_pred
    plt.scatter(force, residuals, s=60, c='purple', alpha=0.7, edgecolor='black')
    plt.axhline(y=0, color='red', linestyle='--', linewidth=1.5)
    plt.xlabel("Force (Load Cell Units)", fontsize=12)
    plt.ylabel("Residual", fontsize=12)
    plt.title(f"Residuals (σ={np.std(residuals):.3f})", fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def safe_after_cancel(after_id):
    """Safely cancel an after callback if it exists"""
    if after_id is not None:
        try:
            root.after_cancel(after_id)
        except:
            pass
    return None

def update_cal_status():
    """Update the calibration status label based on current coefficients"""
    if calibration_coeffs is not None:
        A, B, C = calibration_coeffs
        cal_status_label.config(
            text=f"✓ Calibration Active: A={A:.2f}, B={B:.2f}, C={C:.2f}",
            foreground="green"
        )
    else:
        cal_status_label.config(
            text=f"✗ No Calibration Curve (Data: {len(calibration_data)} points)", 
            foreground="red"
        )

def clear_calibration_data():
    """Clear all calibration data and coefficients"""
    global calibration_data, calibration_coeffs
    calibration_data.clear()
    calibration_coeffs = None
    update_cal_status()
    root.after(0, lambda: safe_text_insert(output_text1, "Calibration data cleared."))

# ==================== REFERENCE FUNCTIONS ====================

def refresh_ports():
    ports = list_serial_ports()
    lc_port_combo['values'] = ports
    ble_port_combo['values'] = ports
    if ports:
        lc_port_combo.current(0)
        ble_port_combo.current(0)

def connect_lc():
    port = lc_port_combo.get()
    if open_lc_serial(port):
        connect_button1.config(state=tk.DISABLED)
        disconnect_button1.config(state=tk.NORMAL)
        status_label1.config(text="Connected", fg="green")

def disconnect_lc():
    close_lc_serial()
    connect_button1.config(state=tk.NORMAL)
    disconnect_button1.config(state=tk.DISABLED)
    status_label1.config(text="Disconnected", fg="red")

def connect_ble():
    port = ble_port_combo.get()
    if open_ble_serial(port):
        connect_button2.config(state=tk.DISABLED)
        disconnect_button2.config(state=tk.NORMAL)
        status_label2.config(text="Connected", fg="green")

def disconnect_ble():
    close_ble_serial()
    connect_button2.config(state=tk.NORMAL)
    disconnect_button2.config(state=tk.DISABLED)
    status_label2.config(text="Disconnected", fg="red")

def save_data():
    if not lc_buffer or not ble_buffer:
        messagebox.showinfo("No Data", "No data to save!")
        return
    filepath = filedialog.asksaveasfilename(defaultextension=".csv")
    if filepath:
        with open(filepath, "w") as f:
            f.write("LC_Input,FSR\n")
            n = min(len(lc_buffer), len(ble_buffer))
            for i in range(n):
                inp, outp = lc_buffer[-n + i]
                fsr = ble_buffer[-n + i]
                f.write(f"{inp},{fsr}\n")
        messagebox.showinfo("Saved", f"Data saved to {filepath}")

def save_calibration_data():
    """Save calibration data to CSV file"""
    if not calibration_data:
        messagebox.showinfo("No Data", "No calibration data to save!")
        return
    
    filepath = filedialog.asksaveasfilename(defaultextension=".csv", 
                                            filetypes=[("CSV files", "*.csv")])
    if filepath:
        with open(filepath, "w") as f:
            f.write("Setpoint,FSR,Load_Cell\n")
            for sp, fsr, lc in calibration_data:
                f.write(f"{sp},{fsr:.4f},{lc:.4f}\n")
            
            if calibration_coeffs:
                A, B, C = calibration_coeffs
                f.write(f"\n# Calibration Curve: V = ({A:.4f}*F)/({B:.4f}+F) + {C:.4f}\n")
        
        messagebox.showinfo("Saved", f"Calibration data saved to {filepath}")

def plot_data():
    import matplotlib.pyplot as plt
    if not lc_buffer or not ble_buffer:
        messagebox.showinfo("No Data", "No data to plot!")
        return
    n = min(len(lc_buffer), len(ble_buffer))
    inputs = [lc_buffer[-n + i][0] for i in range(n)]
    outputs = [lc_buffer[-n + i][1] for i in range(n)]
    fsr_vals = [ble_buffer[-n + i] for i in range(n)]
    plt.figure(figsize=(10, 6))
    plt.plot(inputs, label='LC Input', linewidth=1.5)
    plt.plot(outputs, label='LC Output', linewidth=1.5)
    plt.plot(fsr_vals, label=f'FSR {sensor_var.get() if mode_var.get()=="multi" else "Single"}', linewidth=1.5)
    plt.legend()
    plt.title("Real-time Data")
    plt.xlabel("Sample")
    plt.ylabel("Value")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def calculate_settling_sse(setpoint, lc_buffer, tol=0.03, sample_rate=120):
    if not lc_buffer:
        return None, None

    outputs = [x[0] for x in lc_buffer]
    lower_bound = setpoint * (1 - tol)
    upper_bound = setpoint * (1 + tol)

    settling_sample = None
    for i in range(len(outputs)):
        if all(lower_bound <= val <= upper_bound for val in outputs[i:]):
            settling_sample = i
            break

    if settling_sample is None:
        settling_sample = len(outputs)

    settling_time = (settling_sample / sample_rate)
    steady_state_error = setpoint - outputs[-1]

    if settling_time == 0 and len(outputs) > 0:
        settling_time = (1 / sample_rate)

    return settling_time, steady_state_error

def sensor_selected(event=None):
    global ble_buffer
    ble_buffer.clear()
    selected = sensor_var.get()
    root.after(0, lambda: safe_text_insert(output_text2, f"\n{'='*40}"))
    root.after(0, lambda: safe_text_insert(output_text2, f"Switched to {selected}"))
    root.after(0, lambda: safe_text_insert(output_text2, f"Waiting for sensor {selected[1:]} data..."))
    root.after(0, lambda: safe_text_insert(output_text2, f"{'='*40}"))

def mode_changed():
    mode = mode_var.get()
    if mode == "multi":
        sensor_combo.pack(side=tk.LEFT, padx=10)
    else:
        sensor_combo.pack_forget()
    ble_buffer.clear()

# ==================== TEST MODE FUNCTIONS ====================

def predict_force_from_fsr(fsr_value, coeffs=None):
    """Predict force using calibration coefficients (uses snapshot during test)"""
    if coeffs is None:
        coeffs = calibration_coeffs
    if coeffs is None:
        return None
    
    A, B, C = coeffs
    
    try:
        if fsr_value - C >= A:
            return float('inf')
        force = B * (fsr_value - C) / (A - (fsr_value - C))
        return force
    except:
        return None
def freeze_system_for_test():
    """Freeze all non-test system activities"""
    global system_locked, adaptation_enabled, test_calibration_snapshot
    
    print("🔒 FREEZING SYSTEM FOR TEST MODE")
    system_locked = True
    
    if adaptation_enabled:
        adaptation_enabled = False
        adaptation_button.config(text="Start Adaptation")
        ki_entry.config(state="normal")
    
    setpoint_button.config(state=tk.DISABLED)
    pid_button.config(state=tk.DISABLED)
    adaptation_button.config(state=tk.DISABLED)
    start_calib_button.config(state=tk.DISABLED)
    stop_calib_button.config(state=tk.DISABLED)
    plot_calib_button.config(state=tk.DISABLED)
    clear_calib_button.config(state=tk.DISABLED)
    
    # Disable test mode controls (except stop)
    min_test_load_entry.config(state=tk.DISABLED)
    max_test_load_entry.config(state=tk.DISABLED)
    num_tests_entry.config(state=tk.DISABLED)
    test_duration_entry.config(state=tk.DISABLED)
    start_test_button.config(state=tk.DISABLED)
    
    test_calibration_snapshot = np.array(calibration_coeffs, dtype=float) if calibration_coeffs is not None else None
    print(f"🔒 Calibration snapshot taken: {test_calibration_snapshot}")

def unfreeze_system_after_test():
    """Restore system after test completion"""
    global system_locked, test_calibration_snapshot
    
    print("🔓 UNFREEZING SYSTEM")
    system_locked = False
    test_calibration_snapshot = None
    
    # Re-enable all control buttons
    setpoint_button.config(state=tk.NORMAL)
    pid_button.config(state=tk.NORMAL)
    adaptation_button.config(state=tk.NORMAL)
    start_calib_button.config(state=tk.NORMAL)
    plot_calib_button.config(state=tk.NORMAL)
    clear_calib_button.config(state=tk.NORMAL)
    
    # Re-enable test mode controls
    min_test_load_entry.config(state=tk.NORMAL)
    max_test_load_entry.config(state=tk.NORMAL)
    num_tests_entry.config(state=tk.NORMAL)
    test_duration_entry.config(state=tk.NORMAL)
    
    # Note: stop button state will be set by caller

# Safe wrapper to catch and report exceptions
def safe_run_next(next_test, min_load, max_load, num_tests, test_duration):
    """Safe wrapper to catch and report exceptions"""
    try:
        print(f"🔒 Safe wrapper calling test {next_test + 1}/{num_tests}")
        run_test_sequence(next_test, min_load, max_load, num_tests, test_duration)
    except Exception as e:
        print(f"🔥 CRASH in test sequence: {e}")
        import traceback
        traceback.print_exc()
        root.after(0, lambda: safe_text_insert(output_text1, f"❌ Test crashed: {e}"))
        unfreeze_system_after_test()
        stop_test_mode()

def save_test_results():
    """Save test results to CSV file"""
    if not test_results:
        messagebox.showinfo("No Data", "No test results to save!")
        return
    
    filepath = filedialog.asksaveasfilename(defaultextension=".csv", 
                                            filetypes=[("CSV files", "*.csv")])
    if filepath:
        with open(filepath, "w") as f:
            f.write("Test_Number,Target_Load,Measured_LC,Measured_FSR,Predicted_Force,Error\n")
            for result in test_results:
                f.write(f"{result['test_idx']},{result['target_load']:.4f},"
                       f"{result['measured_lc']:.4f},{result['measured_fsr']:.4f},"
                       f"{result['predicted_force']:.4f},{result['error']:.4f}\n")
            
            errors = [r['error'] for r in test_results]
            rmse = np.sqrt(np.mean(np.array(errors) ** 2))
            mean_error = np.mean(errors)
            std_error = np.std(errors)
            
            f.write(f"\nSTATISTICS\n")
            f.write(f"RMSE,{rmse:.6f}\n")
            f.write(f"Mean Error,{mean_error:.6f}\n")
            f.write(f"Std Deviation,{std_error:.6f}\n")
            f.write(f"Number of Tests,{len(test_results)}\n")
        
        messagebox.showinfo("Saved", f"Test results saved to {filepath}")

def start_test_mode():
    global test_mode_running, test_results, test_after_id
    
    print("\n" + "="*60)
    print("🔍 TEST MODE STARTING")
    print("="*60)
    
    # Check serial connections
    if not lc_serial or not lc_serial.is_open:
        messagebox.showerror("Connection Error", "Load Cell not connected!")
        return
    
    if not ble_serial or not ble_serial.is_open:
        messagebox.showerror("Connection Error", "BLE not connected!")
        return
    
    # Check if we have calibration
    has_calibration = calibration_coeffs is not None
    
    if not has_calibration:
        response = messagebox.askyesno("No Calibration", 
                                       "No calibration curve found. Continue without calibration?\n"
                                       "RMSE will be calculated using Load Cell readings.")
        if not response:
            return
    
    try:
        min_load = float(min_test_load_entry.get())
        max_load = float(max_test_load_entry.get())
        num_tests = int(num_tests_entry.get())
        test_duration = int(test_duration_entry.get())
        
        print(f"🔍 DEBUG - Parameter types:")
        print(f"  min_load: {min_load} (type: {type(min_load)})")
        print(f"  max_load: {max_load} (type: {type(max_load)})")
        print(f"  num_tests: {num_tests} (type: {type(num_tests)})")
        print(f"  test_duration: {test_duration} (type: {type(test_duration)})")
        
    except Exception as e:
        print(f"❌ Input parsing error: {e}")
        messagebox.showerror("Input Error", f"Invalid test input: {e}")
        return
    
    if min_load >= max_load or num_tests <= 0 or test_duration <= 0:
        messagebox.showerror("Input Error", "Please enter valid test parameters.")
        return
    
    print("🔧 Sending neutral reset (SET 0)")
    send_setpoint_to_arduino(0)
    
    global test_after_id
    test_after_id = safe_after_cancel(test_after_id)
    
    test_results.clear()
    test_mode_running = True
    
    freeze_system_for_test()
    
    # Update button states (stop button should be enabled)
    stop_test_button.config(state=tk.NORMAL)
    
    # Show start message
    root.after(0, lambda: safe_text_insert(output_text1, f"\n{'='*50}"))
    root.after(0, lambda: safe_text_insert(output_text1, f"TEST MODE STARTED"))
    root.after(0, lambda: safe_text_insert(output_text1, f"Range: {min_load:.1f}-{max_load:.1f}, Tests: {num_tests}"))
    root.after(0, lambda: safe_text_insert(output_text1, f"Duration per test: {test_duration}s"))
    root.after(0, lambda: safe_text_insert(output_text1, f"Starting in 2 seconds..."))
    if has_calibration:
        root.after(0, lambda: safe_text_insert(output_text1, f"Using calibration curve (frozen)"))
    root.after(0, lambda: safe_text_insert(output_text1, f"{'='*50}"))
    
    # Start first test after delay
    test_after_id = root.after(2000, lambda: run_test_sequence(0, min_load, max_load, num_tests, test_duration))

def run_test_sequence(test_idx, min_load, max_load, num_tests, test_duration):
    global test_mode_running, test_after_id, test_results
    
    print(f"\n🔍 run_test_sequence() called with test_idx={test_idx}")
    print(f"🔍 test_mode_running={test_mode_running}")
    print(f"🔍 Buffer status - BLE: {len(ble_buffer)} samples, LC: {len(lc_buffer)} samples")
    
    if not test_mode_running:
        print("🔍 Test mode not running, exiting")
        return
    
    if test_idx >= num_tests:
        print("🔍 All tests complete!")
        print(f"🔍 Collected {len(test_results)} valid test results")
        test_mode_running = False
        
        # UNFREEZE THE SYSTEM
        plot_test_curve_with_rmse()
        unfreeze_system_after_test()
        
        start_test_button.config(state=tk.NORMAL)
        stop_test_button.config(state=tk.DISABLED)
        
        root.after(0, lambda: safe_text_insert(output_text1, f"\n{'='*50}"))
        root.after(0, lambda: safe_text_insert(output_text1, f"TEST MODE COMPLETE"))
        root.after(0, lambda: safe_text_insert(output_text1, f"{'='*50}"))
        return
    
    # Generate random load
    random_load = random.uniform(min_load, max_load)
    
    print(f"🔍 Test {test_idx + 1}/{num_tests}: Load={random_load:.2f}")
    
    root.after(0, lambda: safe_text_insert(output_text1, f"\n--- Test {test_idx + 1}/{num_tests} ---"))
    root.after(0, lambda: safe_text_insert(output_text1, f"Target load: {random_load:.2f}"))
    
    # Reset to zero first
    root.after(0, lambda: safe_text_insert(output_text1, f"Resetting to zero..."))
    send_setpoint_to_arduino(0)
    
    test_after_id = root.after(
        2000, 
        lambda: set_test_target(test_idx, random_load, min_load, max_load, num_tests, test_duration)
    )

def set_test_target(test_idx, target_load, min_load, max_load, num_tests, test_duration):
    ble_buffer.clear()
    lc_buffer.clear()
    global test_mode_running, test_after_id
    
    if not test_mode_running:
        return
    
    print(f"🔍 Setting target to {target_load:.2f}")
    root.after(0, lambda: safe_text_insert(output_text1, f"Setting target to {target_load:.2f}..."))
    
    send_setpoint_to_arduino(target_load)
    
    temp_fsr = []
    temp_lc = []
    
    # ===== ADD SAFE CANCELLATION =====
    test_after_id = safe_after_cancel(test_after_id)
    # ================================
    
    test_after_id = root.after(
        5000, 
        lambda: collect_test_data(
            test_idx, target_load, temp_fsr, temp_lc, 
            test_duration, 0, min_load, max_load, 
            num_tests, test_duration
        )
    )

def collect_test_data(test_idx, target_load, temp_fsr, temp_lc, 
                      total_duration, elapsed, min_load, max_load, 
                      num_tests, test_duration):
    global test_mode_running, test_after_id, test_results

    # Cancel any pending callback first
    test_after_id = safe_after_cancel(test_after_id)

    print(f"\n🔍 COLLECT CALL - test={test_idx+1}, elapsed={elapsed}/{total_duration}")

    if not test_mode_running:
        print("🔍 Test mode not running, exiting collect")
        return

    # ---- Collect current readings ----
    if ble_buffer:
        temp_fsr.append(ble_buffer[-1])

    if lc_buffer:
        temp_lc.append(lc_buffer[-1][0])

    # ---- Continue collecting ----
    if elapsed < total_duration:
        test_after_id = root.after(
            1000,
            lambda: collect_test_data(
                test_idx, target_load, temp_fsr, temp_lc,
                total_duration, elapsed + 1, min_load, max_load,
                num_tests, test_duration
            )
        )
        return

    # ================= FINALIZE TEST =================
    print(f"\n🔍 COLLECTION COMPLETE for test {test_idx + 1}")
    print(f"  FSR samples: {len(temp_fsr)}")
    print(f"  LC samples: {len(temp_lc)}")

    if len(temp_fsr) < 3 or len(temp_lc) < 3:
        root.after(0, lambda: safe_text_insert(
            output_text1,
            f"⚠ Test {test_idx + 1} failed: Insufficient data"
        ))
    else:
        # ---- Use last 70% samples for stability ----
        stable_count = max(1, int(len(temp_fsr) * 0.7))
        median_fsr = np.median(temp_fsr[-stable_count:])
        median_lc  = np.median(temp_lc[-stable_count:])

        print(f"  Medians → FSR: {median_fsr:.2f}, LC: {median_lc:.2f}")

        # ---- Predict force ----
        if test_calibration_snapshot is not None:
            predicted_force = predict_force_from_fsr(
                median_fsr,
                coeffs=test_calibration_snapshot
            )

            if predicted_force is None or predicted_force == float('inf'):
                predicted_force = median_lc
        else:
            predicted_force = median_lc

        # ✅ CORRECT ERROR CALCULATION
        error = predicted_force - median_lc

        print(f"  Predicted: {predicted_force:.2f}")
        print(f"  Error (vs LC): {error:.2f}")

        # ---- Store results ----
        test_results.append({
            'test_idx': test_idx + 1,
            'target_load': target_load,   # keep for reference only
            'measured_lc': median_lc,
            'measured_fsr': median_fsr,
            'predicted_force': predicted_force,
            'error': error
        })

        root.after(0, lambda: safe_text_insert(
            output_text1,
            f"✓ Test {test_idx + 1} complete | Error (vs LC): {error:.2f}"
        ))

    # ---- Schedule next test ----
    next_test = test_idx + 1
    test_after_id = root.after(
        500,
        lambda: run_test_sequence(
            next_test, min_load, max_load,
            num_tests, test_duration
        )
    )
def stop_test_mode():
    global test_mode_running, test_after_id
    
    print("🔍 STOP TEST MODE called")
    
    test_mode_running = False
    
    if test_after_id is not None:
        print(f"🔍 Cancelling after_id={test_after_id}")
        root.after_cancel(test_after_id)
        test_after_id = None
    
    # Send zero to stop motor
    send_setpoint_to_arduino(0)
    
    # UNFREEZE THE SYSTEM
    unfreeze_system_after_test()
    
    root.after(0, lambda: safe_text_insert(output_text1, f"\n{'='*50}"))
    root.after(0, lambda: safe_text_insert(output_text1, f"TEST MODE STOPPED BY USER"))
    root.after(0, lambda: safe_text_insert(output_text1, f"{'='*50}"))
    
    start_test_button.config(state=tk.NORMAL)
    stop_test_button.config(state=tk.DISABLED)

def plot_test_curve_with_rmse():
    global test_results, test_rmse_fig, test_rmse_canvas, test_calibration_snapshot

    print(f"\n🔍 PLOTTING TEST RESULTS: {len(test_results)} points")

    if not test_results:
        messagebox.showinfo("No Data", "No test data available to plot!")
        return

    # Debug print
    for i, result in enumerate(test_results):
        print(
            f"  Result {i+1}: "
            f"Test={result['test_idx']}, "
            f"Target={result['target_load']:.2f}, "
            f"LC={result['measured_lc']:.2f}, "
            f"Pred={result['predicted_force']:.2f}, "
            f"Err={result['error']:.2f}"
        )

    # ----- Statistics -----
    errors = np.array([r['error'] for r in test_results], dtype=float)

    if len(errors) == 0:
        messagebox.showinfo("No Data", "No valid error values.")
        return

    rmse = np.sqrt(np.mean(errors ** 2))
    mean_error = np.mean(errors)
    std_error = np.std(errors)
    max_error = np.max(np.abs(errors))

    print(f"🔍 RMSE={rmse:.4f}, Mean={mean_error:.4f}, Std={std_error:.4f}")

    # Clear previous plot
    for widget in test_plot_frame.winfo_children():
        widget.destroy()

    test_rmse_fig = Figure(figsize=(10, 5), dpi=100)

    # ================= LEFT PLOT =================
    ax1 = test_rmse_fig.add_subplot(121)

    target_loads = np.array([r['target_load'] for r in test_results], dtype=float)

    # Use frozen calibration snapshot
    if test_calibration_snapshot is not None:
        predicted = np.array([r['predicted_force'] for r in test_results], dtype=float)
        ylabel = "Predicted Force"
        title_mode = "Predicted"
    else:
        predicted = np.array([r['measured_lc'] for r in test_results], dtype=float)
        ylabel = "Measured LC"
        title_mode = "Measured"

    ax1.scatter(
        target_loads,
        predicted,
        s=50,
        alpha=0.8,
        edgecolor='black',
        label='Test Points'
    )

    min_val = min(np.min(target_loads), np.min(predicted))
    max_val = max(np.max(target_loads), np.max(predicted))

    # Prevent identical axis crash
    if min_val == max_val:
        max_val += 1

    ax1.plot(
        [min_val, max_val],
        [min_val, max_val],
        linestyle='--',
        linewidth=2,
        label='Ideal (1:1)'
    )

    ax1.set_xlabel("Target Load")
    ax1.set_ylabel(ylabel)
    ax1.set_title(f"Target vs {title_mode} (RMSE={rmse:.3f})")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # ================= RIGHT PLOT =================
    ax2 = test_rmse_fig.add_subplot(122)

    test_indices = [r['test_idx'] for r in test_results]
    colors = ['green' if e >= 0 else 'red' for e in errors]

    ax2.bar(
        test_indices,
        errors,
        color=colors,
        alpha=0.7,
        edgecolor='black',
        linewidth=1
    )

    ax2.axhline(0, linestyle='-', linewidth=1)
    ax2.axhline(rmse, linestyle='--', linewidth=2, label=f'RMSE: ±{rmse:.3f}')
    ax2.axhline(-rmse, linestyle='--', linewidth=2)
    ax2.axhline(mean_error, linestyle=':', linewidth=2, label=f'Mean: {mean_error:.3f}')

    ax2.set_xlabel("Test Number")
    ax2.set_ylabel("Error")
    ax2.set_title(f"Error Distribution (σ={std_error:.3f})")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    stats_text = (
        f"RMSE: {rmse:.4f}\n"
        f"Mean: {mean_error:.4f}\n"
        f"Std: {std_error:.4f}\n"
        f"Max|Err|: {max_error:.4f}"
    )

    ax2.text(
        0.02,
        0.98,
        stats_text,
        transform=ax2.transAxes,
        fontsize=8,
        verticalalignment='top',
        bbox=dict(boxstyle='round', alpha=0.5)
    )

    test_rmse_fig.tight_layout()

    test_rmse_canvas = FigureCanvasTkAgg(test_rmse_fig, master=test_plot_frame)
    test_rmse_canvas.draw()
    test_rmse_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    print("🔍 Plot displayed successfully")

# ==================== Clean Shutdown Handler ====================
def on_closing():
    """Handle window closing gracefully"""
    print("Shutting down...")
    
    global lc_running, ble_running, adaptation_enabled
    global test_mode_running, calibration_running
    
    lc_running = False
    ble_running = False
    adaptation_enabled = False
    test_mode_running = False
    calibration_running = False
    
    try:
        for after_id in root.tk.call('after', 'info'):
            root.after_cancel(after_id)
    except:
        pass
    
    if lc_serial and lc_serial.is_open:
        lc_serial.close()
    if ble_serial and ble_serial.is_open:
        ble_serial.close()
    
    time.sleep(0.5)
    root.destroy()

# ==================== GUI Setup ====================

root = tk.Tk()
root.title("Load Cell & BLE FSR Calibration and Test GUI")
root.geometry("1400x900")

root.protocol("WM_DELETE_WINDOW", on_closing)

root.grid_rowconfigure(0, weight=0)
root.grid_rowconfigure(1, weight=1)
root.grid_columnconfigure(0, weight=1)

# Logo Frame
logo_frame = ttk.Frame(root)
logo_frame.grid(row=0, column=0, sticky="ew", padx=10, pady=5)

try:
    logo1 = Image.open("iitlogo.png").resize((60, 60))
    logo2 = Image.open("excelsior.jpg").resize((60, 60))
    logo1_img = ImageTk.PhotoImage(logo1)
    logo2_img = ImageTk.PhotoImage(logo2)
    
    logo1_label = tk.Label(logo_frame, image=logo1_img)
    logo1_label.pack(side=tk.LEFT, padx=5)
    
    title_label = tk.Label(
        logo_frame,
        text="UTM FOR SMART INSOLE CALIBRATION & TESTING",
        font=("Arial", 16, "bold")
    )
    title_label.pack(side=tk.LEFT, expand=True)
    
    logo2_label = tk.Label(logo_frame, image=logo2_img)
    logo2_label.pack(side=tk.RIGHT, padx=5)
except Exception:
    ttk.Label(logo_frame, text="UTM FOR SMART INSOLE CALIBRATION & TESTING", 
              font=("Arial", 16, "bold")).pack(expand=True)

# Main container using PanedWindow
main_paned = ttk.PanedWindow(root, orient=tk.HORIZONTAL)
main_paned.grid(row=1, column=0, sticky="nsew", padx=10, pady=5)

# ==================== LEFT PANEL ====================
left_frame = ttk.Frame(main_paned, relief=tk.GROOVE, padding=8)
main_paned.add(left_frame, weight=1)

left_canvas = tk.Canvas(left_frame, highlightthickness=0)
left_scrollbar = ttk.Scrollbar(left_frame, orient=tk.VERTICAL, command=left_canvas.yview)
left_scrollable = ttk.Frame(left_canvas)

left_scrollable.bind(
    "<Configure>",
    lambda e: left_canvas.configure(scrollregion=left_canvas.bbox("all"))
)

left_canvas.create_window((0, 0), window=left_scrollable, anchor="nw")
left_canvas.configure(yscrollcommand=left_scrollbar.set)

left_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
left_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

# Connection Frame
conn_frame = ttk.LabelFrame(left_scrollable, text="Serial Connections", padding=8)
conn_frame.pack(fill=tk.X, pady=(0,8))

# LC Row
lc_row = ttk.Frame(conn_frame)
lc_row.pack(fill=tk.X, pady=2)
ttk.Label(lc_row, text="LC:", font=('Arial', 9, 'bold')).pack(side=tk.LEFT, padx=2)
lc_port_combo = ttk.Combobox(lc_row, width=10)
lc_port_combo.pack(side=tk.LEFT, padx=2)
refresh_button1 = ttk.Button(lc_row, text="↻", width=3, command=refresh_ports)
refresh_button1.pack(side=tk.LEFT, padx=2)
connect_button1 = ttk.Button(lc_row, text="Connect", width=8, command=connect_lc)
connect_button1.pack(side=tk.LEFT, padx=2)
disconnect_button1 = ttk.Button(lc_row, text="Disc", width=6, command=disconnect_lc, state=tk.DISABLED)
disconnect_button1.pack(side=tk.LEFT, padx=2)
status_label1 = tk.Label(lc_row, text="●", fg="red", font=('Arial', 12))
status_label1.pack(side=tk.LEFT, padx=2)

# BLE Row
ble_row = ttk.Frame(conn_frame)
ble_row.pack(fill=tk.X, pady=2)
ttk.Label(ble_row, text="BLE:", font=('Arial', 9, 'bold')).pack(side=tk.LEFT, padx=2)
ble_port_combo = ttk.Combobox(ble_row, width=10)
ble_port_combo.pack(side=tk.LEFT, padx=2)
refresh_button2 = ttk.Button(ble_row, text="↻", width=3, command=refresh_ports)
refresh_button2.pack(side=tk.LEFT, padx=2)
connect_button2 = ttk.Button(ble_row, text="Connect", width=8, command=connect_ble)
connect_button2.pack(side=tk.LEFT, padx=2)
disconnect_button2 = ttk.Button(ble_row, text="Disc", width=6, command=disconnect_ble, state=tk.DISABLED)
disconnect_button2.pack(side=tk.LEFT, padx=2)
status_label2 = tk.Label(ble_row, text="●", fg="red", font=('Arial', 12))
status_label2.pack(side=tk.LEFT, padx=2)

# Mode Frame
mode_frame = ttk.LabelFrame(left_scrollable, text="Mode & Sensor", padding=8)
mode_frame.pack(fill=tk.X, pady=(0,8))

mode_var = tk.StringVar(value="multi")
mode_row = ttk.Frame(mode_frame)
mode_row.pack(fill=tk.X)
ttk.Radiobutton(mode_row, text="Multi", variable=mode_var, value="multi", command=mode_changed).pack(side=tk.LEFT, padx=5)
ttk.Radiobutton(mode_row, text="Single", variable=mode_var, value="single", command=mode_changed).pack(side=tk.LEFT, padx=5)

sensor_var = tk.StringVar(value="S1")
sensor_combo = ttk.Combobox(mode_row, textvariable=sensor_var, 
                            values=[f"S{i+1}" for i in range(16)], width=6, state="readonly")
sensor_combo.pack(side=tk.LEFT, padx=10)
sensor_combo.bind("<<ComboboxSelected>>", sensor_selected)

# PID Control Frame
pid_frame = ttk.LabelFrame(left_scrollable, text="PID Control", padding=8)
pid_frame.pack(fill=tk.X, pady=(0,8))

pid_row = ttk.Frame(pid_frame)
pid_row.pack(fill=tk.X)

ttk.Label(pid_row, text="Kp:").pack(side=tk.LEFT, padx=2)
kp_entry = ttk.Entry(pid_row, width=6)
kp_entry.insert(0, "0.4")
kp_entry.pack(side=tk.LEFT, padx=2)

ttk.Label(pid_row, text="Ki:").pack(side=tk.LEFT, padx=2)
ki_entry = ttk.Entry(pid_row, width=6)
ki_entry.insert(0, "0")
ki_entry.pack(side=tk.LEFT, padx=2)

ttk.Label(pid_row, text="Kd:").pack(side=tk.LEFT, padx=2)
kd_entry = ttk.Entry(pid_row, width=6)
kd_entry.insert(0, "0")
kd_entry.pack(side=tk.LEFT, padx=2)

pid_button = ttk.Button(pid_row, text="Send PID", width=8, command=send_pid)
pid_button.pack(side=tk.LEFT, padx=5)

# Setpoint Frame
sp_frame = ttk.LabelFrame(left_scrollable, text="Setpoint Control", padding=8)
sp_frame.pack(fill=tk.X, pady=(0,8))

sp_row = ttk.Frame(sp_frame)
sp_row.pack(fill=tk.X)

ttk.Label(sp_row, text="Setpoint:").pack(side=tk.LEFT, padx=2)
setpoint_entry = ttk.Entry(sp_row, width=8)
setpoint_entry.insert(0, "4000")
setpoint_entry.pack(side=tk.LEFT, padx=2)
setpoint_button = ttk.Button(sp_row, text="Send", width=6, command=send_setpoint)
setpoint_button.pack(side=tk.LEFT, padx=2)
adaptation_button = ttk.Button(sp_row, text="Adapt", width=8, command=toggle_adaptation)
adaptation_button.pack(side=tk.LEFT, padx=5)

# Calibration Status
cal_status_frame = ttk.LabelFrame(left_scrollable, text="Calibration Status", padding=8)
cal_status_frame.pack(fill=tk.X, pady=(0,8))

cal_status_label = tk.Label(cal_status_frame, text="✗ No Calibration Data", fg="red")
cal_status_label.pack()
cal_data_label = tk.Label(cal_status_frame, text="Points: 0", fg="black")
cal_data_label.pack()

# Calibration Settings
cal_frame = ttk.LabelFrame(left_scrollable, text="Auto Calibration", padding=8)
cal_frame.pack(fill=tk.X, pady=(0,8))

cal_row1 = ttk.Frame(cal_frame)
cal_row1.pack(fill=tk.X, pady=2)

ttk.Label(cal_row1, text="Min:").pack(side=tk.LEFT, padx=2)
min_setpoint_entry = ttk.Entry(cal_row1, width=6)
min_setpoint_entry.insert(0, "1000")
min_setpoint_entry.pack(side=tk.LEFT, padx=2)

ttk.Label(cal_row1, text="Max:").pack(side=tk.LEFT, padx=2)
max_setpoint_entry = ttk.Entry(cal_row1, width=6)
max_setpoint_entry.insert(0, "5000")
max_setpoint_entry.pack(side=tk.LEFT, padx=2)

ttk.Label(cal_row1, text="Step:").pack(side=tk.LEFT, padx=2)
step_entry = ttk.Entry(cal_row1, width=5)
step_entry.insert(0, "1000")
step_entry.pack(side=tk.LEFT, padx=2)

cal_row2 = ttk.Frame(cal_frame)
cal_row2.pack(fill=tk.X, pady=2)

ttk.Label(cal_row2, text="Hold (s):").pack(side=tk.LEFT, padx=2)
hold_time_entry = ttk.Entry(cal_row2, width=5)
hold_time_entry.insert(0, "50")
hold_time_entry.pack(side=tk.LEFT, padx=2)

start_calib_button = ttk.Button(cal_row2, text="Start", width=6, command=start_auto_calibration)
start_calib_button.pack(side=tk.LEFT, padx=2)

stop_calib_button = ttk.Button(cal_row2, text="Stop", width=6, command=stop_auto_calibration, state=tk.DISABLED)
stop_calib_button.pack(side=tk.LEFT, padx=2)

plot_calib_button = ttk.Button(cal_row2, text="Plot Curve", width=8, command=plot_calibration_curve)
plot_calib_button.pack(side=tk.LEFT, padx=2)

clear_calib_button = ttk.Button(cal_row2, text="Clear", width=6, command=clear_calibration_data)
clear_calib_button.pack(side=tk.LEFT, padx=2)

# Test Mode Settings
test_frame = ttk.LabelFrame(left_scrollable, text="Test Mode", padding=8)
test_frame.pack(fill=tk.X, pady=(0,8))

test_row1 = ttk.Frame(test_frame)
test_row1.pack(fill=tk.X, pady=2)

ttk.Label(test_row1, text="Min Load:").pack(side=tk.LEFT, padx=2)
min_test_load_entry = ttk.Entry(test_row1, width=6)
min_test_load_entry.insert(0, "2000")
min_test_load_entry.pack(side=tk.LEFT, padx=2)

ttk.Label(test_row1, text="Max Load:").pack(side=tk.LEFT, padx=2)
max_test_load_entry = ttk.Entry(test_row1, width=6)
max_test_load_entry.insert(0, "6000")
max_test_load_entry.pack(side=tk.LEFT, padx=2)

test_row2 = ttk.Frame(test_frame)
test_row2.pack(fill=tk.X, pady=2)

ttk.Label(test_row2, text="Tests:").pack(side=tk.LEFT, padx=2)
num_tests_entry = ttk.Entry(test_row2, width=5)
num_tests_entry.insert(0, "10")
num_tests_entry.pack(side=tk.LEFT, padx=2)

ttk.Label(test_row2, text="Dur (s):").pack(side=tk.LEFT, padx=2)
test_duration_entry = ttk.Entry(test_row2, width=5)
test_duration_entry.insert(0, "15")
test_duration_entry.pack(side=tk.LEFT, padx=2)

test_row3 = ttk.Frame(test_frame)
test_row3.pack(fill=tk.X, pady=5)

start_test_button = ttk.Button(test_row3, text="▶ Start", width=8, command=start_test_mode)
start_test_button.pack(side=tk.LEFT, padx=2)

stop_test_button = ttk.Button(test_row3, text="⏹ Stop", width=8, command=stop_test_mode, state=tk.DISABLED)
stop_test_button.pack(side=tk.LEFT, padx=2)

# FIXED: Changed from command=test_results to command=save_test_results
save_test_button = ttk.Button(test_row3, text="Save", width=8, command=save_test_results)
save_test_button.pack(side=tk.LEFT, padx=2)

# Action Buttons
action_frame = ttk.LabelFrame(left_scrollable, text="Actions", padding=8)
action_frame.pack(fill=tk.X, pady=(0,8))

action_row = ttk.Frame(action_frame)
action_row.pack(fill=tk.X)

ttk.Button(action_row, text="Save Data", width=10, command=save_data).pack(side=tk.LEFT, padx=2)
ttk.Button(action_row, text="Plot Data", width=10, command=plot_data).pack(side=tk.LEFT, padx=2)
ttk.Button(action_row, text="Analyze", width=10, 
          command=lambda: messagebox.showinfo("Settling", 
              f"Settling time: {calculate_settling_sse(setpoint_value, lc_buffer)[0]:.2f} s\n"
              f"SSE: {calculate_settling_sse(setpoint_value, lc_buffer)[1]:.2f}")).pack(side=tk.LEFT, padx=2)
ttk.Button(action_row, text="Check Sensor", width=10, command=check_sensor_data).pack(side=tk.LEFT, padx=2)
ttk.Button(action_row, text="Find Active", width=10, command=find_active_sensor).pack(side=tk.LEFT, padx=2)
ttk.Button(action_row, text="Save Cal", width=8, command=save_calibration_data).pack(side=tk.LEFT, padx=2)

# Text outputs
output_frame = ttk.LabelFrame(left_scrollable, text="Console Output", padding=8)
output_frame.pack(fill=tk.BOTH, expand=True, pady=(0,0))

output_text1 = tk.Text(output_frame, height=8, font=('Courier', 9))
output_text1.pack(fill=tk.BOTH, expand=True)

output_text2 = tk.Text(output_frame, height=4, font=('Courier', 9))
output_text2.pack(fill=tk.X, pady=(5,0))

# ==================== RIGHT PANEL ====================
right_frame = ttk.Frame(main_paned, relief=tk.GROOVE, padding=8)
main_paned.add(right_frame, weight=2)

right_paned = ttk.PanedWindow(right_frame, orient=tk.VERTICAL)
right_paned.pack(fill=tk.BOTH, expand=True)

# Live Plot Frame
live_plot_frame = ttk.LabelFrame(right_paned, text="Live Data Plot", padding=5)
right_paned.add(live_plot_frame, weight=1)

fig = Figure(figsize=(10, 4), dpi=100)
ax1 = fig.add_subplot(121)
ax2 = fig.add_subplot(122)

line1, = ax1.plot([], [], label='LC Input', color='blue', linewidth=1.5)
line2, = ax1.plot([], [], label='LC Output', color='green', linewidth=1.5)
ax1.legend(fontsize=8)
ax1.set_title("Load Cell", fontsize=10)
ax1.set_xlabel("Sample", fontsize=8)
ax1.set_ylabel("Value", fontsize=8)
ax1.grid(True, alpha=0.3)

line3, = ax2.plot([], [], label='FSR', color='red', linewidth=1.5)
ax2.legend(fontsize=8)
ax2.set_title("FSR Sensor", fontsize=10)
ax2.set_xlabel("Sample", fontsize=8)
ax2.set_ylabel("Value", fontsize=8)
ax2.grid(True, alpha=0.3)

fig.tight_layout()

canvas = FigureCanvasTkAgg(fig, master=live_plot_frame)
canvas.draw()
canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

# Test Results Frame
test_plot_frame = ttk.LabelFrame(right_paned, text="Test Results (RMSE Analysis)", padding=5)
right_paned.add(test_plot_frame, weight=1)

test_rmse_fig = Figure(figsize=(10, 4), dpi=100)
ax = test_rmse_fig.add_subplot(111)
ax.text(0.5, 0.5, 'Run Test Mode to display RMSE results', 
        ha='center', va='center', transform=ax.transAxes, fontsize=12)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')

test_rmse_canvas = FigureCanvasTkAgg(test_rmse_fig, master=test_plot_frame)
test_rmse_canvas.draw()
test_rmse_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

# ==================== Update Functions ====================
def update_plot():
    global system_locked

    try:
        if not root.winfo_exists():
            return

        # Always reschedule first (fail-safe scheduling)
        root.after(500, update_plot)

        # Skip redraw during test mode
        if system_locked:
            return

        # -------- LOAD CELL PLOT --------
        if len(lc_buffer) > 1:
            inputs = [x[0] for x in lc_buffer]
            outputs = [x[1] for x in lc_buffer]

            line1.set_data(range(len(inputs)), inputs)
            line2.set_data(range(len(outputs)), outputs)

            ax1.relim()
            ax1.autoscale_view()

        # -------- FSR PLOT --------
        if len(ble_buffer) > 1:
            fsr_vals = list(ble_buffer)

            line3.set_data(range(len(fsr_vals)), fsr_vals)

            ax2.relim()
            ax2.autoscale_view()

        # -------- SAFE DRAW --------
        canvas.draw_idle()   # better than draw() for Tk responsiveness

        # -------- STATUS UPDATE --------
        if cal_data_label.winfo_exists():
            cal_data_label.config(text=f"Points: {len(calibration_data)}")

    except Exception as e:
        print("⚠ update_plot error:", e)
# Start updates
update_plot()
mode_changed()
refresh_ports()
update_cal_status()

root.mainloop()