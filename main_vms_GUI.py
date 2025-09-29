#import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import threading
import time
from pyzbar import pyzbar
import insightface
from ultralytics import YOLO
from paddleocr import PaddleOCR
from difflib import SequenceMatcher
#import matplotlib.pyplot as plt
import json
from PIL import Image, ImageTk
from supabase import create_client
from datetime import datetime, timezone

import ttkbootstrap as ttk
from ttkbootstrap.constants import *

import requests

# --- CONFIG ---
SUPABASE_URL = ""
SUPABASE_KEY = ""

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

SIMILARITY_THRESHOLD = 0.40
YOLO_MODEL_PATH = "best.pt"

OCR = PaddleOCR(use_angle_cls=True, lang='en')
FACE_MODEL = insightface.app.FaceAnalysis(name='buffalo_l')
FACE_MODEL.prepare(ctx_id=0)
YOLO_MODEL = YOLO(YOLO_MODEL_PATH)



def correct_text(text):
    corrections = {'I': '1', 'L': '1', 'Z': '2', 'S': '5', 'O': '0', 'B': '8', 'Q': '0'}
    return ''.join([corrections.get(c, c) for c in text.upper().strip().replace(" ", "")])


def match_score(a, b, t=0.85):
    return SequenceMatcher(None, a, b).ratio() > t


def get_reference_embedding(REFERENCE_FACE):
    ref_img = cv2.imread(REFERENCE_FACE)
    ref_faces = FACE_MODEL.get(ref_img)
    if not ref_faces:
        return None
    largest = max(ref_faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
    return largest.embedding


# --- MAIN APP ---
class VisitorApp(ttk.Window):
    def __init__(self):
        super().__init__(themename="cosmo")
        self.title("Visitor Validation System")
        self.geometry("1920x1080")
        self.focus_force()
        self.cap = None
        self.ref_emb = None
        self.qr_verified = False
        self.face_verified = False
        self.plate_verified = False
        self.visitor_id = None
        self.container = ttk.Frame(self)
        self.container.pack(fill="both", expand=True)
        self.container.grid_rowconfigure(0, weight=1)
        self.container.grid_columnconfigure(0, weight=1)


        self.frames = {}
        for F in (QRPage, FacePage, PlatePage):
            page = F(parent=self.container, controller=self)
            self.frames[F.__name__] = page
            page.grid(row=0, column=0, sticky="nsew")

        self.show_frame("QRPage")
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def show_frame(self, name):
        frame = self.frames[name]
        frame.tkraise()
        if hasattr(frame, 'on_show'):
            frame.on_show()

    def start_camera(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Camera not available")
            self.cap = None
            return
        self.update_stream()

    def update_stream(self):
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = ImageTk.PhotoImage(Image.fromarray(rgb))
                for f in self.frames.values():
                    if hasattr(f, "video_label") and f.winfo_ismapped():
                        f.video_label.imgtk = img
                        f.video_label.configure(image=img)
            self.after(15, self.update_stream)
    
    def reset_for_new_visitor(self):
        self.qr_verified = False
        self.face_verified = False
        self.plate_verified = False
        self.visitor_id = None
        self.REFERENCE_FACE_IMAGE = None
        self.KNOWN_PLATE = None
        self.ref_emb = None
        self.status1 = None
        self.status = None
        qr_page = self.frames["QRPage"]
        qr_page.status.config(text="Show QR to camera")
        qr_page.status1.config(text="")

        face_page = self.frames["FacePage"]
        face_page.status.config(text="Align face with camera")
        face_page.ref_label.config(image="", text="")

        plate_page = self.frames["PlatePage"]
        plate_page.status.config(text="Scan vehicle number plate")


        # Clear any video frame references if needed
        for frame in self.frames.values():
            if hasattr(frame, "video_label"):
                frame.video_label.config(image="")

        self.show_frame("QRPage")

    def on_close(self):
        if self.cap:
            self.cap.release()
        self.destroy()


# --- QR PAGE ---
class QRPage(ttk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent)
        self.controller = controller

        ttk.Label(self, text="Step 1: Scan QR Code", font=("Helvetica", 18)).pack(pady=20)
        self.video_label = ttk.Label(self)
        self.video_label.pack(pady=10)

        self.status = ttk.Label(self, text="Show QR to camera", font=("Helvetica", 14))
        self.status.pack(pady=10)
        
        self.status1 = ttk.Label(self, text="", font=("Helvetica", 14))
        self.status1.pack(pady=10)

        self.button = ttk.Button(self, text="Next", state="disabled", command=lambda: controller.show_frame("FacePage"))
        self.button.pack(pady=20)

    def on_show(self):
        self.status.config(text="Scanning QR...")
        self.button.config(state="disabled")
        if not self.controller.cap:
            self.controller.start_camera()
        threading.Thread(target=self.qr_loop, daemon=True).start()
    

    def qr_loop(self):
        while not self.controller.qr_verified:
            ret, frame = self.controller.cap.read()
            if not ret:
                continue
            codes = pyzbar.decode(frame)
            for code in codes:
                data = code.data.decode()
                # print("QR DATA:-" +data)
                visitor_data = json.loads(data)
                visitor_id = visitor_data.get("id")
                visitor_name = visitor_data.get("name")
                checkout_url = visitor_data.get("checkoutUrl")
                
                to_date_str = visitor_data.get("to_date")  # e.g. "2025-08-05"
                if to_date_str:
                    try:
                        to_date = datetime.strptime(to_date_str, "%Y-%m-%d").date()
                        today = datetime.now(timezone.utc).date()
                        if to_date < today:
                            self.status.config(text=f"❌ Visit expired on {to_date.strftime('%Y-%m-%d')}")
                            self.status1.config(text="⛔ QR is no longer valid.")
                            messagebox.showerror("Error","❌ QR is no longer valid.")
                            self.controller.reset_for_new_visitor()
                            return
                    except Exception as e:
                        self.status1.config(text=f"⚠️ Invalid to_date format: {e}")
                        return

                
                # self.controller.qr_verified = True
                self.status.config(text="✅QR Verified Name:- "+visitor_name + " ID: "+visitor_id)
                self.status1.config(text="🔃Fetching Data from DB for :- "+visitor_id)
                # self.button.config(state="normal")
                
                # Fetch visitor details from Supabase
                # response = supabase.table("visitors").select("photo_url, vehicle_number").eq("id", visitor_id).execute()
                # print(response)
                # if response.data:
                #     photo_url = response.data[0]["photo_url"]
                #     vehicle_number = response.data[0]["vehicle_number"]
                
                response = supabase.table("visitors").select("photo_url, vehicle_number, status").eq("id", visitor_id).execute()
                if response.data:
                    visitor = response.data[0]
                    photo_url = visitor["photo_url"]
                    vehicle_number = visitor["vehicle_number"]
                    current_status = visitor.get("status", "")

                    current_status = visitor.get("status", "")

                    if current_status == "checked_in":
                        # Ask user if they want to check out
                        confirm = messagebox.askyesno("Check-Out", f"Visitor {visitor_id} is already checked in. Do you want to check out?")
                        if confirm:
                            check_out_time = datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
                    
                            # Update visitor status and log
                            supabase.table("visitors").update({
                                "status": "checked_out",
                                "check_out_time": check_out_time
                            }).eq("id", visitor_id).execute()
                    
                            supabase.table("visitor_logs").insert({
                                "visitor_id": visitor_id,
                                "action": "check_out",
                                "timestamp": check_out_time
                            }).execute()
                    
                            messagebox.showinfo("Checked Out", f"✅ Visitor {visitor_id} checked out successfully.")
                            self.controller.reset_for_new_visitor()
                            return
                        else:
                            messagebox.showinfo("Info", "No action taken.")
                            self.controller.reset_for_new_visitor()
                            return
                    
                        


            # Save dynamically
                    self.controller.visitor_id = visitor_id
                    self.controller.REFERENCE_FACE_IMAGE = "visitor_face.jpg"
                    self.controller.KNOWN_PLATE = vehicle_number

            # Download face image locally
                   
                    img_data = requests.get(photo_url).content
                    with open(self.controller.REFERENCE_FACE_IMAGE, "wb") as f:
                        f.write(img_data)

             # Refresh reference embedding
                    self.controller.ref_emb = get_reference_embedding(self.controller.REFERENCE_FACE_IMAGE)

                    self.controller.qr_verified = True
                    # self.status.config(text=f"✅ Verified: {visitor_name} ({visitor_id})")
                    self.button.config(state="normal")
                    self.status1.config(text="✅Fetched Data from DB for :- "+visitor_id)
                else:
                    self.status1.config(text="❌ Visitor not found in database")
                    self.status.config(text="")
                    messagebox.showerror("Error","❌ Visitor not found in database")
                    self.controller.reset_for_new_visitor()
                
                return
    
   

# --- FACE PAGE ---
class FacePage(ttk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent)
        self.controller = controller

        ttk.Label(self, text="Step 2: Face Verification", font=("Helvetica", 18)).pack(pady=20)
   
        video_container = ttk.Frame(self)
        video_container.pack(pady=10)

        self.video_label = ttk.Label(video_container)
        self.video_label.pack(side="left", padx=10)

        self.ref_label = ttk.Label(video_container)
        self.ref_label.pack(side="left", padx=10)

        
        self.status = ttk.Label(self, text="Align face with camera", font=("Helvetica", 14))
        self.status.pack(pady=10)

        self.button = ttk.Button(self, text="Next", state="disabled", command=lambda: controller.show_frame("PlatePage"))
        self.button.pack(pady=20)

    def on_show(self):
        self.status.config(text="Verifying face...")
        self.button.config(state="disabled")
         # Load reference image and display beside webcam
        try:
            ref_img = cv2.imread(self.controller.REFERENCE_FACE_IMAGE)
            ref_img_rgb = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(ref_img_rgb)
            resized = pil_img.resize((250, 250))  # Resize for display
            img_tk = ImageTk.PhotoImage(resized)

            self.ref_label.imgtk = img_tk
            self.ref_label.config(image=img_tk, text="DB Face Data", compound="top")
        except Exception as e:
            self.ref_label.config(text="❌ Error loading reference image")
        
        threading.Thread(target=self.face_loop, daemon=True).start()

    def face_loop(self):
        emb_ref = self.controller.ref_emb
        start = time.time()
        while time.time() - start < 5 and not self.controller.face_verified:
            ret, frame = self.controller.cap.read()
            if not ret:
                continue
            faces = FACE_MODEL.get(frame)
            if faces:
                largest = max(faces, key=lambda f: f.det_score)
                emb_cam = largest.embedding
                sim = np.dot(emb_ref, emb_cam) / (np.linalg.norm(emb_ref) * np.linalg.norm(emb_cam))
                if sim > SIMILARITY_THRESHOLD:
                    self.controller.face_verified = True
                    self.status.config(text=f"✅ Face Verified (Similarity {sim:.2f})")
                    self.button.config(state="normal")
                    return
                else:
                    self.controller.face_verified = False
                    self.status.config(text=f"❌ Face Not Verified (Similarity {sim:.2f})")
                    messagebox.showerror("Done", "❌ Face Not Verified")
                    self.controller.reset_for_new_visitor()
                    
                    



# --- PLATE PAGE ---
class PlatePage(ttk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent)
        self.controller = controller

        ttk.Label(self, text="Step 3: Vehicle Plate Scan", font=("Helvetica", 18)).pack(pady=20)
        self.video_label = ttk.Label(self)
        self.video_label.pack(pady=10)
        
       
        self.status = ttk.Label(self, text="Scan vehicle number plate", font=("Helvetica", 14))
        self.status.pack(pady=10)

        self.button = ttk.Button(self, text="✅ Finish", state="disabled", command=self.finish)
        self.button.pack(pady=20)

    def on_show(self):
        self.status.config(text="Scanning plate...")
        self.button.config(state="disabled")
        threading.Thread(target=self.plate_loop, daemon=True).start()

    def plate_loop(self):
        while not self.controller.plate_verified:
            ret, frame = self.controller.cap.read()
            if not ret:
                continue
            result = YOLO_MODEL.predict(source=frame, conf=0.3, verbose=False)
            for r in result:
                for b in r.boxes:
                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    crop = frame[y1:y2, x1:x2]
                    ocr_out = OCR.predict(crop)
                    if ocr_out and ocr_out[0]:
                        text = ocr_out[0]['rec_texts'][0]
                        corrected = correct_text(text)
                        target_plate = self.controller.KNOWN_PLATE
                        if match_score(corrected, target_plate, 0.85) or match_score(text, target_plate, 0.85):
                            self.controller.plate_verified = True
                            self.status.config(text=f"✅ Plate Verified: {target_plate}")
                            self.button.config(state="normal")
                            return

    def finish(self):
        visitor_id = self.controller.visitor_id 
        check_in_time = datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')

        if not visitor_id:
            messagebox.showerror("Error", "Visitor ID is missing!")
            return

        # Check if visitor exists before update
        check = supabase.table("visitors").select("*").eq("id", visitor_id).execute()
        if not check.data:
            messagebox.showerror("Error", f"Visitor ID {visitor_id} not found in DB.")
            return
    
        # Perform update and log
        response = supabase.table("visitors").update({
            "status": "checked_in",
            "check_in_time": check_in_time
        }).eq("id", visitor_id).execute()
    
        log_response = supabase.table("visitor_logs").insert({
            "visitor_id": visitor_id,
            "action": "check_in",
            "timestamp": check_in_time
        }).execute()
    
        if response.data is not None and log_response.data is not None:
            print("✅ Visitor status updated successfully.")
            messagebox.showinfo("Done", "✅ Visitor Verified Successfully!")
            #self.controller.on_close()
            self.controller.reset_for_new_visitor()
        else:
            print("❌ Visitor update failed.")
            print("Visitors:", response.error)
            print("Logs:", log_response.error)
            messagebox.showerror("Error", "Visitor check-in failed. See logs for details.")
            self.controller.reset_for_new_visitor()

    

# --- RUN ---
if __name__ == "__main__":
    app = VisitorApp()
    app.mainloop()
