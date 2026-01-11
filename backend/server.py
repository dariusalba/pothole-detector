"""
Dashcam Obstacle Detection Server with Custom Pothole Detection
FastAPI backend with WebSocket streaming for real-time detection
"""

from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import base64
import json
import asyncio
from ultralytics import YOLO
import time
from pathlib import Path
import tempfile
import os

app = FastAPI()

# CORS configuration for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
current_video_path = None
processing_task = None

class ObstacleDetector:
    def __init__(self):
        """Initialize detector with trained pothole model"""
        # Check if custom trained model exists
        custom_model = Path('pothole_model.pt')
        
        if custom_model.exists():
            print(f"✅ Loading custom pothole model: {custom_model}")
            self.model = YOLO(str(custom_model))
            self.using_custom = True
        else:
            print("⚠️  Custom model not found. Using pretrained COCO model.")
            print("   Run train_pothole_model.py to train a custom pothole detector.")
            self.model = YOLO('yolov8n.pt')
            self.using_custom = False
        
        # Get class names from model
        self.class_names = self.model.names
        print(f"📋 Loaded classes: {self.class_names}")
        
        # Define obstacle categories for COCO model fallback
        self.vehicle_classes = {2, 3, 5, 7}  # car, motorcycle, bus, truck
        self.person_classes = {0}  # person
    
    def detect_all(self, frame):
        """Detect all objects using YOLO model"""
        results = self.model(frame, conf=0.25, verbose=False)
        
        detections = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                class_name = self.class_names[cls]
                
                # Determine detection type and color
                if self.using_custom:
                    # Using custom trained model - trust all detections
                    det_type = class_name
                    color = 'red' if 'pothole' in class_name.lower() else 'orange'
                else:
                    # Using COCO model - categorize
                    if cls in self.vehicle_classes:
                        det_type = f'vehicle-{class_name}'
                        color = 'blue'
                    elif cls in self.person_classes:
                        det_type = 'pedestrian'
                        color = 'yellow'
                    else:
                        # Check if object is on road (lower half of frame)
                        if y1 > frame.shape[0] * 0.4:
                            det_type = f'obstacle-{class_name}'
                            color = 'orange'
                        else:
                            continue  # Skip objects not on road
                
                detection = {
                    'type': det_type,
                    'confidence': conf,
                    'x': int(x1),
                    'y': int(y1),
                    'width': int(x2 - x1),
                    'height': int(y2 - y1),
                    'color': color
                }
                detections.append(detection)
        
        # If not using custom model, add basic pothole detection
        if not self.using_custom:
            potholes = self.detect_potholes_basic(frame)
            detections.extend(potholes)
        
        return detections
    
    def detect_potholes_basic(self, frame):
        """Basic pothole detection using computer vision (fallback)"""
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        
        # Adaptive thresholding to find dark regions
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, 11, 2
        )
        
        # Edge detection
        edges = cv2.Canny(blurred, 30, 100)
        
        # Combine thresh and edges
        combined = cv2.bitwise_or(thresh, edges)
        
        # Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(
            combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        potholes = []
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Filter by area
            if 300 < area < 50000:
                x, y, w, h = cv2.boundingRect(contour)
                
                # Check aspect ratio (potholes are roughly circular)
                aspect_ratio = float(w) / h if h > 0 else 0
                if 0.4 < aspect_ratio < 2.5:
                    # Must be in lower 2/3 of frame (on road)
                    if y > frame.shape[0] * 0.33:
                        # Check if region is darker than surroundings
                        roi = gray[y:y+h, x:x+w]
                        avg_intensity = np.mean(roi)
                        
                        if avg_intensity < 100:  # Dark region
                            potholes.append({
                                'type': 'pothole-detected',
                                'confidence': 0.5,  # Lower confidence for basic detection
                                'x': x,
                                'y': y,
                                'width': w,
                                'height': h,
                                'color': 'red'
                            })
        
        return potholes

# Initialize detector
detector = ObstacleDetector()

@app.post("/upload")
async def upload_video(video: UploadFile = File(...)):
    """Handle video upload"""
    global current_video_path
    
    # Save uploaded video to temp file
    temp_dir = tempfile.gettempdir()
    video_path = Path(temp_dir) / f"dashcam_{int(time.time())}.mp4"
    
    with open(video_path, "wb") as f:
        content = await video.read()
        f.write(content)
    
    current_video_path = str(video_path)
    
    return {"status": "success", "message": "Video uploaded successfully"}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket for real-time frame streaming"""
    await websocket.accept()
    
    # Wait a moment for the video to be uploaded
    await asyncio.sleep(0.5)
    
    if not current_video_path or not os.path.exists(current_video_path):
        await websocket.send_json({
            "type": "error",
            "message": "No video file available. Please upload video first."
        })
        await websocket.close()
        return
    
    print(f"📹 Starting to process: {current_video_path}")
    
    try:
        cap = cv2.VideoCapture(current_video_path)
        
        if not cap.isOpened():
            await websocket.send_json({
                "type": "error",
                "message": "Failed to open video file"
            })
            await websocket.close()
            return
        
        frame_count = 0
        start_time = time.time()
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"📹 Processing video: {fps} FPS, {total_frames} frames")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print(f"⚠️  End of video or read error at frame {frame_count}")
                break
            
            frame_count += 1
            
            # Print progress every 10 frames
            if frame_count % 10 == 0:
                print(f"Processing frame {frame_count}/{total_frames}")
            
            # Resize frame for faster processing
            scale_percent = 70
            width = int(frame.shape[1] * scale_percent / 100)
            height = int(frame.shape[0] * scale_percent / 100)
            frame_resized = cv2.resize(frame, (width, height))
            
            # Detect all obstacles
            detections = detector.detect_all(frame_resized)
            
            # Draw detections on frame
            for det in detections:
                # Color mapping
                color_map = {
                    'red': (0, 0, 255),
                    'orange': (0, 165, 255),
                    'blue': (255, 100, 0),
                    'yellow': (0, 255, 255),
                    'green': (0, 255, 0)
                }
                color = color_map.get(det.get('color', 'orange'), (0, 165, 255))
                
                # Draw rectangle
                cv2.rectangle(
                    frame_resized,
                    (det['x'], det['y']),
                    (det['x'] + det['width'], det['y'] + det['height']),
                    color,
                    2
                )
                
                # Draw label
                label = f"{det['type']} {int(det['confidence']*100)}%"
                
                # Label background
                (label_w, label_h), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
                )
                cv2.rectangle(
                    frame_resized,
                    (det['x'], det['y'] - label_h - 10),
                    (det['x'] + label_w, det['y']),
                    color,
                    -1
                )
                
                # Label text
                cv2.putText(
                    frame_resized,
                    label,
                    (det['x'], det['y'] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2
                )
            
            # Add info overlay
            info_text = f"Frame: {frame_count}/{total_frames}"
            if not detector.using_custom:
                info_text += " | Basic Detection (Train model for better results)"
            
            cv2.putText(
                frame_resized,
                info_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )
            
            # Encode frame to base64
            _, buffer = cv2.imencode('.jpg', frame_resized, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame_base64 = base64.b64encode(buffer).decode('utf-8')
            
            # Calculate processing FPS
            elapsed = time.time() - start_time
            processing_fps = frame_count / elapsed if elapsed > 0 else 0
            
            # Send frame and detections to frontend
            await websocket.send_json({
                "type": "frame",
                "frame": frame_base64,
                "frame_number": frame_count,
                "total_frames": total_frames,
                "fps": processing_fps,
                "detections": detections,
                "using_custom_model": detector.using_custom
            })
            
            # Adaptive delay based on processing speed
            # MODIFIED: Changed to 0.08 to slow down to ~12 FPS
            await asyncio.sleep(0.08)
        
        cap.release()
        
        # Send completion message
        await websocket.send_json({
            "type": "complete",
            "total_frames": frame_count,
            "average_fps": frame_count / elapsed if elapsed > 0 else 0
        })
        
    except WebSocketDisconnect:
        print("Client disconnected")
    except Exception as e:
        print(f"Error: {str(e)}")
        await websocket.send_json({
            "type": "error",
            "message": str(e)
        })
    finally:
        await websocket.close()

@app.get("/")
def root():
    """API root endpoint"""
    return {
        "message": "Dashcam Obstacle Detection API",
        "status": "running",
        "model": "custom_trained" if detector.using_custom else "pretrained_coco",
        "classes": detector.class_names
    }

@app.get("/model-info")
def model_info():
    """Get information about the current model"""
    return {
        "using_custom_model": detector.using_custom,
        "classes": detector.class_names,
        "model_file": "pothole_model.pt" if detector.using_custom else "yolov8n.pt"
    }

if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*60)
    print("🚀 DASHCAM OBSTACLE DETECTION SERVER")
    print("="*60)
    print(f"\n📊 Model Status:")
    if detector.using_custom:
        print(f"   ✅ Using custom trained model")
        print(f"   📋 Classes: {detector.class_names}")
    else:
        print(f"   ⚠️  Using pretrained COCO model (basic detection)")
        print(f"   💡 Run 'python train_pothole_model.py' to train custom model")
    print(f"\n🌐 Server starting on http://localhost:8000")
    print(f"   WebSocket endpoint: ws://localhost:8000/ws")
    print(f"\n📝 API Endpoints:")
    print(f"   GET  / - API info")
    print(f"   GET  /model-info - Model information")
    print(f"   POST /upload - Upload video")
    print(f"   WS   /ws - Real-time detection stream")
    print("\n" + "="*60 + "\n")
    
    uvicorn.run(app, host="0.0.0.0", port=8000)