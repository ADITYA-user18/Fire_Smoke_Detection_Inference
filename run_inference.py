import os
import cv2
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

def run_inference():
    video_path = 'fire-in-hospital-storage-room-202606262119_rggKVwOr.mp4'
    model_path = 'best.pt'
    output_video_path = 'processed_inference.mp4'
    output_json_path = 'detections.json'
    
    print("Loading YOLO model...")
    model = YOLO(model_path)
    # Check device
    device = 'cuda' # CUDA is verified to be True
    print(f"Using device: {device}")
    
    print(f"Opening input video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video file.")
        return
        
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video specs: {width}x{height} @ {fps} FPS, {total_frames} total frames")
    
    # Try different codecs, prefer avc1 for HTML5 compatibility, fallback to mp4v
    codecs = ['avc1', 'mp4v']
    out = None
    for codec in codecs:
        try:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
            if out.isOpened():
                print(f"Successfully initialized VideoWriter with codec: {codec}")
                break
        except Exception as e:
            print(f"Failed to initialize codec {codec}: {e}")
            
    if out is None or not out.isOpened():
        print("Fallback: Using mp4v codec")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
    # Font setup
    font_paths = [
        "C:\\Windows\\Fonts\\segoeuib.ttf",
        "C:\\Windows\\Fonts\\arial.ttf",
        "arial.ttf"
    ]
    font = None
    for fp in font_paths:
        try:
            font = ImageFont.truetype(fp, 15)
            print(f"Successfully loaded font: {fp}")
            break
        except Exception:
            continue
            
    if font is None:
        font = ImageFont.load_default()
        print("Warning: Loaded default PIL font")
        
    detections_timeline = []
    
    print("Processing frames...")
    frame_idx = 0
    start_time = time.time()
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        timestamp = round(frame_idx / fps, 3)
        
        # Run YOLO inference
        results = model(frame, device=device, verbose=False)[0]
        
        # Convert frame to PIL for drawing
        # OpenCV uses BGR, PIL uses RGB
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        # Draw on RGBA canvas to support semi-transparent fills
        overlay = Image.new('RGBA', pil_img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        
        frame_detections = []
        
        # Extract bboxes
        boxes = results.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            
            frame_detections.append({
                "class_id": class_id,
                "class_name": class_name,
                "confidence": round(conf, 4),
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
            })
            
            # Styling colors
            if class_id == 0:  # fire
                # Neon orange-red (RGBA)
                stroke_color = (255, 69, 0, 255)
                fill_color = (255, 69, 0, 30) # ~12% opacity
            else:  # smoke
                # Vibrant cyan/teal
                stroke_color = (0, 229, 255, 255)
                fill_color = (0, 229, 255, 20) # ~8% opacity
                
            # Draw semi-transparent bounding box fill and outline
            draw.rectangle([x1, y1, x2, y2], fill=fill_color, outline=stroke_color, width=2)
            
            # Draw thick corners (HUD style brackets)
            cl = 15 # corner length
            cw = 4  # corner width
            # Top-Left
            draw.line([x1, y1, x1 + cl, y1], fill=stroke_color, width=cw)
            draw.line([x1, y1, x1, y1 + cl], fill=stroke_color, width=cw)
            # Top-Right
            draw.line([x2, y1, x2 - cl, y1], fill=stroke_color, width=cw)
            draw.line([x2, y1, x2, y1 + cl], fill=stroke_color, width=cw)
            # Bottom-Left
            draw.line([x1, y2, x1 + cl, y2], fill=stroke_color, width=cw)
            draw.line([x1, y2, x1, y2 - cl], fill=stroke_color, width=cw)
            # Bottom-Right
            draw.line([x2, y2, x2 - cl, y2], fill=stroke_color, width=cw)
            draw.line([x2, y2, x2, y2 - cl], fill=stroke_color, width=cw)
            
            # Label text
            text = f"{class_name.upper()} {int(conf * 100)}%"
            
            # Get text bounding box for sizing the tag
            try:
                l_x1, l_y1, l_x2, l_y2 = font.getbbox(text)
                tw = l_x2 - l_x1
                th = l_y2 - l_y1
            except AttributeError:
                # Older Pillow versions
                tw, th = draw.textsize(text, font=font)
                
            label_h = th + 8
            label_w = tw + 22
            
            # Position tag above box, or flip inside if too close to top
            lx1 = max(0, x1)
            ly1 = y1 - label_h - 4
            if ly1 < 0:
                ly1 = y1 + 4
                
            lx2 = lx1 + label_w
            ly2 = ly1 + label_h
            
            # Draw pill background
            draw.rounded_rectangle([lx1, ly1, lx2, ly2], radius=4, fill=stroke_color)
            
            # Draw tiny white status dot in tag
            dot_rad = 3
            dot_cx = lx1 + 8
            dot_cy = ly1 + label_h / 2
            draw.ellipse([dot_cx - dot_rad, dot_cy - dot_rad, dot_cx + dot_rad, dot_cy + dot_rad], fill=(255, 255, 255, 255))
            
            # Draw text
            draw.text((lx1 + 16, ly1 + 3), text, fill=(255, 255, 255, 255), font=font)
            
        # Composite overlay onto base frame
        composited = Image.alpha_composite(pil_img.convert('RGBA'), overlay)
        # Convert back to BGR OpenCV format
        frame_out = cv2.cvtColor(np.array(composited.convert('RGB')), cv2.COLOR_RGB2BGR)
        
        # Write frame to output video
        out.write(frame_out)
        
        # Save telemetry details
        detections_timeline.append({
            "frame_idx": frame_idx,
            "timestamp": timestamp,
            "detections": frame_detections
        })
        
        frame_idx += 1
        if frame_idx % 50 == 0:
            elapsed = time.time() - start_time
            fps_speed = frame_idx / elapsed
            print(f"Processed {frame_idx}/{total_frames} frames ({fps_speed:.1f} fps)")
            
    cap.release()
    out.release()
    
    # Save JSON metadata
    telemetry = {
        "fps": round(fps, 2),
        "frame_count": total_frames,
        "duration_seconds": round(total_frames / fps, 2),
        "width": width,
        "height": height,
        "detections_timeline": detections_timeline
    }
    
    with open(output_json_path, 'w') as f:
        json.dump(telemetry, f, indent=2)
        
    print(f"Inference complete! Saved output video to {output_video_path} and telemetry data to {output_json_path}")

if __name__ == '__main__':
    import time
    run_inference()
