import cv2
import numpy as np
import imagehash
from PIL import Image
from typing import List, Dict, Any

class VisionAnalyzer:
    @staticmethod
    def analyze_camera_motion(frames: List[str]) -> Dict[str, Any]:
        """
        Uses Optical Flow to determine if camera is Handheld (high variance), 
        Static (low motion), or Smooth (consistent vectors).
        """
        if len(frames) < 2:
            return {"style": "Unknown", "score": 0.0}

        magnitudes = []
        for i in range(len(frames) - 1):
            try:
                img1 = cv2.imread(frames[i], 0)
                img2 = cv2.imread(frames[i+1], 0)
                if img1 is None or img2 is None: continue
                
                # Calculate Optical Flow (Farneback)
                flow = cv2.calcOpticalFlowFarneback(img1, img2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                magnitudes.append(np.mean(mag))
            except Exception:
                continue
        
        if not magnitudes:
            return {"style": "Unknown", "score": 0.0}

        avg_motion = np.mean(magnitudes)
        motion_variance = np.var(magnitudes)

        if avg_motion < 1.0:
            return {"style": "Static", "score": 1.0 - avg_motion}
        elif motion_variance > 5.0:
            return {"style": "Handheld", "score": min(motion_variance/10, 1.0)}
        else:
            return {"style": "Smooth/Cinematic", "score": 1.0}

    @staticmethod
    def detect_slow_motion(video_path: str, start: float, end: float) -> bool:
        """
        Detects slow motion by analyzing frame similarity over time.
        Slow motion results in high similarity between consecutive frames despite movement.
        """
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        
        similarities = []
        prev_frame = None
        frame_count = 0
        max_frames = 30 # Check first 1 sec of segment
        
        while cap.isOpened() and frame_count < max_frames:
            ret, frame = cap.read()
            if not ret or (cap.get(cv2.CAP_PROP_POS_MSEC) > end * 1000):
                break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev_frame is not None:
                # Structural Similarity (approx using template match for speed)
                res = cv2.matchTemplate(gray, prev_frame, cv2.TM_CCOEFF_NORMED)
                similarities.append(res[0][0])
            
            prev_frame = gray
            frame_count += 1
            
        cap.release()
        
        if not similarities: return False
        
        avg_sim = np.mean(similarities)
        # If similarity is very high (>0.95) but there IS motion (checked externally), it's likely slo-mo
        return avg_sim > 0.92

    @staticmethod
    def deduplicate_frames(frame_paths: List[str]) -> List[str]:
        """Returns subset of frames that are visually distinct."""
        unique_frames = []
        hashes = []
        
        for path in frame_paths:
            try:
                # Low res hash for speed
                with Image.open(path) as img:
                    h = imagehash.average_hash(img)
                
                is_dupe = False
                for existing_h in hashes:
                    if abs(h - existing_h) < 5: # Threshold
                        is_dupe = True
                        break
                
                if not is_dupe:
                    unique_frames.append(path)
                    hashes.append(h)
            except Exception:
                pass
                
        return unique_frames