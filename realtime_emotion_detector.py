import cv2
import numpy as np
from deepface import DeepFace
import threading
import time
import matplotlib.pyplot as plt
import json
from datetime import datetime
from collections import defaultdict, Counter, deque
import os
import sys

class EmotionAnalytics:
    def __init__(self):
        self.emotion_log = []
        self.session_start = time.time()
        self.emotions_list = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
        self.emotion_colors = {
            'happy': '#4CAF50',    
            'sad': '#2196F3',      
            'angry': '#F44336',    
            'surprise': '#FF9800', 
            'fear': '#9C27B0',     
            'disgust': '#795548',  
            'neutral': '#9E9E9E'   
        }
        
    def log_emotion(self, emotion, confidence, all_emotions):
        entry = {
            'timestamp': time.time(),
            'emotion': emotion,
            'confidence': confidence,
            'all_emotions': all_emotions.copy(),
            'session_time': time.time() - self.session_start
        }
        self.emotion_log.append(entry)
    
    def get_live_statistics(self):
        if not self.emotion_log:
            return {}
        emotion_counts = Counter([entry['emotion'] for entry in self.emotion_log])
        total = len(self.emotion_log)
        stats = {}
        for emotion in self.emotions_list:
            count = emotion_counts.get(emotion, 0)
            percentage = (count / total) * 100 if total > 0 else 0
            stats[emotion] = {'count': count, 'percentage': percentage}
        
        stats['total_detections'] = total
        stats['session_duration'] = time.time() - self.session_start
        stats['detection_rate'] = total / stats['session_duration'] if stats['session_duration'] > 0 else 0
        
        if self.emotion_log:
            stats['avg_confidence'] = np.mean([entry['confidence'] for entry in self.emotion_log])
            stats['dominant_emotion'] = emotion_counts.most_common(1)[0] if emotion_counts else ('none', 0)
        
        return stats
    
    def clear_log(self):
        self.emotion_log = []
        self.session_start = time.time()
    
    def generate_comprehensive_analysis(self):
        if not self.emotion_log:
            print("No emotion data to analyze!")
            return
        
        print("\n" + "="*60)
        print("COMPREHENSIVE EMOTION ANALYSIS REPORT")
        print("="*60)
    
        self._print_session_summary()
        self._print_emotion_frequency()
        self._print_timeline_analysis()
        self._print_confidence_analysis()
        self._generate_comprehensive_graphs()
        self._save_complete_data()
        
        print("\nComplete analysis generated!")
        print("Check your folder for saved graphs and data files")
    
    def _print_session_summary(self):
        stats = self.get_live_statistics()
        
        print(f"\nSESSION SUMMARY")
        print("-" * 25)
        print(f"Duration: {stats['session_duration']:.1f} seconds")
        print(f"Total Detections: {stats['total_detections']}")
        print(f"Detection Rate: {stats['detection_rate']:.1f} per second")
        print(f"Average Confidence: {stats.get('avg_confidence', 0):.1f}%")
        
        if 'dominant_emotion' in stats:
            dom_emotion, dom_count = stats['dominant_emotion']
            print(f"Dominant Emotion: {dom_emotion.capitalize()} ({dom_count} times)")
    
    def _print_emotion_frequency(self):
        stats = self.get_live_statistics()
        
        print(f"\nEMOTION FREQUENCY BREAKDOWN")
        print("-" * 35)
        
        emotion_items = [(emotion, data) for emotion, data in stats.items() 
                        if emotion in self.emotions_list]
        emotion_items.sort(key=lambda x: x[1]['count'], reverse=True)
        
        for emotion, data in emotion_items:
            bar_length = int(data['percentage'] / 2)  
            bar = "█" * bar_length + "░" * (50 - bar_length)
            print(f"{emotion.capitalize():<10}: {data['count']:3d} ({data['percentage']:5.1f}%) {bar[:20]}")
    
    def _print_timeline_analysis(self):
        """Analyze emotion stability and changes"""
        print(f"\n⏱️  TIMELINE ANALYSIS")
        print("-" * 20)
        
        if len(self.emotion_log) < 2:
            print("Insufficient data for timeline analysis")
            return
        
        changes = 0
        previous = self.emotion_log[0]['emotion']
        change_points = []
        
        for i, entry in enumerate(self.emotion_log[1:], 1):
            if entry['emotion'] != previous:
                changes += 1
                change_points.append((entry['session_time'], previous, entry['emotion']))
                previous = entry['emotion']
        
        stability = ((len(self.emotion_log) - changes) / len(self.emotion_log)) * 100
        
        print(f"Emotion Changes: {changes}")
        print(f"Stability Score: {stability:.1f}%")
        
        if change_points:
            print("\nMajor Emotion Transitions:")
            for time_point, from_emotion, to_emotion in change_points[-5:]:  
                print(f"  {time_point:6.1f}s: {from_emotion} → {to_emotion}")
    
    def _print_confidence_analysis(self):
        print(f"\nCONFIDENCE ANALYSIS")
        print("-" * 22)
        
        confidences = [entry['confidence'] for entry in self.emotion_log]
        
        if confidences:
            print(f"Average Confidence: {np.mean(confidences):.1f}%")
            print(f"Highest Confidence: {np.max(confidences):.1f}%")
            print(f"Lowest Confidence:  {np.min(confidences):.1f}%")
            print(f"Confidence Std Dev: {np.std(confidences):.1f}%")
            
            high_conf = sum(1 for c in confidences if c >= 80)
            med_conf = sum(1 for c in confidences if 50 <= c < 80)
            low_conf = sum(1 for c in confidences if c < 50)
            total = len(confidences)
            
            print(f"\nConfidence Distribution:")
            print(f"  High (≥80%): {high_conf:3d} ({high_conf/total*100:.1f}%)")
            print(f"  Med (50-79%): {med_conf:3d} ({med_conf/total*100:.1f}%)")
            print(f"  Low (<50%):  {low_conf:3d} ({low_conf/total*100:.1f}%)")
    
    def _generate_comprehensive_graphs(self):
        print(f"\nGenerating comprehensive graphs...")
        
        fig = plt.figure(figsize=(20, 12))
        fig.suptitle('Complete Emotion Analysis Report', fontsize=20, fontweight='bold')
        ax1 = plt.subplot(2, 3, 1)
        emotion_counts = Counter([entry['emotion'] for entry in self.emotion_log])
        emotions = list(emotion_counts.keys())
        counts = list(emotion_counts.values())
        colors = [self.emotion_colors.get(e, '#808080') for e in emotions]
        
        wedges, texts, autotexts = ax1.pie(counts, labels=[e.capitalize() for e in emotions], autopct='%1.1f%%', colors=colors, startangle=90)
        ax1.set_title('Emotion Distribution', fontweight='bold', fontsize=14)
        ax2 = plt.subplot(2, 3, 2)
        timestamps = [entry['session_time'] for entry in self.emotion_log]
        emotions_numeric = [self.emotions_list.index(entry['emotion']) for entry in self.emotion_log]
        colors_timeline = [self.emotion_colors.get(entry['emotion'], '#808080') for entry in self.emotion_log]
        scatter = ax2.scatter(timestamps, emotions_numeric, c=colors_timeline, alpha=0.6, s=20)
        
        ax2.set_title('Emotion Timeline', fontweight='bold', fontsize=14)
        ax2.set_xlabel('Time (seconds)')
        ax2.set_ylabel('Emotion')
        ax2.set_yticks(range(len(self.emotions_list)))
        ax2.set_yticklabels([e.capitalize() for e in self.emotions_list])
        ax2.grid(True, alpha=0.3)
        
        ax3 = plt.subplot(2, 3, 3)
        confidences = [entry['confidence'] for entry in self.emotion_log]
        ax3.plot(timestamps, confidences, color='#2196F3', linewidth=2, alpha=0.8)
        ax3.fill_between(timestamps, confidences, alpha=0.3, color='#2196F3')
        ax3.set_title('Detection Confidence Over Time', fontweight='bold', fontsize=14)
        ax3.set_xlabel('Time (seconds)')
        ax3.set_ylabel('Confidence (%)')
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim(0, 100)
        
        ax4 = plt.subplot(2, 3, 4)
        avg_scores = defaultdict(list)
        for entry in self.emotion_log:
            for emotion, score in entry['all_emotions'].items():
                avg_scores[emotion].append(score)
        
        emotions_avg = []
        scores_avg = []
        colors_bar = []
        for emotion in self.emotions_list:
            if emotion in avg_scores:
                emotions_avg.append(emotion.capitalize())
                scores_avg.append(np.mean(avg_scores[emotion]))
                colors_bar.append(self.emotion_colors.get(emotion, '#808080'))
        
        bars = ax4.bar(emotions_avg, scores_avg, color=colors_bar)
        ax4.set_title('Average Emotion Scores', fontweight='bold', fontsize=14)
        ax4.set_ylabel('Average Score (%)')
        ax4.tick_params(axis='x', rotation=45)
        
        for bar, score in zip(bars, scores_avg):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{score:.1f}%', ha='center', va='bottom', fontsize=10)
        
        ax5 = plt.subplot(2, 3, 5)
        ax5.hist(confidences, bins=20, color='#4CAF50', alpha=0.7, edgecolor='black')
        ax5.set_title('Confidence Distribution', fontweight='bold', fontsize=14)
        ax5.set_xlabel('Confidence (%)')
        ax5.set_ylabel('Frequency')
        ax5.grid(True, alpha=0.3)

        ax6 = plt.subplot(2, 3, 6)
        transition_matrix = np.zeros((len(self.emotions_list), len(self.emotions_list)))
        
        for i in range(len(self.emotion_log) - 1):
            from_emotion = self.emotion_log[i]['emotion']
            to_emotion = self.emotion_log[i + 1]['emotion']
            from_idx = self.emotions_list.index(from_emotion)
            to_idx = self.emotions_list.index(to_emotion)
            transition_matrix[from_idx][to_idx] += 1
        
        im = ax6.imshow(transition_matrix, cmap='YlOrRd', aspect='auto')
        ax6.set_title('Emotion Transitions', fontweight='bold', fontsize=14)
        ax6.set_xlabel('To Emotion')
        ax6.set_ylabel('From Emotion')
        ax6.set_xticks(range(len(self.emotions_list)))
        ax6.set_yticks(range(len(self.emotions_list)))
        ax6.set_xticklabels([e.capitalize() for e in self.emotions_list], rotation=45)
        ax6.set_yticklabels([e.capitalize() for e in self.emotions_list])
        
        plt.colorbar(im, ax=ax6, shrink=0.8)
        plt.tight_layout()
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"emotion_analysis_complete_{timestamp}.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Comprehensive graph saved as: {filename}")
        
        # Show the plot
        plt.show()
    
    def _save_complete_data(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_filename = f"emotion_complete_data_{timestamp}.json"
        stats = self.get_live_statistics()
        
        data = {
            'session_info': {
                'start_time': datetime.fromtimestamp(self.session_start).isoformat(),
                'duration_seconds': stats['session_duration'],
                'total_detections': stats['total_detections'],
                'detection_rate': stats['detection_rate'],
                'average_confidence': stats.get('avg_confidence', 0)
            },
            'emotion_statistics': {emotion: stats[emotion] for emotion in self.emotions_list if emotion in stats},
            'raw_emotion_log': self.emotion_log
        }
        
        with open(json_filename, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Complete data saved as: {json_filename}")
    
        csv_filename = f"emotion_detailed_summary_{timestamp}.csv"
        with open(csv_filename, 'w') as f:
            f.write("Emotion,Count,Percentage,Average_Confidence\n")
            emotion_confidences = defaultdict(list)
            for entry in self.emotion_log:
                emotion_confidences[entry['emotion']].append(entry['confidence'])
            
            for emotion in self.emotions_list:
                count = stats[emotion]['count'] if emotion in stats else 0
                percentage = stats[emotion]['percentage'] if emotion in stats else 0
                avg_conf = np.mean(emotion_confidences[emotion]) if emotion in emotion_confidences else 0
                f.write(f"{emotion.capitalize()},{count},{percentage:.1f},{avg_conf:.1f}\n")
        
        print(f"Detailed summary saved as: {csv_filename}")

class FaceTracker:
    def __init__(self, max_distance=80, max_age=30):
        self.faces = {}
        self.next_id = 0
        self.max_distance = max_distance
        self.max_age = max_age
        self.face_history = defaultdict(list)
    
    def update(self, new_faces):
        if len(new_faces) == 0:
            self._age_faces()
            return {}
        
        new_face_data = []
        for x, y, w, h in new_faces:
            center = (x + w//2, y + h//2)
            area = w * h
            new_face_data.append((center, area, (x, y, w, h)))
        
        matched_faces = {}
        used_indices = set()
        existing_faces = list(self.faces.items())
        existing_faces.sort(key=lambda x: x[1]['age'])
        
        for face_id, face_info in existing_faces:
            if face_info['age'] > self.max_age:
                continue  
            
            old_center = face_info['center']
            old_area = face_info['area']
            
            best_match = None
            best_score = float('inf')
            
            for i, (new_center, new_area, coords) in enumerate(new_face_data):
                if i in used_indices:
                    continue
                
                distance = np.sqrt((old_center[0] - new_center[0])**2 + (old_center[1] - new_center[1])**2)
                area_ratio = min(old_area, new_area) / max(old_area, new_area)
                score = distance * (2 - area_ratio)
                
                if score < self.max_distance and score < best_score:
                    best_score = score
                    best_match = i
            
            if best_match is not None:
                new_center, new_area, coords = new_face_data[best_match]
                matched_faces[face_id] = coords
                used_indices.add(best_match)
                
                self.faces[face_id] = {
                    'center': new_center,
                    'area': new_area,
                    'age': 0,
                    'coords': coords
                }

        for i, (new_center, new_area, coords) in enumerate(new_face_data):
            if i not in used_indices:
                face_id = self.next_id
                self.next_id += 1
                matched_faces[face_id] = coords
                
                self.faces[face_id] = {
                    'center': new_center,
                    'area': new_area,
                    'age': 0,
                    'coords': coords
                }
        
        return matched_faces
    
    def _age_faces(self):
        expired_faces = []
        for face_id, face_info in self.faces.items():
            face_info['age'] += 1
            if face_info['age'] > self.max_age:
                expired_faces.append(face_id)
        
        for face_id in expired_faces:
            del self.faces[face_id]
    
    def reset(self):
        self.faces = {}
        self.next_id = 0
        self.face_history = defaultdict(list)

class FPSCounter:
    def __init__(self, buffer_size=60):
        self.timestamps = deque(maxlen=buffer_size)
        self.frame_count = 0
    
    def update(self):
        self.timestamps.append(time.time())
        self.frame_count += 1
    
    def get_fps(self):
        if len(self.timestamps) < 2:
            return 0.0
        
        time_diff = self.timestamps[-1] - self.timestamps[0]
        if time_diff == 0:
            return 0.0
        
        return (len(self.timestamps) - 1) / time_diff
    
    def get_avg_fps(self):
        if self.frame_count == 0:
            return 0.0
        
        total_time = time.time() - (self.timestamps[0] if self.timestamps else time.time())
        if total_time == 0:
            return 0.0
        
        return self.frame_count / total_time

class CompleteEmotionDetector:
    def __init__(self, camera_index=0, detection_interval=15):
        self.camera_index = camera_index
        self.detection_interval = detection_interval
        self.cap = None
        self._initialize_camera()
        
        try:
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            if self.face_cascade.empty():
                raise Exception("Failed to load face cascade")
        except Exception as e:
            print(f"Error loading face detector: {e}")
            sys.exit(1)
        
        self.face_tracker = FaceTracker()
        self.emotion_cache = {}
        self.analytics = EmotionAnalytics()
        self.fps_counter = FPSCounter()
        self.lock = threading.Lock()
        self.running = True
        self.show_help = False
        self.config = {
            'min_face_size': (50, 50),
            'scale_factor': 1.1,
            'min_neighbors': 5,
            'max_threads': 3,
            'confidence_threshold': 30.0
        }
        
        print("Complete Emotion Detection System Initialized!")
        print("Features: Real-time detection + Live analytics + Post-session reports")
    
    def _initialize_camera(self):
        try:
            self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(self.camera_index)
                
            if not self.cap.isOpened():
                raise Exception(f"Cannot open camera {self.camera_index}")
            
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            ret, test_frame = self.cap.read()
            if not ret:
                raise Exception("Cannot read from camera")
                
            actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"Camera initialized: {actual_width}x{actual_height}")
            
        except Exception as e:
            print(f"Camera error: {e}")
            print("Troubleshooting:")
            print("  1. Check camera connection")
            print("  2. Close other camera apps")
            print("  3. Try different camera_index (0, 1, 2...)")
            sys.exit(1)
    
    def detect_faces_optimized(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=self.config['scale_factor'],
            minNeighbors=self.config['min_neighbors'],
            minSize=self.config['min_face_size'],
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        return faces
    
    def analyze_emotion_worker(self, face_img, face_id, timestamp):
        try:
            if face_img.shape[0] > 112:
                scale = 112 / face_img.shape[0]
                new_width = int(face_img.shape[1] * scale)
                face_img = cv2.resize(face_img, (new_width, 112))
            result = DeepFace.analyze(
                img_path=face_img,
                actions=['emotion'],
                enforce_detection=False,
                silent=True
            )
            
            if isinstance(result, list):
                emotions = result[0]['emotion']
            else:
                emotions = result['emotion']
            
            dominant_emotion = max(emotions, key=emotions.get)
            confidence = emotions[dominant_emotion]
            
            if confidence >= self.config['confidence_threshold']:
                with self.lock:
                    self.emotion_cache[face_id] = {
                        'emotion': dominant_emotion,
                        'confidence': confidence,
                        'all_emotions': emotions,
                        'timestamp': timestamp
                    }
                self.analytics.log_emotion(dominant_emotion, confidence, emotions)
            
        except Exception as e:
            with self.lock:
                self.emotion_cache[face_id] = {
                    'emotion': 'Unknown',
                    'confidence': 0,
                    'timestamp': timestamp,
                    'error': str(e)
                }
    
    def get_emotion_color(self, emotion):
        colors = {
            'happy': (0, 255, 0),      
            'sad': (255, 0, 0),        
            'angry': (0, 0, 255),      
            'surprise': (0, 255, 255), 
            'fear': (128, 0, 128),     
            'disgust': (0, 128, 128),  
            'neutral': (128, 128, 128) 
        }
        return colors.get(emotion.lower(), (255, 255, 255))
    
    def draw_enhanced_face_info(self, frame, faces):
        tracked_faces = self.face_tracker.update(faces)
        
        for face_id, (x, y, w, h) in tracked_faces.items():
            with self.lock:
                emotion_data = self.emotion_cache.get(face_id, {
                    'emotion': 'Analyzing...',
                    'confidence': 0
                })
            
            emotion = emotion_data['emotion']
            confidence = emotion_data['confidence']
            color = self.get_emotion_color(emotion)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
            
            if emotion != 'Analyzing...' and confidence > 0:
                label = f"{emotion.title()} ({confidence:.1f}%)"
            else:
                label = emotion
            
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(frame, (x, y - text_h - 15), (x + text_w + 10, y - 5), (0, 0, 0), -1)
            cv2.putText(frame, label, (x + 5, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"ID:{face_id}", (x, y + h + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    def draw_live_statistics_panel(self, frame):
        height, width = frame.shape[:2]
        stats = self.analytics.get_live_statistics()
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (400, 200), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        y_pos = 35
        cv2.putText(frame, "LIVE EMOTION ANALYTICS", (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        y_pos += 25
        if stats:
            cv2.putText(frame, f"Session: {stats['session_duration']:.1f}s", (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, f"Detections: {stats['total_detections']}", (200, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            y_pos += 20
            cv2.putText(frame, f"Rate: {stats['detection_rate']:.1f}/s", (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            if 'avg_confidence' in stats:
                cv2.putText(frame, f"Avg Conf: {stats['avg_confidence']:.1f}%", (200, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            y_pos += 25
            cv2.putText(frame, "Top Emotions:", (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            emotion_items = [(emotion, data) for emotion, data in stats.items() 
                           if emotion in self.analytics.emotions_list and data['count'] > 0]
            emotion_items.sort(key=lambda x: x[1]['count'], reverse=True)
            
            for i, (emotion, data) in enumerate(emotion_items[:3]):
                y_pos += 20
                color = self.get_emotion_color(emotion)
                cv2.putText(frame, f"{i+1}. {emotion.title()}: {data['percentage']:.1f}%", (30, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        fps = self.fps_counter.get_fps()
        active_threads = threading.active_count() - 1
        
        cv2.putText(frame, f"FPS: {fps:.1f}", (width - 150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"Threads: {active_threads}", (width - 150, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        if self.show_help:
            self._draw_help_panel(frame)
        else:
            cv2.putText(frame, "Press 'h' for help", (width - 200, height - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def _draw_help_panel(self, frame):
        height, width = frame.shape[:2]
        
        overlay = frame.copy()
        cv2.rectangle(overlay, (width - 300, height - 200), (width - 10, height - 10), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        
        help_text = [
            "CONTROLS:",
            "'q' - Quit & analyze",
            "'r' - Reset tracking", 
            "'s' - Save screenshot",
            "'c' - Clear emotion log",
            "'h' - Toggle this help"
        ]
        
        for i, text in enumerate(help_text):
            y_pos = height - 180 + (i * 25)
            color = (0, 255, 255) if i == 0 else (255, 255, 255)
            weight = 2 if i == 0 else 1
            cv2.putText(frame, text, (width - 290, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, weight)
    
    def schedule_emotion_analysis(self, frame, faces):
        active_analyses = threading.active_count() - 1
        if active_analyses >= self.config['max_threads']:
            return
        
        tracked_faces = self.face_tracker.update(faces)
        
        for face_id, (x, y, w, h) in tracked_faces.items():
            with self.lock:
                if face_id in self.emotion_cache:
                    last_analysis = self.emotion_cache[face_id]['timestamp']
                    if time.time() - last_analysis < 1.0:
                        continue
            
            face_img = frame[y:y+h, x:x+w].copy()
            if face_img.size == 0 or min(face_img.shape[:2]) < 30:
                continue

            thread = threading.Thread(
                target=self.analyze_emotion_worker,
                args=(face_img, face_id, time.time())
            )
            thread.daemon = True
            thread.start()
    
    def cleanup_cache(self):
        current_time = time.time()
        with self.lock:
            self.emotion_cache = {
                k: v for k, v in self.emotion_cache.items()
                if current_time - v['timestamp'] < 5.0
            }
    
    def save_screenshot(self, frame):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"emotion_screenshot_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        print(f"Screenshot saved: {filename}")
    
    def run(self):
        print("\nStarting Complete Emotion Detection System")
        print("Real-time analytics enabled")
        print("Comprehensive analysis will be generated on quit")
        print("\nControls:")
        print("  'q' - Quit and generate analysis")
        print("  'r' - Reset face tracking")
        print("  's' - Save screenshot")
        print("  'c' - Clear emotion log")
        print("  'h' - Toggle help display")
        
        frame_count = 0
        last_cleanup = time.time()
        
        try:
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to read frame")
                    break
                
                frame = cv2.flip(frame, 1)
                self.fps_counter.update()
                faces = self.detect_faces_optimized(frame)
                
                if frame_count % self.detection_interval == 0 and len(faces) > 0:
                    self.schedule_emotion_analysis(frame, faces)
                
                self.draw_enhanced_face_info(frame, faces)
                self.draw_live_statistics_panel(frame)
                cv2.imshow('Complete Emotion Detection System', frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\nQuit requested - generating analysis...")
                    break
                elif key == ord('r'):
                    self.face_tracker.reset()
                    print("Face tracking reset")
                elif key == ord('s'):
                    self.save_screenshot(frame)
                elif key == ord('c'):
                    self.analytics.clear_log()
                    print("Emotion log cleared")
                elif key == ord('h'):
                    self.show_help = not self.show_help
                if time.time() - last_cleanup > 3.0:
                    self.cleanup_cache()
                    last_cleanup = time.time()
                
                frame_count += 1
                
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        except Exception as e:
            print(f"Runtime error: {e}")
        finally:
            self._shutdown()
    
    def _shutdown(self):
        print("\nShutting down...")
        self.running = False
        
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        
        print("Generating comprehensive emotion analysis...")
        self.analytics.generate_comprehensive_analysis()
        
        print("System shutdown complete")

def main():
    print("Complete Real-time Emotion Detection System")
    print("=" * 50)
    
    try:
        required_modules = ['cv2', 'deepface', 'matplotlib', 'numpy']
        missing = []
        
        for module in required_modules:
            try:
                __import__(module)
            except ImportError:
                missing.append(module)
        
        if missing:
            print(f"Missing modules: {', '.join(missing)}")
            print("Install with: pip install opencv-python deepface matplotlib numpy")
            return
        
        detector = CompleteEmotionDetector(
            camera_index=0,
            detection_interval=15
        )
        
        detector.run()
        
    except Exception as e:
        print(f"Error: {e}")
        print("\n Troubleshooting:")
        print("1. Ensure camera is connected and working")
        print("2. Install: pip install opencv-python deepface tensorflow matplotlib numpy")
        print("3. Close other applications using the camera")
        print("4. Try different camera indices (0, 1, 2...)")

if __name__ == "__main__":
    main()