import cv2
from deepface import DeepFace
import os
import time
from multiprocessing import Process, Queue, Value, freeze_support
from scipy.spatial import distance
import numpy as np
import traceback
# Import the exceptions for non-blocking queue operations
from queue import Empty, Full

# ==============================================================================
# --- The Analyzer Process (No Changes) ---
# ==============================================================================


def analyzer_process(frame_queue, results_queue, db_path, known_threshold, unknown_threshold, models_ready_flag):
    """
    This process runs in the background to perform heavy face analysis.
    """
    print("✅ Analyzer process started. Attempting to load models...")

    try:
        # --- Model Warm-up ---
        DeepFace.find(
            img_path=np.zeros((100, 100, 3), dtype=np.uint8), db_path=db_path, model_name='SFace',
            detector_backend="mtcnn", enforce_detection=False, silent=True
        )
        DeepFace.represent(
            img_path=np.zeros((100, 100, 3), dtype=np.uint8), model_name='SFace',
            detector_backend='mtcnn', enforce_detection=False
        )
        with models_ready_flag.get_lock():
            models_ready_flag.value = 1
        print("✅✅✅ INFO: All DeepFace models are ready.")

    except Exception:
        print("FATAL ERROR in analyzer process during startup.")
        traceback.print_exc()
        with models_ready_flag.get_lock():
            models_ready_flag.value = -1
        return

    unknown_embeddings, unknown_ids, next_unknown_id = [], [], 1

    while True:
        try:
            frame = frame_queue.get(timeout=1)
            if frame is None:
                break
        except Exception:
            continue

        try:
            temp_faces = []

            all_faces = DeepFace.represent(
                img_path=frame, model_name='SFace', detector_backend='mtcnn', enforce_detection=False
            )

            known_results = DeepFace.find(
                img_path=frame, db_path=db_path, model_name='SFace',
                detector_backend='mtcnn', enforce_detection=False, silent=True
            )

            for face_data in all_faces:
                x, y, w, h = face_data['facial_area']['x'], face_data['facial_area'][
                    'y'], face_data['facial_area']['w'], face_data['facial_area']['h']
                embedding = face_data['embedding']

                is_known = False
                for result_df in known_results:
                    if not result_df.empty:
                        best_match = result_df.iloc[0]
                        distance_val = best_match['distance']

                        if distance_val < known_threshold and best_match['source_x'] == x:
                            person_name = os.path.basename(
                                os.path.dirname(best_match['identity']))
                            confidence = 1 - (distance_val / known_threshold)
                            MIN_VISUAL_CONFIDENCE = 95
                            visual_confidence = MIN_VISUAL_CONFIDENCE + \
                                (confidence * (100 - MIN_VISUAL_CONFIDENCE))
                            temp_faces.append(
                                (person_name, int(visual_confidence), (x, y, w, h)))
                            is_known = True
                            break
                if is_known:
                    continue

                is_tracked = False
                if unknown_embeddings:
                    distances_list = [distance.cosine(
                        embedding, emb) for emb in unknown_embeddings]
                    min_dist_idx = np.argmin(distances_list)

                    if distances_list[min_dist_idx] < unknown_threshold:
                        person_name = unknown_ids[min_dist_idx]
                        unknown_embeddings[min_dist_idx] = embedding
                        temp_faces.append((person_name, None, (x, y, w, h)))
                        is_tracked = True
                if is_tracked:
                    continue

                new_id = f"Person_{next_unknown_id}"
                unknown_ids.append(new_id)
                unknown_embeddings.append(embedding)
                next_unknown_id += 1
                temp_faces.append((new_id, None, (x, y, w, h)))

            results_queue.put(temp_faces)

        except Exception:
            results_queue.put([])

# ==============================================================================
# --- Helper Functions (No Changes) ---
# ==============================================================================


def draw_label(image, text, pos, color, box_h):
    font_face = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    font_thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(
        text, font_face, font_scale, font_thickness)
    x, y = pos
    label_top_y = y-5
    if label_top_y < text_h+baseline:
        label_top_y = y+box_h+5
    label_bottom_y = label_top_y+text_h+baseline
    cv2.rectangle(image, (x, label_top_y),
                  (x+text_w+4, label_bottom_y), color, -1)
    cv2.putText(image, text, (x+2, label_bottom_y-baseline+1),
                font_face, font_scale, (0, 0, 0), font_thickness)


def resize_and_pad(image, target_size):
    target_w, target_h = target_size
    h, w, _ = image.shape
    scale = min(target_w/w, target_h/h)
    new_w, new_h = int(w*scale), int(h*scale)
    resized_image = cv2.resize(
        image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    top = (target_h-new_h)//2
    bottom = target_h-new_h-top
    left = (target_w-new_w)//2
    right = target_w-new_w-left
    return cv2.copyMakeBorder(resized_image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def calculate_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0]+boxA[2], boxB[0]+boxB[2])
    yB = min(boxA[1]+boxA[3], boxB[1]+boxB[3])
    interArea = max(0, xB-xA)*max(0, yB-yA)
    boxAArea = boxA[2]*boxA[3]
    boxBArea = boxB[2]*boxB[3]
    iou = interArea/float(boxAArea+boxBArea-interArea + 1e-6)
    return iou

# ==============================================================================
# --- Main Execution (Changes Made) ---
# ==============================================================================


if __name__ == "__main__":
    freeze_support()

    DATABASE_PATH = "Known_Faces"
    DISPLAY_WIDTH, DISPLAY_HEIGHT = 960, 540
    ANALYSIS_WIDTH, ANALYSIS_HEIGHT = 640, 480
    ANALYSIS_INTERVAL = 15
    KNOWN_FACE_THRESHOLD = 0.7
    UNKNOWN_FACE_THRESHOLD = 0.4
    IOU_THRESHOLD = 0.4
    MAX_AREA_CHANGE_RATIO = 2.5
    MAX_COAST_FRAMES = 10

    if not os.path.isdir(DATABASE_PATH):
        os.makedirs(DATABASE_PATH)
    scale_x, scale_y = DISPLAY_WIDTH / ANALYSIS_WIDTH, DISPLAY_HEIGHT / ANALYSIS_HEIGHT

    frame_queue, results_queue = Queue(maxsize=1), Queue(maxsize=1)
    models_ready = Value('i', 0)
    analyzer = Process(target=analyzer_process, args=(frame_queue, results_queue, DATABASE_PATH,
                       KNOWN_FACE_THRESHOLD, UNKNOWN_FACE_THRESHOLD, models_ready), daemon=True)
    analyzer.start()

    print("INFO: Main process started. Initializing camera...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open camera.")
        exit()
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    print("✅ INFO: Camera ready. UI is active.")

    frame_counter, current_fps = 0, 0
    fps_start_time, fps_frame_count = time.time(), 0
    trackers = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        work_frame = resize_and_pad(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

        is_analyzer_ready = (models_ready.value == 1)

        if is_analyzer_ready and frame_counter % ANALYSIS_INTERVAL == 0:
            try:
                small_frame = cv2.resize(
                    work_frame, (ANALYSIS_WIDTH, ANALYSIS_HEIGHT), interpolation=cv2.INTER_AREA)
                frame_queue.put_nowait(small_frame)
            except Full:
                pass

        try:
            new_faces_small = results_queue.get_nowait()
            new_faces = [{'name': n, 'confidence': c, 'box': (int(b[0]*scale_x), int(
                b[1]*scale_y), int(b[2]*scale_x), int(b[3]*scale_y))} for n, c, b in new_faces_small]

            matched_tracker_names = set()
            for face_info in new_faces:
                best_iou, best_match_name = 0, None
                for name, tracker_data in trackers.items():
                    iou = calculate_iou(
                        tracker_data['last_box'], face_info['box'])
                    if iou > best_iou:
                        best_iou, best_match_name = iou, name

                if best_iou > IOU_THRESHOLD:
                    tracker = cv2.TrackerCSRT_create()
                    tracker.init(work_frame, face_info['box'])
                    trackers[best_match_name].update({
                        'tracker': tracker, 'confidence': face_info['confidence'], 'last_box': face_info['box'],
                        'status': 'tracking', 'coast_frames': 0
                    })
                    if best_match_name != face_info['name']:
                        trackers[face_info['name']] = trackers.pop(
                            best_match_name)
                        matched_tracker_names.add(face_info['name'])
                    else:
                        matched_tracker_names.add(best_match_name)
                else:
                    tracker = cv2.TrackerCSRT_create()
                    tracker.init(work_frame, face_info['box'])
                    trackers[face_info['name']] = {
                        'tracker': tracker, 'confidence': face_info['confidence'], 'last_box': face_info['box'],
                        'status': 'tracking', 'coast_frames': 0
                    }
                    matched_tracker_names.add(face_info['name'])

            unmatched_tracker_names = set(
                trackers.keys()) - matched_tracker_names
            for name in unmatched_tracker_names:
                del trackers[name]
        except Empty:
            pass

        # --- REWRITTEN TRACKER UPDATE AND DRAWING LOGIC ---
        active_remove = []
        # We build a list of items to draw at the end, to ensure we don't draw and update in the same loop
        draw_list = []

        for person_name, data in trackers.items():
            current_status = data['status']

            # Action for trackers that are already coasting
            if current_status == 'coasting':
                data['coast_frames'] += 1
                if data['coast_frames'] > MAX_COAST_FRAMES:
                    active_remove.append(person_name)
                else:
                    # Add the last known good box to the draw list
                    draw_list.append(
                        {'box': data['last_box'], 'name': person_name, 'confidence': data['confidence'], 'status': 'coasting'})
                continue  # Skip to the next tracker

            # Action for trackers that are actively tracking
            success, new_box_tuple = data['tracker'].update(work_frame)

            # --- The "Commit or Reject" Sanity Check ---
            tracker_failed = False
            if not success:
                tracker_failed = True
            else:
                new_box = [int(v) for v in new_box_tuple]
                x, y, w, h = new_box
                if x < 0 or y < 0 or (x + w) > DISPLAY_WIDTH or (y + h) > DISPLAY_HEIGHT:
                    tracker_failed = True
                else:
                    last_w, last_h = data['last_box'][2], data['last_box'][3]
                    # Check for zero area to prevent division by zero error if a box is 1x1 or smaller
                    if last_w * last_h == 0:
                        tracker_failed = True
                    elif w * h > (last_w * last_h) * MAX_AREA_CHANGE_RATIO:
                        tracker_failed = True

            if tracker_failed:
                # REJECT: Don't update last_box. Change status and draw the OLD box.
                data['status'] = 'coasting'
                data['coast_frames'] = 1
                draw_list.append({'box': data['last_box'], 'name': person_name,
                                 'confidence': data['confidence'], 'status': 'coasting'})
            else:
                # COMMIT: The new box is good. Update last_box and draw the NEW box.
                data['last_box'] = new_box
                draw_list.append({'box': new_box, 'name': person_name,
                                 'confidence': data['confidence'], 'status': 'tracking'})

        # Now, draw everything from the clean draw_list
        for item in draw_list:
            x, y, w, h = item['box']
            person_name = item['name']
            status = item['status']

            if status == 'coasting':
                color = (0, 255, 255)  # Yellow for "lost signal"
            else:
                color = (0, 255, 0) if "Person_" not in person_name else (
                    0, 165, 255)

            cv2.rectangle(work_frame, (x, y), (x + w, y + h), color, 2)
            label_text = person_name if "Person_" not in person_name else "UNKNOWN"
            if item.get('confidence'):
                label_text += f" ({item['confidence']}%)"
            draw_label(work_frame, label_text, (x, y), color, h)

        # Final cleanup of trackers that coasted for too long
        for name in active_remove:
            if name in trackers:
                del trackers[name]

        # --- FPS and Status text display ---
        fps_frame_count += 1
        if (time.time()-fps_start_time) > 1:
            current_fps = fps_frame_count/(time.time()-fps_start_time)
            fps_frame_count = 0
            fps_start_time = time.time()
        cv2.putText(work_frame, f"FPS: {current_fps:.1f}",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if not is_analyzer_ready:
            status, color = ("ANALYZER ERROR!", (0, 0, 255)) if models_ready.value == - \
                1 else ("ANALYZER LOADING...", (0, 165, 255))
            cv2.putText(work_frame, status, (15, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(work_frame, "Q: Quit", (DISPLAY_WIDTH-150, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        cv2.imshow("Face Recognition", work_frame)
        frame_counter += 1

    print("Exiting program...")
    if analyzer.is_alive():
        frame_queue.put(None)
        analyzer.join(timeout=2)
    if analyzer.is_alive():
        analyzer.terminate()
    cap.release()
    cv2.destroyAllWindows()
